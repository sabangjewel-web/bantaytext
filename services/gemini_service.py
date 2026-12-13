"""Gemini API service: zero-shot scam classification with structured JSON output."""
import json
import os
import time

from google import genai
from google.genai import types

DEFAULT_MODEL = "gemini-3.5-flash"  # change via GEMINI_MODEL in secrets if Google renames it
# Optional backup model. Leave empty unless you set GEMINI_FALLBACK_MODEL in Streamlit secrets.
FALLBACK_MODEL = os.environ.get("GEMINI_FALLBACK_MODEL", "").strip()
RETRIES_PER_MODEL = 2
REQUEST_TIMEOUT_MS = 25000  # give up on one Gemini call after 25 seconds
TRANSIENT_MARKERS = ("503", "UNAVAILABLE", "overloaded", "high demand", "500", "INTERNAL", "DEADLINE", "timed out", "timeout")

_CACHE: dict = {}
_CACHE_MAX = 200

SCAM_TYPES = ["Fake GCash/Bank", "Prize/Raffle", "Job Offer", "Loan",
              "Fake Delivery", "Other Scam", "None"]

SYSTEM_PROMPT = f"""You are BantayText, a scam-text analyst for Filipino users.
You understand English, Tagalog, Taglish, and Bisaya/Cebuano.
Analyze the SMS/chat message given and decide if it is Safe, Suspicious, or Scam.

Look for: urgency or threats, requests for OTP/PIN/MPIN/password/CVV, upfront fees for prizes/loans/jobs,
shortened or look-alike links, too-good-to-be-true money offers, unknown sender pretending to be a bank,
e-wallet, courier or government agency, and requests to move to Telegram/WhatsApp.

Return ONLY a JSON object with these keys:
- verdict: one of "Safe", "Suspicious", "Scam"
- risk_score: integer 0-100
- scam_type: one of {SCAM_TYPES}
- red_flags: list of 1-5 short strings (empty list if Safe)
- explanation: 1-3 sentences explaining the verdict
- advice: 1-3 sentences on what the user should do next
Write red_flags, explanation and advice in the requested language."""

SCHEMA = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": ["Safe", "Suspicious", "Scam"]},
        "risk_score": {"type": "integer"},
        "scam_type": {"type": "string", "enum": SCAM_TYPES},
        "red_flags": {"type": "array", "items": {"type": "string"}},
        "explanation": {"type": "string"},
        "advice": {"type": "string"},
    },
    "required": ["verdict", "risk_score", "scam_type", "red_flags", "explanation", "advice"],
}


def _is_transient(exc: Exception) -> bool:
    """503 / overloaded / timeout errors usually go away if we wait a moment."""
    text = f"{type(exc).__name__}: {exc}"
    return any(marker.lower() in text.lower() for marker in TRANSIENT_MARKERS)


def _generate(client, model_name: str, text: str, language: str):
    return client.models.generate_content(
        model=model_name,
        contents=f"Language for the answer: {language}\n\nMessage to analyze:\n\"\"\"\n{text}\n\"\"\"",
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            response_mime_type="application/json",
            response_schema=SCHEMA,
            temperature=0.2,
        ),
    )


MAX_FALLBACKS = 2
SKIP_WORDS = ("image", "tts", "audio", "live", "native", "embedding", "robotics", "computer-use")


def _is_quota(exc: Exception) -> bool:
    """429 / quota exceeded: waiting on the same model will not help, but another model may work."""
    text = f"{type(exc).__name__}: {exc}"
    return "429" in text or "resource_exhausted" in text.lower() or "quota" in text.lower()


def _is_timeout(exc: Exception) -> bool:
    """A slow answer will usually be slow again, so do not retry the same model."""
    text = f"{type(exc).__name__}: {exc}".lower()
    return any(w in text for w in ("deadline", "timed out", "timeout"))


def _attempts(client, model: str, text: str, language: str, attempts: int):
    """Call one model up to `attempts` times. Retry only on temporary errors."""
    for attempt in range(attempts):
        try:
            return _generate(client, model, text, language)
        except Exception as exc:  # noqa: BLE001
            if not _is_transient(exc) or _is_quota(exc) or _is_timeout(exc) or attempt == attempts - 1:
                raise
            time.sleep(1.5 * (attempt + 1))


def _discover_fallbacks(client, primary: str) -> list:
    """Ask Google which Flash models this API key can use (newest, non-lite first)."""
    try:
        found = []
        for m in client.models.list():
            name = (getattr(m, "name", "") or "").removeprefix("models/")
            low = name.lower()
            actions = getattr(m, "supported_actions", None) or []
            if actions and "generateContent" not in actions:
                continue
            if "flash" not in low or name == primary or any(w in low for w in SKIP_WORDS):
                continue
            found.append(name)
        found.sort(reverse=True)                       # higher version numbers first
        found.sort(key=lambda n: "lite" in n.lower())  # regular Flash before Flash-Lite
        return found
    except Exception:  # noqa: BLE001
        return []


def _generate_with_retry(client, model_name: str, text: str, language: str):
    """Main model first. If it is busy, try other Flash models. Else raise the main error."""
    try:
        return _attempts(client, model_name, text, language, RETRIES_PER_MODEL)
    except Exception as exc:  # noqa: BLE001
        primary_error = exc
        if not (_is_transient(exc) or _is_quota(exc)):
            raise
    candidates = []
    if FALLBACK_MODEL and FALLBACK_MODEL != model_name:
        candidates.append(FALLBACK_MODEL)
    candidates += [m for m in _discover_fallbacks(client, model_name) if m not in candidates]
    for model in candidates[:MAX_FALLBACKS]:
        try:
            return _attempts(client, model, text, language, 1)
        except Exception:  # noqa: BLE001
            continue  # busy or unavailable: try the next one
    raise primary_error


def analyze(text: str, api_key: str, language: str = "Taglish", model_name: str = DEFAULT_MODEL) -> dict:
    """Call Gemini and return a validated result dict. Raises on API or parsing errors."""
    cache_key = (text.strip(), language, model_name)
    if cache_key in _CACHE:
        return dict(_CACHE[cache_key])
    client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=REQUEST_TIMEOUT_MS))
    response = _generate_with_retry(client, model_name, text, language)
    raw = (response.text or "").strip().removeprefix("```json").removesuffix("```").strip()
    data = json.loads(raw)
    data["risk_score"] = max(0, min(100, int(data["risk_score"])))
    if data["verdict"] not in ("Safe", "Suspicious", "Scam"):
        data["verdict"] = "Suspicious"
    if data["scam_type"] not in SCAM_TYPES:
        data["scam_type"] = "Other Scam"
    if len(_CACHE) >= _CACHE_MAX:
        _CACHE.clear()
    _CACHE[cache_key] = dict(data)
    return data
