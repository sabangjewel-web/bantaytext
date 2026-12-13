"""Combines the Gemini result with the local ML model into one final result."""
from services import gemini_service, ml_service

FALLBACK_ADVICE = {
    "Scam": "Do not click any link or share your OTP/PIN. Block the number and report it to GCash/your bank or to 7726.",
    "Suspicious": "Be careful. Do not click or reply yet. Verify through the company's official app or hotline.",
    "Safe": "The message looks okay, but never share your OTP or password with anyone.",
}


def verdict_from_score(score: int) -> str:
    if score >= 70:
        return "Scam"
    if score >= 45:
        return "Suspicious"
    return "Safe"


def analyze_message(text: str, ml_model, api_key: str | None, language: str, model_name: str) -> dict:
    ml = ml_service.predict(ml_model, text)
    result = {"ml": ml, "source": "Gemini + ML"}

    if api_key:
        try:
            ai = gemini_service.analyze(text, api_key, language, model_name)
            result.update(ai)
            ml_verdict = verdict_from_score(ml["scam_probability"])
            result["agreement"] = ml_verdict == ai["verdict"]
            return result
        except Exception as exc:  # network, quota, bad key, bad JSON...
            result["error"] = f"{type(exc).__name__}: {exc}"

    # Fallback: ML-only result so the app still works without the API
    score = ml["scam_probability"]
    verdict = verdict_from_score(score)
    result.update({
        "source": "ML only",
        "verdict": verdict,
        "risk_score": score,
        "scam_type": ml["category"] if verdict != "Safe" else "None",
        "red_flags": [],
        "explanation": "This result comes from the local ML model (no AI explanation because Gemini is not available).",
        "advice": FALLBACK_ADVICE[verdict],
        "agreement": None,
    })
    return result
