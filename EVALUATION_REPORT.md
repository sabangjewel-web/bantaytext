# BantayText: Dataset and Accuracy Report

## 1. Data used

| File | Messages | What it is |
|---|---|---|
| `data/real_messages.csv` | **73** | REAL messages collected in the Philippines. Each row has its source channel, source URL, date collected and category. |
| `data/training_messages.csv` | 140 | Synthetic messages written by the team (40 Safe, 20 per scam type). |
| `data/test_messages.csv` | 39 | Separate synthetic hold-out set, for reference only. |

### Real dataset (collected by the team)
- Raw collection: 90 rows. After cleaning: **73 usable messages**.
  - Removed: 10 rows with no message text (empty or link-only), 2 truncated messages, 5 duplicates.
- **48 scam, 25 legitimate.**
- Sources: SMS, SMS/RCS, e-wallet app notifications, e-commerce app and public social media posts. Most rows have a link to the original post.
- Personal data was replaced with placeholders ([NAME], [PHONE], [OTP], ...).
- Scam types in the real data: bank phishing (20), government / traffic fine / warrant / ayuda impersonation and gambling ("Other Scam", 19), fake delivery (6), prize/raffle (3).
- Legitimate types: bank and e-wallet receipts and alerts, OTP messages, telco promos and advisories, courier notices.

## 2. Method
- Model: TF-IDF (character + word n-grams) + Logistic Regression. Trained on synthetic + real messages.
- A message counts as **flagged as scam** when P(scam) = 1 - P(Safe) is at least 50%, the same logic the app uses.
- **Accuracy** = correct decisions (Safe vs Scam) / total messages.
- Messages that came from the same source post are always kept together, either all in training or all in testing, so the model is never tested on a near-copy of something it studied.
- Reproduce with `python evaluate.py`. Full output: `evaluation_results.txt`.

## 3. Results

| Test | Safe vs Scam accuracy | Scams caught | Safe correct |
|---|---|---|---|
| Before real data (synthetic training only, tested on real) | 55% | 46% | 72% |
| **75% train / 25% test**, real messages, mean of 30 random splits | **79.8%** (21 of 30 splits reached 75% or more; lowest 56%, highest 100%) | 82% | 76% |
| **5-fold cross-validation**, real messages, 20 repeats | **89.5%** | 92.5% | 84% |

Reference points:
- Always answering "Scam" would score 65.8% on this data, so the model clearly beats guessing.
- Exact-type accuracy (which scam type) is about 69% to 75%.
- The synthetic hold-out set gives 97% but it was written by the same team, so it is optimistic.

**Main finding:** a model trained only on synthetic messages performs poorly on real Philippine scam texts (55%). Adding the real collected messages is what brings it above the 75% target. This is why real data collection was necessary.

## 4. Limitations (please read)
- **Small real dataset (73 messages).** The 75/25 test set is only about 18 messages, so results vary a lot between splits (56% to 100%). Cross-validation is the more stable figure.
- **Prize/Raffle (3) and Fake Delivery (6) have very few real examples,** and there are no real Loan or Job Offer messages. The exact scam type is weaker than the Safe vs Scam decision.
- **The class labels were mapped by us** from the collected categories to the app's labels.
- The metric threshold (50%) was chosen to match how the app computes scam probability. An earlier run that counted only the top predicted class gave lower numbers (about 75% on the 75/25 split and 82% on cross-validation).
- Most real scams come from Facebook posts, so the data may not reflect every scam type received on phones.
- This evaluates the **local ML model** only. The Gemini part of the app has not been measured.
