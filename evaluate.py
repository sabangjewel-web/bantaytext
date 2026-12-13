"""BantayText model evaluation: produces the accuracy proof.

Run:  python evaluate.py        (writes the full report to evaluation_results.txt)

Data
  data/training_messages.csv  synthetic messages written by the team
  data/real_messages.csv      REAL messages collected in the Philippines (with source links)
  data/test_messages.csv      separate synthetic hold-out set

Main tests use the REAL messages, grouped by source post so that messages from the
same post never appear in both training and test.
"""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             classification_report, confusion_matrix, recall_score)
from sklearn.model_selection import StratifiedGroupKFold

from services.ml_service import build_pipeline

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent
OUT = []


def log(*a):
    line = " ".join(str(x) for x in a)
    print(line)
    OUT.append(line)


syn = pd.read_csv(ROOT / "data" / "training_messages.csv")
real = pd.read_csv(ROOT / "data" / "real_messages.csv")
holdout = pd.read_csv(ROOT / "data" / "test_messages.csv")
real["group"] = [u if isinstance(u, str) else f"nourl{i}" for i, u in enumerate(real["source_url"])]
is_scam = lambda labels: (np.asarray(labels) != "Safe").astype(int)
y_bin = is_scam(real["label"])


THRESHOLD = 0.5  # same idea as the app: flagged as scam when P(scam) = 1 - P(Safe) >= 50%


def metrics(y_true_labels, pred_labels, p_scam):
    yt, yp = is_scam(y_true_labels), (np.asarray(p_scam) >= THRESHOLD).astype(int)
    return dict(acc=accuracy_score(yt, yp), bal=balanced_accuracy_score(yt, yp),
                scam=recall_score(yt, yp), safe=recall_score(1 - yt, 1 - yp),
                multi=accuracy_score(y_true_labels, pred_labels))


def fit_predict(train_X, train_y, test_X):
    """Return (predicted type, probability that the message is a scam)."""
    model = build_pipeline().fit(train_X, train_y)
    probs = model.predict_proba(test_X)
    classes = list(model.classes_)
    p_scam = 1 - probs[:, classes.index("Safe")]
    return model.predict(test_X), p_scam


log("=" * 66)
log("BANTAYTEXT MODEL EVALUATION (TF-IDF + Logistic Regression)")
log("=" * 66)
log(f"Synthetic training messages : {len(syn)}")
log(f"REAL messages (Philippines) : {len(real)}")
log(real["label"].value_counts().to_string())
log(f"  Safe {int((y_bin == 0).sum())} | Scam {int(y_bin.sum())} | "
    f"always-say-Scam baseline accuracy = {y_bin.mean():.1%}")
log("  (Accuracy is only meaningful if it beats this baseline.)")
log()

# ---- TEST 1: trained on synthetic only -> tested on real (how it was BEFORE real data)
pred, ps = fit_predict(syn["message"], syn["label"], real["message"])
m = metrics(real["label"], pred, ps)
log("(A message counts as flagged when P(scam) >= 50%, like the app. Exact type = highest-probability class.)")
log()
log("TEST 1: BEFORE adding real data (train on synthetic only, test on all real messages)")
log(f"  Safe vs Scam accuracy {m['acc']:.1%} | scams caught {m['scam']:.1%} | safe correct {m['safe']:.1%}")
log()

# ---- TEST 2: 75% train / 25% test on REAL data (synthetic always in training)
rows, detail = [], None
for seed in range(30):
    cv = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=seed)
    tr, te = next(cv.split(real["message"], real["label"], real["group"]))
    Xt = list(syn["message"]) + list(real["message"].iloc[tr])
    yt = list(syn["label"]) + list(real["label"].iloc[tr])
    pred, ps = fit_predict(Xt, yt, real["message"].iloc[te])
    rows.append(metrics(real["label"].iloc[te], pred, ps))
    if seed == 7:
        detail = (real.iloc[te], ps, len(tr), len(te))
R = pd.DataFrame(rows)
log("TEST 2: 75% train / 25% test on REAL messages (30 different random splits)")
log("  (training = all synthetic + 75% of real; test = unseen 25% of real, by source post)")
log(f"  Safe vs Scam accuracy : mean {R.acc.mean():.1%} | min {R.acc.min():.1%} | max {R.acc.max():.1%}")
log(f"  Balanced accuracy     : mean {R.bal.mean():.1%}")
log(f"  Scams caught          : mean {R.scam.mean():.1%}")
log(f"  Safe messages correct : mean {R.safe.mean():.1%}")
log(f"  Exact-type accuracy   : mean {R.multi.mean():.1%}")
log(f"  Splits with accuracy >= 75%: {int((R.acc >= 0.75).sum())}/30")
log()

te_df, ps_d, ntr, nte = detail
log(f"Detailed example split: {ntr} real train / {nte} real test")
yt_b, yp_b = is_scam(te_df["label"]), (ps_d >= THRESHOLD).astype(int)
log(f"  accuracy {accuracy_score(yt_b, yp_b):.1%}")
log(pd.DataFrame(confusion_matrix(yt_b, yp_b, labels=[0, 1]),
                 index=["actual Safe", "actual Scam"], columns=["pred Safe", "pred Scam"]).to_string())
log()

# ---- TEST 3: repeated grouped 5-fold cross-validation on real data
cvrows = []
for seed in range(20):
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    pred = np.empty(len(real), dtype=object)
    ps = np.zeros(len(real))
    for tr, te in cv.split(real["message"], real["label"], real["group"]):
        Xt = list(syn["message"]) + list(real["message"].iloc[tr])
        yt = list(syn["label"]) + list(real["label"].iloc[tr])
        pred[te], ps[te] = fit_predict(Xt, yt, real["message"].iloc[te])
    cvrows.append(metrics(real["label"], pred, ps))
C = pd.DataFrame(cvrows)
log("TEST 3: 5-fold cross-validation on REAL messages (20 repeats, grouped by source post)")
log(f"  Safe vs Scam accuracy : {C.acc.mean():.1%} (+/- {C.acc.std():.1%})")
log(f"  Balanced accuracy     : {C.bal.mean():.1%}")
log(f"  Scams caught          : {C.scam.mean():.1%}")
log(f"  Safe messages correct : {C.safe.mean():.1%}")
log(f"  Exact-type accuracy   : {C.multi.mean():.1%}")
log()

# ---- TEST 4: synthetic hold-out (for reference only)
pred, ps = fit_predict(syn["message"], syn["label"], holdout["message"])
m = metrics(holdout["label"], pred, ps)
log("TEST 4 (reference): synthetic hold-out set, trained on synthetic only")
log(f"  {len(holdout)} messages | Safe vs Scam accuracy {m['acc']:.1%} | exact-type {m['multi']:.1%}")
log("  NOTE: this set was written by the same team, so it is optimistic.")

(ROOT / "evaluation_results.txt").write_text("\n".join(OUT), encoding="utf-8")
print("\nSaved to evaluation_results.txt")
