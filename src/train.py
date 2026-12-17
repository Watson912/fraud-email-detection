"""Train and evaluate the Job Catfish Detector model.

Usage:  python src/train.py data/fake_job_postings.csv

Outputs:
  models/model.joblib     pipeline + chosen threshold + metrics (used by the app)
  models/metrics.json     the comparison table, for the README and the app
  assets/*.png            EDA and evaluation charts
"""

import json
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.ticker
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.sparse import hstack, csr_matrix
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             f1_score, precision_recall_curve, precision_score,
                             recall_score)
from sklearn.model_selection import (StratifiedKFold, cross_val_predict,
                                     train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
ASSETS = ROOT / "assets"
SEED = 42
TARGET_RECALL = 0.85   # we prefer catching scams over avoiding false alarms

TEXT_COLS = ["title", "company_profile", "description", "requirements", "benefits"]
META_COLS = ["has_company_logo", "has_questions", "telecommuting"]

SCAM_COLOR = "#d1495b"
REAL_COLOR = "#2e6f95"


# ---------------------------------------------------------------- data
def load_data(path):
    df = pd.read_csv(path)
    for c in TEXT_COLS:
        df[c] = df[c].fillna("")
    df["text"] = df[TEXT_COLS].agg(" ".join, axis=1).str.replace(r"\s+", " ", regex=True).str.strip()
    before = len(df)
    df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)
    print(f"Rows: {before} -> {len(df)} after removing duplicate postings")
    return df


# ---------------------------------------------------------------- EDA
def eda(df):
    ASSETS.mkdir(exist_ok=True)
    stats = {}

    # 1. class balance
    counts = df["fraudulent"].value_counts().sort_index()
    stats["n_real"], stats["n_fake"] = int(counts[0]), int(counts[1])
    stats["fake_share"] = round(counts[1] / counts.sum(), 4)
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.bar(["Real", "Fake"], counts.values, color=[REAL_COLOR, SCAM_COLOR])
    for i, v in enumerate(counts.values):
        ax.text(i, v, f"{v:,}", ha="center", va="bottom")
    ax.set_ylim(0, counts.max() * 1.15)
    ax.set_title(f"Only {stats['fake_share']:.1%} of postings are fake")
    ax.set_ylabel("Postings")
    _save(fig, "eda_class_balance.png")

    # 2. fraud rate by missing signals
    rows = []
    for col, label in [("has_company_logo", "Company logo"),
                       ("has_questions", "Screening questions")]:
        for val, txt in [(1, "yes"), (0, "no")]:
            rate = df.loc[df[col] == val, "fraudulent"].mean()
            rows.append((f"{label}: {txt}", rate))
    rows.append(("Company profile: yes", df.loc[df["company_profile"] != "", "fraudulent"].mean()))
    rows.append(("Company profile: no", df.loc[df["company_profile"] == "", "fraudulent"].mean()))
    stats["fraud_rate_by_signal"] = {k: round(v, 4) for k, v in rows}
    fig, ax = plt.subplots(figsize=(6, 3.2))
    labels, rates = zip(*rows)
    colors = [SCAM_COLOR if l.endswith("no") else REAL_COLOR for l in labels]
    ax.barh(labels, rates, color=colors)
    for i, r in enumerate(rates):
        ax.text(r, i, f" {r:.1%}", va="center")
    ax.invert_yaxis()
    ax.set_xlabel("Share of postings that are fake")
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.05))
    ax.set_xlim(0, max(rates) * 1.2)
    ax.set_title("Missing company details = much higher scam rate")
    _save(fig, "eda_fraud_by_signal.png")

    # 3. length of the posting
    words = df["text"].str.split().str.len()
    stats["median_words_real"] = int(words[df.fraudulent == 0].median())
    stats["median_words_fake"] = int(words[df.fraudulent == 1].median())
    edges = np.arange(0, 1250, 50)
    stats["length_hist"] = {
        "bin_start": edges[:-1].tolist(),
        "real": np.histogram(words[df.fraudulent == 0], bins=edges)[0].tolist(),
        "fake": np.histogram(words[df.fraudulent == 1], bins=edges)[0].tolist(),
    }
    fig, ax = plt.subplots(figsize=(6, 3))
    bins = np.linspace(0, 1200, 40)
    ax.hist(words[df.fraudulent == 0], bins=bins, density=True, alpha=0.6, label="Real", color=REAL_COLOR)
    ax.hist(words[df.fraudulent == 1], bins=bins, density=True, alpha=0.6, label="Fake", color=SCAM_COLOR)
    ax.set_xlabel("Words in posting")
    ax.set_yticks([])
    ax.legend()
    ax.set_title(f"Fake postings are shorter (median {stats['median_words_fake']} vs {stats['median_words_real']} words)")
    _save(fig, "eda_length.png")

    # 4. industries with the highest scam share (min 50 postings)
    ind = df.dropna(subset=["industry"]).groupby("industry")["fraudulent"].agg(["mean", "count"])
    ind = ind[ind["count"] >= 50].sort_values("mean", ascending=False).head(8)
    stats["top_industries"] = {k: round(v, 4) for k, v in ind["mean"].items()}
    fig, ax = plt.subplots(figsize=(6, 3.4))
    ax.barh(ind.index, ind["mean"], color=SCAM_COLOR)
    ax.invert_yaxis()
    ax.set_xlabel("Share of postings that are fake")
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_title("Highest scam share by industry (50+ postings)", loc="right")
    _save(fig, "eda_industries.png")
    return stats


def _save(fig, name):
    for s in ("top", "right"):
        fig.axes[0].spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(ASSETS / name, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- models
def tfidf():
    return TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_df=0.9,
                           sublinear_tf=True, stop_words="english", max_features=50000)


def evaluate(name, y_true, y_pred, y_score):
    return {
        "model": name,
        "precision": round(precision_score(y_true, y_pred, zero_division=0), 3),
        "recall": round(recall_score(y_true, y_pred), 3),
        "f1": round(f1_score(y_true, y_pred), 3),
        "pr_auc": round(average_precision_score(y_true, y_score), 3),
    }


def pick_threshold(y_true, scores, target_recall=TARGET_RECALL):
    """Highest threshold that still reaches the target recall (best precision)."""
    prec, rec, thr = precision_recall_curve(y_true, scores)
    ok = np.where(rec[:-1] >= target_recall)[0]
    return float(thr[ok[-1]]) if len(ok) else 0.5


def main(csv_path):
    MODELS.mkdir(exist_ok=True)
    df = load_data(csv_path)
    stats = eda(df)
    print("EDA:", json.dumps(stats, indent=1))

    X_train, X_test, y_train, y_test, m_train, m_test = train_test_split(
        df["text"], df["fraudulent"], df[META_COLS],
        test_size=0.2, stratify=df["fraudulent"], random_state=SEED)
    results = []

    # 0. baseline: always say "real"
    dummy = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
    results.append(evaluate("Baseline (always 'real')", y_test,
                            dummy.predict(X_test), np.zeros(len(y_test))))
    acc_dummy = (dummy.predict(X_test) == y_test).mean()

    # 1. TF-IDF + Logistic Regression (the app's model)
    lr = Pipeline([("tfidf", tfidf()),
                   ("clf", LogisticRegression(C=4, class_weight="balanced", max_iter=2000))])
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    cv_scores = cross_val_predict(lr, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
    threshold = pick_threshold(y_train, cv_scores)
    lr.fit(X_train, y_train)
    p_test = lr.predict_proba(X_test)[:, 1]
    results.append(evaluate("TF-IDF + Logistic Regression (default 0.5)", y_test, p_test >= 0.5, p_test))
    results.append(evaluate(f"TF-IDF + Logistic Regression (tuned threshold {threshold:.2f})",
                            y_test, p_test >= threshold, p_test))

    # 2. TF-IDF + Linear SVM, for comparison
    svm = Pipeline([("tfidf", tfidf()),
                    ("clf", LinearSVC(C=0.5, class_weight="balanced"))]).fit(X_train, y_train)
    s_test = svm.decision_function(X_test)
    results.append(evaluate("TF-IDF + Linear SVM", y_test, s_test >= 0, s_test))

    # 3. LR + meta features (logo, questions, remote) -- analysis only: a user
    #    pasting text into the app cannot give these reliably.
    vec = tfidf().fit(X_train)
    A_train = hstack([vec.transform(X_train), csr_matrix(m_train.values)])
    A_test = hstack([vec.transform(X_test), csr_matrix(m_test.values)])
    lr_meta = LogisticRegression(C=4, class_weight="balanced", max_iter=2000).fit(A_train, y_train)
    pm = lr_meta.predict_proba(A_test)[:, 1]
    results.append(evaluate("TF-IDF + metadata + LR (analysis only)", y_test, pm >= 0.5, pm))

    print(pd.DataFrame(results).to_string(index=False))
    print(f"Baseline accuracy: {acc_dummy:.3f}  <- why accuracy is misleading here")

    # confusion matrix of the app model at the tuned threshold
    cm = confusion_matrix(y_test, p_test >= threshold)
    fig, ax = plt.subplots(figsize=(3.8, 3.4))
    ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, f"{v:,}", ha="center", va="center",
                color="white" if v > cm.max() / 2 else "black", fontsize=12)
    ax.set_xticks([0, 1], ["Predicted real", "Predicted fake"])
    ax.set_yticks([0, 1], ["Actually real", "Actually fake"])
    ax.set_title("Test set results")
    fig.tight_layout()
    fig.savefig(ASSETS / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    # words the model links most to scams
    vocab = lr.named_steps["tfidf"].get_feature_names_out()
    coefs = lr.named_steps["clf"].coef_[0]
    top = np.argsort(coefs)[::-1][:15]
    top_words = [(vocab[i], round(float(coefs[i]), 3)) for i in top]
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.barh([w for w, _ in top_words][::-1], [c for _, c in top_words][::-1], color=SCAM_COLOR)
    ax.set_xlabel("Weight towards 'fake'")
    ax.set_title("Words the model links to scams")
    _save(fig, "top_scam_words.png")

    bundle = {
        "pipeline": lr,
        "threshold": threshold,
        "metrics": results,
        "baseline_accuracy": round(float(acc_dummy), 3),
        "eda": stats,
        "top_words": top_words,
        "confusion_matrix": cm.tolist(),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
    }
    joblib.dump(bundle, MODELS / "model.joblib", compress=3)
    (MODELS / "metrics.json").write_text(json.dumps(
        {k: v for k, v in bundle.items() if k != "pipeline"}, indent=2))
    print("Saved models/model.joblib")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ROOT / "data" / "fake_job_postings.csv")
