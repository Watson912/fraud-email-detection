"""Combine the ML model and the red-flag rules into one risk score."""

import html
import re
from pathlib import Path

import joblib
import numpy as np

from rules import check_rules, rule_score

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "model.joblib"

# How much each layer counts in the final score (they add up to 1).
ML_WEIGHT = 0.6
RULE_WEIGHT = 0.4
# One high-severity flag (a fee, a fake check, an SSN request) is enough to
# worry about, so the score never drops below this when one fires.
HIGH_FLAG_FLOOR = 60
LEVELS = [(60, "High"), (35, "Medium"), (0, "Low")]


def load_model(path=MODEL_PATH):
    """Load the saved bundle: {'pipeline', 'threshold', 'metrics', ...}."""
    return joblib.load(path)


def ml_probability(bundle, text):
    """Model's probability that the posting is fraudulent (0-1)."""
    return float(bundle["pipeline"].predict_proba([text or ""])[0, 1])


def suspicious_terms(bundle, text, top_n=8):
    """Words in this posting that push the model most towards 'scam'."""
    pipe = bundle["pipeline"]
    tfidf = pipe.named_steps["tfidf"]
    coefs = pipe.named_steps["clf"].coef_[0]
    vec = tfidf.transform([text or ""])
    idx = vec.nonzero()[1]
    if len(idx) == 0:
        return []
    contrib = vec.toarray()[0, idx] * coefs[idx]
    vocab = tfidf.get_feature_names_out()
    order = np.argsort(contrib)[::-1]
    return [vocab[idx[i]] for i in order if contrib[i] > 0][:top_n]


def risk_level(score):
    for cutoff, name in LEVELS:
        if score >= cutoff:
            return name
    return "Low"


def assess(bundle, text, contact_email=None):
    """Full assessment of one posting."""
    p = ml_probability(bundle, text)
    flags = check_rules(text, contact_email)
    r = rule_score(flags)
    score = 100 * (ML_WEIGHT * p + RULE_WEIGHT * r)
    if any(f["severity"] == "high" for f in flags):
        score = max(score, HIGH_FLAG_FLOOR)
    score = round(min(score, 100))
    return {
        "score": score,
        "level": risk_level(score),
        "ml_probability": p,
        "rule_score": r,
        "flags": flags,
        "terms": suspicious_terms(bundle, text),
    }


def highlight(text, evidence=(), terms=()):
    """Return the posting as HTML with rule matches and model words marked.

    Rule matches get <mark class="hl-flag">, model words get
    <mark class="hl-term">. Rule matches win where the two overlap.
    """
    text = text or ""
    spans = []  # (start, end, css_class)
    for ev in evidence:
        for m in re.finditer(re.escape(ev), text, flags=re.IGNORECASE):
            spans.append((m.start(), m.end(), "hl-flag"))
    for t in sorted(terms, key=len, reverse=True):
        for m in re.finditer(rf"\b{re.escape(t)}\b", text, flags=re.IGNORECASE):
            spans.append((m.start(), m.end(), "hl-term"))
    spans.sort(key=lambda s: (s[0], 0 if s[2] == "hl-flag" else 1, -(s[1] - s[0])))
    kept, last_end = [], 0
    for start, end, cls in spans:
        if start >= last_end:
            kept.append((start, end, cls))
            last_end = end
    out, pos = [], 0
    for start, end, cls in kept:
        out.append(html.escape(text[pos:start]))
        out.append(f'<mark class="{cls}">{html.escape(text[start:end])}</mark>')
        pos = end
    out.append(html.escape(text[pos:]))
    return "".join(out)
