"""Red-flag rules for Job Catfish Detector.

Each rule looks for one known sign of a job scam and explains it in plain
English. The ML model was trained on postings from the 2010s, so newer tricks
like Telegram interviews, crypto payments and fake checks are caught here.
"""

import re
from dataclasses import dataclass

# Severity -> points. A rule score of 1.0 is reached at MAX_POINTS.
SEVERITY_POINTS = {"high": 3, "medium": 2, "low": 1}
MAX_POINTS = 6

PERSONAL_EMAIL_DOMAINS = (
    "gmail.com", "yahoo.com", "hotmail.com", "outlook.com", "aol.com",
    "icloud.com", "proton.me", "protonmail.com", "mail.com", "yandex.com",
)


@dataclass
class Rule:
    id: str
    name: str
    severity: str
    message: str
    patterns: list


RULES = [
    Rule(
        "upfront_payment", "Asks you to pay", "high",
        "Real employers don't charge you to get hired. If a job wants money "
        "for training, registration, equipment or a starter kit, walk away.",
        [
            r"\b(training|registration|application|processing|onboarding|background[- ]check)\s+(fee|cost|charge|payment)s?\b",
            r"\bstarter\s+kit\b",
            r"\bpay\s+(a\s+)?(small\s+)?(fee|deposit)\b",
            r"\b(purchase|buy)\s+(your\s+(own\s+)?)?(equipment|software|laptop|supplies|kit)\b",
        ],
    ),
    Rule(
        "check_scam", "Fake check or money transfer", "high",
        "They send you a check, you deposit it and pay for supplies or send part "
        "of it back. A few days later the check bounces and that money is gone.",
        [
            r"\b(send|mail|deposit|cash)\w*\b[^.\n]{0,40}\bchecks?\b",
            r"\bcashier'?s\s+check\b",
            r"\bmoney\s+orders?\b",
            r"\bwire\s+(the\s+)?(remaining|balance|money|funds)\b",
        ],
    ),
    Rule(
        "sensitive_info", "Asks for your SSN or bank details", "high",
        "Your SSN, bank details and ID belong in official onboarding paperwork "
        "after a written offer, not in a reply to a job ad.",
        [
            r"\b(ssn|social\s+security(\s+number)?)\b",
            r"\b(bank\s+account|routing)\s+(number|details|info)\b",
            r"\bcredit\s+card\s+(number|details)\b",
            r"\b(copy|scan|photo)\s+of\s+(your\s+)?(passport|id|driver'?s\s+licen[cs]e)\b",
        ],
    ),
    Rule(
        "unusual_payment", "Wants crypto, gift cards or payment apps", "high",
        "Payroll doesn't run on gift cards, crypto or Zelle. Scammers like these "
        "because a payment can't be pulled back once it's sent.",
        [
            r"\bgift\s+cards?\b",
            r"\b(bitcoin|btc|usdt|crypto(currency)?)\b",
            r"\b(zelle|cash\s*app|venmo)\b",
        ],
    ),
    Rule(
        "chat_app_contact", "Interview only over chat apps", "medium",
        "Moving the whole process to Telegram, WhatsApp or text means you never "
        "see a company email address or a real interviewer's face.",
        [
            r"\b(telegram|whats\s?app|wickr|signal\s+app|google\s+hangouts)\b",
            r"\binterview\w*\b[^.\n]{0,30}\b(via|on|through|over)\s+(text|chat|instant\s+messag\w*)\b",
        ],
    ),
    Rule(
        "too_good_to_be_true", "Pay that sounds too good to be true", "medium",
        "Big pay for easy work with no experience is how a lot of these scams "
        "get people to reply.",
        [
            r"\b(earn|make)\s+(up\s+to\s+)?\$\s?[\d,]+(\s*(/|per|a|an)\s*(hour|hr|day|week))?",
            r"\$\s?\d{3,}(,\d{3})?\s*(/|per|a|an)\s*(day|week)\b",
            r"\bunlimited\s+(earning|income)\b",
            r"\bbe\s+your\s+own\s+boss\b",
            r"\bquick\s+(money|cash)\b",
        ],
    ),
    Rule(
        "no_experience_easy", "No interview, hired on the spot", "medium",
        "Real jobs screen candidates. Skipping the interview or hiring on the "
        "spot usually means they want anyone who will respond.",
        [
            r"\bno\s+interview\b",
            r"\bhired\s+(today|immediately|on\s+the\s+spot)\b",
            r"\bno\s+experience\s+(needed|necessary|required)\b",
        ],
    ),
    Rule(
        "reshipping", "Reshipping packages from home", "high",
        "Receiving packages at home and shipping them on is often a way to move "
        "goods bought with stolen cards, and it can get you in legal trouble.",
        [
            r"\breship\w*\b",
            r"\bpackage\s+(handler|forwarding|inspector)\b",
            r"\breceive\s+(and\s+(re)?ship\s+)?packages\b",
        ],
    ),
    Rule(
        "urgency", "Pressure to act fast", "low",
        "Lines like 'start immediately' or 'limited spots' are there to rush you "
        "past checking who you're dealing with.",
        [
            r"\b(start|hiring)\s+immediately\b",
            r"\bimmediate\s+(start|hire|hiring)\b",
            r"\bact\s+(now|fast)\b",
            r"\blimited\s+(spots|positions|openings|slots)\b",
            r"\burgent(ly)?\s+(hiring|needed)\b",
        ],
    ),
]

_COMPILED = [(r, [re.compile(p, re.IGNORECASE) for p in r.patterns]) for r in RULES]
_EMAIL_RE = re.compile(r"[\w.+-]+@([\w-]+\.)+[a-z]{2,}", re.IGNORECASE)


def _personal_email_flag(text, contact_email):
    found = [m.group(0) for m in _EMAIL_RE.finditer(text or "")]
    if contact_email:
        found.append(contact_email.strip())
    personal = [e for e in found if e.lower().split("@")[-1] in PERSONAL_EMAIL_DOMAINS]
    if not personal:
        return None
    return {
        "id": "personal_email",
        "name": "Recruiter uses a personal email",
        "severity": "medium",
        "message": "Recruiters at real companies write from the company's own "
                   "domain. A Gmail or Yahoo address is easy for anyone to create.",
        "evidence": personal[0],
    }


def check_rules(text, contact_email=None):
    """Return a list of triggered flags (dicts) for one job posting."""
    text = text or ""
    flags = []
    for rule, regexes in _COMPILED:
        for rx in regexes:
            m = rx.search(text)
            if m:
                flags.append({
                    "id": rule.id,
                    "name": rule.name,
                    "severity": rule.severity,
                    "message": rule.message,
                    "evidence": m.group(0),
                })
                break
    email_flag = _personal_email_flag(text, contact_email)
    if email_flag:
        flags.append(email_flag)
    if 0 < len(text.split()) < 40:
        flags.append({
            "id": "too_short",
            "name": "Very little detail",
            "severity": "low",
            "message": "Real postings say who the company is and what the job "
                       "involves. This one gives very little to check.",
            "evidence": f"{len(text.split())} words",
        })
    return flags


def rule_score(flags):
    """Turn flags into a 0-1 score."""
    points = sum(SEVERITY_POINTS[f["severity"]] for f in flags)
    return min(1.0, points / MAX_POINTS)
