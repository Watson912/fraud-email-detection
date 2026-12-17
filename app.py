"""Job Catfish Detector: check a job or internship posting for signs of a scam.

Run locally:  streamlit run app.py   (on Windows, double-click run_app.bat)
"""

import base64
import re
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from rules import PERSONAL_EMAIL_DOMAINS  # noqa: E402
from scorer import assess, highlight, load_model  # noqa: E402

st.set_page_config(page_title="Job Catfish Detector", page_icon="🐟", layout="wide")

# --------------------------------------------------------------------------- content
SCAM_EXAMPLE = """URGENT HIRING! Remote Data Entry Assistant - work from home, flexible hours.
No experience needed, no interview required. Earn $900 per week.
Contact our HR manager on Telegram @hr_global_jobs or email recruit.team@gmail.com.
After you are hired we will mail you a check to buy your equipment from our approved vendor.
Please send your bank account number and SSN so we can set up direct deposit.
Limited spots available - start immediately!"""

REAL_EXAMPLE = """Data Analyst Intern (Summer 2027) - Northwind Analytics, Atlanta, GA (hybrid)
Northwind Analytics helps mid-size retailers understand their customers. Our 40-person team works with clients across the Southeast.
What you will do: build dashboards in Tableau, write SQL queries against our Snowflake warehouse, clean data with Python, and present findings to the marketing team every two weeks.
Requirements: currently pursuing a degree in Information Systems, Statistics, or a related field; coursework or projects using Python or R; clear written communication.
Benefits: paid internship ($22/hour), a dedicated mentor, hybrid schedule, and a final presentation to leadership.
How to apply: submit your resume through our careers portal at careers.northwind-analytics.com. Interviews include a 30-minute video call with the hiring manager and a short case study."""

LEVELS = {
    "High": {
        "chip": "High risk", "css": "high", "tag": "Likely a catfish.",
        "verdict": "This posting has several signs of a job scam. "
                   "Don't send money or personal details.",
    },
    "Medium": {
        "chip": "Medium risk", "css": "med", "tag": "Something's off.",
        "verdict": "Parts of this posting look suspicious. "
                   "Check the company before you go any further.",
    },
    "Low": {
        "chip": "Low risk", "css": "low", "tag": "Looks legit.",
        "verdict": "Nothing here matches a typical scam. "
                   "It's still safest to apply through the company's own site.",
    },
}

NEXT_STEPS = {
    "High": [
        "Don't send money, gift cards or crypto, whatever reason they give.",
        "Don't deposit a check from them, even if it looks real.",
        "Find the company's website yourself (not through a link in the post) and see if the job is listed there.",
        "Report the posting to the job site and to the FTC at reportfraud.ftc.gov.",
    ],
    "Medium": [
        "Look the company up on its own website and on LinkedIn, and check that the job is listed.",
        "Make sure the recruiter's email address matches the company's domain.",
        "Ask for a video interview with someone whose name and title you can look up.",
        "Don't pay anything to apply or to start.",
    ],
    "Low": [
        "Apply through the company's careers page when you can.",
        "If they later ask for money or bank details before a written offer, stop and check again.",
    ],
}

SEVERITY_ORDER = {"high": 0, "medium": 1, "low": 2}

_LOGO_SVG = """<svg viewBox="0 0 40 40" xmlns="http://www.w3.org/2000/svg">
<rect width="40" height="40" rx="8" fill="#2c4a63"/>
<path d="M9 20c3-6 9-8 15-6 3 1 5 3 6 6-1 3-3 5-6 6-6 2-12 0-15-6z" fill="#fff"/>
<path d="M30 20l6-5v10z" fill="#fff"/>
<circle cx="15" cy="18.5" r="1.6" fill="#2c4a63"/>
<path d="M10 21.5c-2 1-3.5 2.6-4 4.5M10.5 22.5c-1.2 1.6-1.6 3.4-1.4 5" stroke="#fff" stroke-width="1.2" fill="none" stroke-linecap="round"/>
</svg>"""
LOGO = ('<img class="logo" alt="" src="data:image/svg+xml;base64,'
        + base64.b64encode(_LOGO_SVG.encode()).decode() + '">')

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
:root{--ink:#111827;--ink2:#374151;--muted:#6b7280;--line:#e5e7eb;--soft:#f6f7f9;
--navy:#2c4a63;--navy-dk:#203a50;--red:#dc2626;--amber:#d97706;--green:#16a34a;}
.stApp{background:#fff;}
.stApp, .stApp p, .stApp li, .stApp label, .stApp input, .stApp textarea, .stApp button,
.stApp td, .stApp th, .stMarkdown{font-family:'Inter',system-ui,-apple-system,sans-serif;}
header[data-testid="stHeader"], [data-testid="stToolbar"], #MainMenu, footer{display:none !important;}
.block-container, [data-testid="stMainBlockContainer"]{max-width:1080px;padding-top:0 !important;padding-bottom:3rem;}

/* top bar */
.topbar{display:flex;align-items:center;justify-content:space-between;gap:16px;
  padding:14px 0 12px;border-bottom:1px solid var(--line);margin-bottom:22px;}
.brand{display:flex;align-items:center;gap:10px;}
.logo{width:38px;height:38px;flex:none;}
.wordmark{display:flex;flex-direction:column;line-height:1.02;color:var(--ink);}
.wordmark b{font-size:17px;font-weight:800;letter-spacing:.3px;}
.wordmark span{font-size:10.5px;font-weight:700;letter-spacing:2.2px;color:var(--navy);}
.topnote{font-size:13px;color:var(--muted);text-align:right;}
.topnote b{color:var(--ink2);font-weight:600;}

/* page titles */
.page-title{font-size:26px;font-weight:700;color:var(--ink);margin:4px 0 2px;letter-spacing:-.2px;}
.page-sub{font-size:14px;color:var(--muted);margin-bottom:14px;line-height:1.5;}
.section-title{font-size:19px;font-weight:700;color:var(--ink);margin:26px 0 10px;}
.section-sub{font-size:14px;color:var(--ink2);margin:-4px 0 12px;line-height:1.55;}

/* tabs */
[role="tablist"]{gap:2px;border-bottom:2px solid var(--navy);}
[data-testid="stTab"]{padding:9px 18px !important;border-radius:4px 4px 0 0;}
[data-testid="stTab"] p{font-size:15px;font-weight:500;color:var(--navy);}
[data-testid="stTab"][aria-selected="true"]{background:#eef1f4;}
[data-testid="stTab"][aria-selected="true"] p{color:var(--ink);font-weight:600;}
[data-testid="stTab"]:hover{background:#f4f6f8;}
.stTabs .stTabs [role="tablist"]{border-bottom:1px solid var(--line);}
.stTabs .stTabs [data-testid="stTab"] p{font-size:14px;}

/* inputs and buttons */
.stTextArea label p, .stTextInput label p{font-size:14px;font-weight:600;color:var(--ink);}
.stTextArea textarea{font-size:14.5px;line-height:1.55;}
.stTextArea [data-baseweb="textarea"], .stTextInput [data-baseweb="input"]{background:#fff;border:1px solid #d1d5db;border-radius:6px;}
.stTextArea textarea, .stTextInput input{background:#fff !important;}
.stTextInput input{font-size:14px;}
.stButton>button{border-radius:6px;font-weight:500;font-size:14px;padding:.45rem .9rem;
  border:1px solid #d1d5db;color:var(--ink);background:#fff;}
.stButton>button:hover{border-color:var(--navy);color:var(--navy);background:#f8fafc;}
.stButton>button[kind="primary"], [data-testid="stBaseButton-primary"]{
  background:var(--navy) !important;border-color:var(--navy) !important;color:#fff !important;font-weight:600;}
.stButton>button[kind="primary"]:hover, [data-testid="stBaseButton-primary"]:hover{background:var(--navy-dk) !important;}

/* result header */
.result{border-top:1px solid var(--line);margin-top:18px;padding-top:20px;}
.rh{display:flex;flex-wrap:wrap;align-items:flex-end;gap:18px 34px;}
.rh-label{font-size:22px;font-weight:700;color:var(--ink);}
.rh-meta{font-size:12.5px;color:var(--muted);margin-top:1px;}
.rh-score{display:flex;align-items:baseline;gap:10px;margin-top:8px;}
.big{font-size:44px;font-weight:700;color:var(--ink);line-height:1;letter-spacing:-1px;}
.of{font-size:18px;color:var(--muted);font-weight:500;}
.chip{display:inline-block;font-size:14px;font-weight:600;padding:3px 10px;border-radius:999px;margin-left:4px;}
.chip.high{color:var(--red);background:#fdecec;} .chip.med{color:var(--amber);background:#fdf3e3;}
.chip.low{color:var(--green);background:#e9f7ee;}
.rh-side{border-left:1px solid var(--line);padding-left:30px;display:flex;gap:34px;}
.side-num{font-size:24px;font-weight:600;color:var(--ink);line-height:1.1;}
.side-lbl{font-size:12.5px;color:var(--muted);margin-top:3px;}
.verdict{font-size:15px;color:var(--ink2);margin:14px 0 4px;}
.verdict b{color:var(--ink);}

/* risk bar */
.riskbar{position:relative;margin:22px 0 30px;}
.zones{display:flex;height:8px;border-radius:999px;overflow:hidden;}
.zones .z.low{background:#bfe6cc;} .zones .z.med{background:#f6dcae;} .zones .z.high{background:#f5c0c0;}
.marker{position:absolute;top:-6px;transform:translateX(-50%);}
.marker i{display:block;width:4px;height:20px;border-radius:2px;background:var(--ink);margin:0 auto;}
.zone-labels{display:flex;font-size:12px;color:var(--muted);margin-top:8px;}
.zone-labels span{padding-right:6px;}

/* stats table */
.stats{display:grid;grid-template-columns:1fr 1fr;column-gap:44px;}
.stats table{width:100%;border-collapse:collapse;}
.stats td{padding:9px 2px;border-bottom:1px solid var(--line);font-size:14px;color:var(--ink2);vertical-align:top;}
.stats td:last-child{text-align:right;font-weight:600;color:var(--ink);}
.stats td small{display:block;font-weight:400;color:var(--muted);font-size:12px;margin-top:1px;}
.stats td.tag-red{color:var(--red);} .stats td.tag-green{color:var(--green);}

/* flags */
.flag{display:grid;grid-template-columns:78px 1fr;gap:14px;padding:14px 0;border-bottom:1px solid var(--line);}
.flag:last-child{border-bottom:none;}
.pill{display:inline-block;text-align:center;font-size:11.5px;font-weight:700;letter-spacing:.4px;
  text-transform:uppercase;padding:3px 0;border-radius:4px;width:70px;margin-top:2px;}
.pill.high{color:#b91c1c;background:#fdecec;} .pill.medium{color:#b45309;background:#fdf3e3;}
.pill.low{color:#4b5563;background:#f1f2f4;}
.flag-name{font-size:15px;font-weight:600;color:var(--ink);}
.flag-msg{font-size:14px;color:var(--ink2);margin-top:3px;line-height:1.5;}
.flag-ev{font-size:13px;color:var(--muted);margin-top:6px;}
.flag-ev code{font-size:12.5px;background:#f3f4f6;color:var(--ink);padding:1px 6px;border-radius:4px;}
.none{font-size:14px;color:var(--ink2);padding:14px 0;}

/* highlighted posting */
.posting{white-space:pre-wrap;font-size:14.5px;line-height:1.75;color:var(--ink2);
  border:1px solid var(--line);border-radius:6px;padding:16px 18px;background:#fcfcfd;}
mark.hl-flag{background:#fde2e2;color:#991b1b;padding:1px 2px;border-radius:3px;border-bottom:2px solid #f87171;}
mark.hl-term{background:#fef3c7;color:var(--ink);padding:1px 2px;border-radius:3px;}
.legend{font-size:12.5px;color:var(--muted);margin:2px 0 10px;}

/* next steps */
.steps{counter-reset:s;margin:8px 0 0;padding:0;list-style:none;}
.steps li{counter-increment:s;position:relative;padding:11px 0 11px 40px;border-bottom:1px solid var(--line);
  font-size:14.5px;color:var(--ink2);line-height:1.5;}
.steps li:before{content:counter(s);position:absolute;left:0;top:10px;width:26px;height:26px;border-radius:50%;
  background:#eef1f4;color:var(--navy);font-weight:700;font-size:13px;display:flex;align-items:center;justify-content:center;}

/* empty state */
.empty{border:1px dashed #d1d5db;border-radius:8px;padding:28px;text-align:center;color:var(--muted);
  font-size:14px;margin-top:18px;background:var(--soft);}
.empty b{display:block;color:var(--ink2);font-size:15px;margin-bottom:4px;}

/* how it works */
.kpis{display:grid;grid-template-columns:repeat(5,1fr);border:1px solid var(--line);border-radius:8px;overflow:hidden;}
.kpi{padding:14px 16px;border-right:1px solid var(--line);}
.kpi:last-child{border-right:none;}
.kpi .v{font-size:22px;font-weight:700;color:var(--ink);}
.kpi .l{font-size:12.5px;color:var(--muted);margin-top:2px;line-height:1.35;}
.dtable{width:100%;border-collapse:collapse;font-size:14px;}
.dtable th{text-align:right;font-weight:600;color:var(--ink);padding:9px 10px;border-bottom:2px solid var(--line);background:var(--soft);}
.dtable th:first-child, .dtable td:first-child{text-align:left;}
.dtable td{text-align:right;padding:9px 10px;border-bottom:1px solid var(--line);color:var(--ink2);font-variant-numeric:tabular-nums;}
.dtable tr.used td{background:#f1f5fb;color:var(--ink);font-weight:600;}
.badge{font-size:11px;font-weight:700;color:var(--navy);background:#dde6ef;border-radius:4px;padding:2px 6px;margin-left:8px;}
.cm{border-collapse:collapse;font-size:14px;margin-top:4px;}
.cm th{font-weight:600;color:var(--muted);font-size:12.5px;padding:6px 10px;}
.cm td{width:120px;height:64px;text-align:center;font-size:22px;font-weight:700;border:2px solid #fff;}
.cm td small{display:block;font-size:11.5px;font-weight:500;margin-top:2px;}
.cm .ok{background:#e9f2fb;color:var(--navy);} .cm .bad{background:#fdecec;color:#b91c1c;}
.formula{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:13.5px;background:var(--soft);
  border:1px solid var(--line);border-radius:6px;padding:12px 14px;color:var(--ink);margin:10px 0;}
.prose{font-size:14.5px;color:var(--ink2);line-height:1.6;}
.prose li{margin-bottom:6px;}
.prose a{color:#1d4ed8;}
.chart-title{font-size:15px;font-weight:600;color:var(--ink);margin:6px 0 0;}
.chart-sub{font-size:12.5px;color:var(--muted);margin-bottom:4px;}
.foot{border-top:1px solid var(--line);margin-top:40px;padding-top:14px;font-size:12.5px;color:var(--muted);}

@media (max-width:760px){
  .stats{grid-template-columns:1fr;} .rh-side{border-left:none;padding-left:0;}
  .kpis{grid-template-columns:1fr 1fr;} .kpi{border-bottom:1px solid var(--line);}
  .topnote{display:none;} .big{font-size:38px;}
}
</style>
"""


# --------------------------------------------------------------------------- helpers
@st.cache_resource
def get_model():
    return load_model()


bundle = get_model()


def set_text(value):
    st.session_state["posting"] = value
    st.session_state.pop("result", None)


def email_info(text, contact):
    """Classify the first email address found: personal provider or company domain."""
    emails = re.findall(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+", text or "")
    if contact:
        emails.insert(0, contact.strip())
    if not emails:
        return "Not given", "", ""
    domain = emails[0].lower().split("@")[-1]
    if domain in PERSONAL_EMAIL_DOMAINS:
        return "Personal address", domain, "tag-red"
    return "Company domain", domain, "tag-green"


def chart_style(chart):
    return (chart.configure(font="Inter")
            .configure_view(strokeWidth=0)
            .configure_axis(labelColor="#6b7280", titleColor="#6b7280", labelFontSize=12,
                            titleFontSize=12, titleFontWeight=500, domainColor="#d1d5db",
                            tickColor="#d1d5db", gridColor="#f1f2f4", labelLimit=240)
            .configure_legend(labelColor="#374151", orient="top", labelFontSize=12,
                              symbolType="square"))


# --------------------------------------------------------------------------- page
st.html(CSS)
st.html(f"""
<div class="topbar">
  <div class="brand">{LOGO}<div class="wordmark"><b>JOB CATFISH</b><span>DETECTOR</span></div></div>
  <div class="topnote">Is that job real? <b>Check before you send anything.</b></div>
</div>
""")

tab_check, tab_how = st.tabs(["Check a posting", "How it works"])

# =========================================================================== CHECK
with tab_check:
    c_title, c_scam, c_real = st.columns([3, 1, 1], vertical_alignment="bottom")
    c_title.html("""<div class="page-title">Check a job posting</div>
<div class="page-sub" style="margin-bottom:2px">Paste the whole post: title, company, description and how
to apply. You'll get a scam-risk score and the reasons behind it.</div>""")
    c_scam.button("Scam example", on_click=set_text, args=(SCAM_EXAMPLE,), width="stretch")
    c_real.button("Real example", on_click=set_text, args=(REAL_EXAMPLE,), width="stretch")

    text = st.text_area("Job posting", key="posting", height=210, label_visibility="collapsed",
                        placeholder="Paste a job or internship posting here...")
    c_email, c_clear, c_go = st.columns([3.2, 0.8, 1.2], vertical_alignment="bottom")
    email = c_email.text_input("Recruiter's email (optional)", placeholder="name@company.com")
    c_clear.button("Clear", on_click=set_text, args=("",), width="stretch")
    go = c_go.button("Check posting", type="primary", width="stretch")

    if go:
        if len(text.split()) < 5:
            st.warning("Paste the posting first. A few sentences is the minimum.")
        else:
            with st.spinner("Reading the posting..."):
                st.session_state["result"] = assess(bundle, text, contact_email=email or None)
                st.session_state["result_text"] = text
                st.session_state["result_email"] = email

    res = st.session_state.get("result")
    if not res:
        st.html("""<div class="empty"><b>No posting checked yet</b>
Paste a posting above and press Check posting, or load one of the examples.</div>""")
    else:
        rtext = st.session_state.get("result_text", text)
        lvl = LEVELS[res["level"]]
        flags = sorted(res["flags"], key=lambda f: SEVERITY_ORDER[f["severity"]])
        counts = {s: sum(f["severity"] == s for f in flags) for s in ("high", "medium", "low")}
        flagged = res["ml_probability"] >= bundle["threshold"]
        e_label, e_domain, e_css = email_info(rtext, st.session_state.get("result_email"))
        n_words = len(rtext.split())
        score = res["score"]
        # Every posting has some words that lean "scam"; only call them out when the model is worried.
        terms = res["terms"] if res["ml_probability"] >= 0.25 else []

        st.html(f"""
<div class="result">
  <div class="rh">
    <div>
      <div class="rh-label">Scam risk score</div>
      <div class="rh-meta">Text model and red-flag rules combined. Higher means more likely a scam.</div>
      <div class="rh-score"><span class="big">{score}</span><span class="of">/ 100</span>
        <span class="chip {lvl['css']}">{lvl['chip']}</span></div>
    </div>
    <div class="rh-side">
      <div><div class="side-num">{res['ml_probability']:.0%}</div><div class="side-lbl">Text model</div></div>
      <div><div class="side-num">{len(flags)}</div><div class="side-lbl">Red flags</div></div>
    </div>
  </div>
  <div class="verdict"><b>{lvl['tag']}</b> {lvl['verdict']}</div>
  <div class="riskbar">
    <div class="zones"><div class="z low" style="width:35%"></div><div class="z med" style="width:25%"></div>
      <div class="z high" style="width:40%"></div></div>
    <div class="marker" style="left:{min(max(score, 1), 99)}%"><i></i></div>
    <div class="zone-labels"><span style="width:35%">Low risk, 0 to 34</span>
      <span style="width:25%">Medium, 35 to 59</span><span style="width:40%">High risk, 60 to 100</span></div>
  </div>
  <div class="stats">
    <table>
      <tr><td>Risk score</td><td>{score} / 100</td></tr>
      <tr><td>Text model probability<small>Chance the wording matches known scams</small></td>
          <td>{res['ml_probability']:.1%}</td></tr>
      <tr><td>Text model verdict<small>Flags anything at or above {bundle['threshold']:.2f}</small></td>
          <td class="{'tag-red' if flagged else 'tag-green'}">{'Flagged' if flagged else 'Not flagged'}</td></tr>
      <tr><td>Rule score<small>Weighted share of red-flag points</small></td><td>{res['rule_score']:.0%}</td></tr>
    </table>
    <table>
      <tr><td>Red flags</td><td>{len(flags)}<small>{counts['high']} high, {counts['medium']} medium, {counts['low']} low</small></td></tr>
      <tr><td>Recruiter email</td><td class="{e_css}">{e_label}<small>{e_domain}</small></td></tr>
      <tr><td>Words in posting</td><td>{n_words:,}</td></tr>
      <tr><td>Suspicious words found<small>Shown when the text model is above 25%</small></td><td>{len(terms)}</td></tr>
    </table>
  </div>
</div>
""")

        t_flags, t_text, t_next = st.tabs([f"Red flags ({len(flags)})", "Highlighted posting",
                                           "What to do next"])
        with t_flags:
            if flags:
                rows = "".join(f"""
<div class="flag"><div><span class="pill {f['severity']}">{f['severity']}</span></div>
<div><div class="flag-name">{f['name']}</div><div class="flag-msg">{f['message']}</div>
<div class="flag-ev">Matched <code>{f['evidence']}</code></div></div></div>""" for f in flags)
                st.html(rows)
            else:
                st.html('<div class="none">None of the red-flag rules matched this posting.</div>')
        with t_text:
            marked = highlight(rtext, [f["evidence"] for f in flags if f["id"] != "too_short"],
                               terms)
            st.html(f"""<div class="legend"><mark class="hl-flag">red</mark> matched a red-flag rule
&nbsp;·&nbsp; <mark class="hl-term">yellow</mark> a word the model links to scams</div>
<div class="posting">{marked}</div>""")
        with t_next:
            items = "".join(f"<li>{s}</li>" for s in NEXT_STEPS[res["level"]])
            st.html(f'<ol class="steps">{items}</ol>')

    st.html("""<div class="foot">This is a screening tool. A low score doesn't prove a posting is safe,
so verify the company yourself before sharing anything personal.</div>""")

# =========================================================================== HOW
with tab_how:
    eda = bundle["eda"]
    cm = bundle["confusion_matrix"]
    tn, fp, fn, tp = cm[0][0], cm[0][1], cm[1][0], cm[1][1]
    n_total = eda["n_real"] + eda["n_fake"]
    app_row = next(m for m in bundle["metrics"] if "tuned" in m["model"])

    st.html(f"""<div class="page-title">How it works</div>
<div class="page-sub">Two checks run on every posting: a text model trained on real job ads, and a set of
hand-written rules for scam tactics. Their results are combined into one score.</div>
<div class="kpis">
  <div class="kpi"><div class="v">{n_total:,}</div><div class="l">Labelled postings used</div></div>
  <div class="kpi"><div class="v">{eda['fake_share']:.1%}</div><div class="l">Of them are fake</div></div>
  <div class="kpi"><div class="v">{tp} / {tp + fn}</div><div class="l">Scams caught in the test set</div></div>
  <div class="kpi"><div class="v">{app_row['precision']:.0%}</div><div class="l">Of flagged posts that were really fake</div></div>
  <div class="kpi"><div class="v">{app_row['pr_auc']:.3f}</div><div class="l">PR-AUC (1.0 is perfect)</div></div>
</div>""")

    st.html(f"""<div class="section-title">How the score is calculated</div>
<div class="prose"><ol>
<li><b>Text model.</b> The posting is turned into word and two-word-phrase features (TF-IDF) and passed to a
logistic regression trained on {bundle['n_train']:,} postings. It returns the probability that the wording
matches known scams.</li>
<li><b>Red-flag rules.</b> Eleven checks look for specific tactics: fees, fake checks, requests for an SSN or
bank details, crypto or gift-card payment, chat-app-only interviews, reshipping, pay that's too good,
urgency, personal email addresses and very short posts. High-severity rules count 3 points, medium 2,
low 1, and 6 points fills the rule score.</li>
<li><b>Combined score.</b> The model counts for 60% and the rules for 40%. A single high-severity flag
lifts the score to at least 60, because one of those on its own is reason enough to stop.</li>
</ol></div>
<div class="formula">score = 100 × (0.6 × model probability + 0.4 × rule score)</div>""")

    rows = []
    for m in bundle["metrics"]:
        used = m is app_row
        name = m["model"] + ('<span class="badge">USED IN APP</span>' if used else "")
        rows.append(f"<tr class=\"{'used' if used else ''}\"><td>{name}</td><td>{m['precision']:.3f}</td>"
                    f"<td>{m['recall']:.3f}</td><td>{m['f1']:.3f}</td><td>{m['pr_auc']:.3f}</td></tr>")
    st.html(f"""<div class="section-title">Model results</div>
<div class="section-sub">Tested on {bundle['n_test']:,} postings the model never saw during training.
A model that always answers "real" would be {bundle['baseline_accuracy']:.1%} accurate here and still miss
every scam, so the table scores the fake class with precision, recall and F1 instead.</div>
<table class="dtable"><tr><th>Model</th><th>Precision</th><th>Recall</th><th>F1</th><th>PR-AUC</th></tr>
{''.join(rows)}</table>
<div class="section-sub" style="margin-top:12px">The app lowers the decision threshold to
{bundle['threshold']:.2f}, picked with 5-fold cross-validation to catch at least 85% of scams. Missing a
scam costs a job seeker more than a false alarm does, so we traded a little precision for recall. The metadata
model scores slightly higher, but it needs the company logo and screening questions, which people pasting
text can't give.</div>""")

    col_cm, col_words = st.columns([1, 1.25], gap="large")
    with col_cm:
        st.html(f"""<div class="chart-title">Test set, app model</div>
<div class="chart-sub">Rows are the real answer, columns are the prediction</div>
<table class="cm"><tr><th></th><th>Predicted real</th><th>Predicted fake</th></tr>
<tr><th>Real</th><td class="ok">{tn:,}<small>correct</small></td><td class="bad">{fp}<small>false alarms</small></td></tr>
<tr><th>Fake</th><td class="bad">{fn}<small>missed</small></td><td class="ok">{tp}<small>caught</small></td></tr></table>""")
    with col_words:
        st.html('<div class="chart-title">Words the model links to scams</div>'
                '<div class="chart-sub">Largest logistic regression weights</div>')
        words = pd.DataFrame(bundle["top_words"][:12], columns=["word", "weight"])
        ch = alt.Chart(words).mark_bar(color="#dc2626", cornerRadiusEnd=2, height=13).encode(
            x=alt.X("weight:Q", title="Weight toward 'fake'", axis=alt.Axis(tickCount=5)),
            y=alt.Y("word:N", sort="-x", title=None, axis=alt.Axis(labelOverlap=False)),
            tooltip=["word", alt.Tooltip("weight:Q", format=".2f")])
        st.altair_chart(chart_style(ch.properties(height=320)), width="stretch")

    st.html('<div class="section-title">What the data shows</div>')
    col_a, col_b = st.columns(2, gap="large")
    with col_a:
        st.html('<div class="chart-title">Missing company details go with scams</div>'
                '<div class="chart-sub">Share of postings that are fake</div>')
        sig = pd.DataFrame([{"signal": k, "rate": v, "has": "Present" if k.endswith("yes") else "Missing"}
                            for k, v in eda["fraud_rate_by_signal"].items()])
        sig["group"] = sig["signal"].str.split(":").str[0]
        base = alt.Chart(sig).encode(
            y=alt.Y("group:N", title=None),
            yOffset=alt.YOffset("has:N", sort=["Present", "Missing"]),
            x=alt.X("rate:Q", title=None, axis=alt.Axis(format="%", tickCount=4),
                    scale=alt.Scale(domain=[0, 0.19])))
        bars = base.mark_bar(height=14, cornerRadiusEnd=2).encode(
            color=alt.Color("has:N", title=None, sort=["Present", "Missing"],
                            scale=alt.Scale(domain=["Present", "Missing"], range=["#2c4a63", "#dc2626"])),
            tooltip=["signal", alt.Tooltip("rate:Q", format=".1%")])
        labels = base.mark_text(align="left", dx=4, fontSize=11.5, color="#374151").encode(
            text=alt.Text("rate:Q", format=".1%"))
        st.altair_chart(chart_style((bars + labels).properties(height=230)), width="stretch")
    with col_b:
        st.html(f'<div class="chart-title">Fake postings are shorter</div>'
                f'<div class="chart-sub">Median {eda["median_words_fake"]} words for fake, '
                f'{eda["median_words_real"]} for real</div>')
        lh = eda["length_hist"]
        real_total, fake_total = sum(lh["real"]), sum(lh["fake"])
        dist = pd.DataFrame(
            [{"words": b, "share": r / real_total, "type": "Real"} for b, r in zip(lh["bin_start"], lh["real"])]
            + [{"words": b, "share": f / fake_total, "type": "Fake"} for b, f in zip(lh["bin_start"], lh["fake"])])
        ch = alt.Chart(dist).mark_area(opacity=0.35, interpolate="monotone", line=True).encode(
            x=alt.X("words:Q", title="Words in posting"),
            y=alt.Y("share:Q", title=None, axis=alt.Axis(format="%"), stack=None),
            color=alt.Color("type:N", title=None, sort=["Real", "Fake"],
                            scale=alt.Scale(domain=["Real", "Fake"], range=["#2c4a63", "#dc2626"])),
            tooltip=["type", "words", alt.Tooltip("share:Q", format=".1%")])
        st.altair_chart(chart_style(ch.properties(height=230)), width="stretch")

    st.html('<div class="chart-title" style="margin-top:14px">Industries with the highest share of fake '
            'postings</div><div class="chart-sub">Industries with at least 50 postings</div>')
    ind = pd.DataFrame(list(eda["top_industries"].items()), columns=["industry", "rate"])
    base = alt.Chart(ind).encode(y=alt.Y("industry:N", sort="-x", title=None),
                                 x=alt.X("rate:Q", title=None, axis=alt.Axis(format="%", tickCount=5),
                                         scale=alt.Scale(domain=[0, 0.45])))
    ch = (base.mark_bar(color="#dc2626", height=16, cornerRadiusEnd=2)
          .encode(tooltip=["industry", alt.Tooltip("rate:Q", format=".1%")])
          + base.mark_text(align="left", dx=4, fontSize=11.5, color="#374151")
          .encode(text=alt.Text("rate:Q", format=".0%")))
    st.altair_chart(chart_style(ch.properties(height=250)), width="stretch")

    st.html("""<div class="section-title">Limitations</div>
<div class="prose"><ul>
<li>The training data comes from the 2010s and is mostly US postings in English. Newer scam styles are covered
by the rules, not the model.</li>
<li>The rules can fire on real posts, for example a legitimate company that mentions WhatsApp.</li>
<li>The model has never seen non-English postings, so its score for those means little.</li>
</ul></div>
<div class="section-title">Data</div>
<div class="prose">Employment Scam Aegean Dataset (EMSCAD) from the University of the Aegean, published on Kaggle
as <a href="https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction" target="_blank">
Real / Fake Job Posting Prediction</a> (CC0). 17,880 postings, 15,972 after removing duplicates.</div>
<div class="foot">Job Catfish Detector · built by Minh Triet Nguyen and Khac Trung Nguyen for Arbiter Hacks V1</div>""")
