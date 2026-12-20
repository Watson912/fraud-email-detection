# Job Catfish Detector

Paste the a job posting or internship opportunity here to receive a scam risk score, along with specific warning signs. Arbiter Hacks V1.
Built by Minh Triet Nguyen and Khac Trung Nguyen for Arbiter Hacks V1 (General track).

Demo video: https://youtu.be/c4_1v8T5Enk

![Share of fake postings when company details are missing](assets/eda_fraud_by_signal.png)

## Why we built it

We're students looking for internships, which puts us in the group these scams aim at. The usual tricks are a "training fee", a check you're asked to deposit, a request for your SSN before any interview, or an interview held only over Telegram. In the dataset we used, only 4.5% of postings are fake, but one of them is enough to cost a student real money.

## How it works

Every posting goes through two checks.

The first is a text model. It turns the posting into word and two-word-phrase features (TF-IDF) and runs a logistic regression trained on about 13,001 labelled postings. The output is the probability that the wording looks like known scams.

The second is a set of 11 rules we wrote for specific tactics: upfront fees, fake checks, requests for an SSN or bank details, crypto or gift-card payment, chat-app-only interviews, reshipping, pay that's too good to be true, urgency, personal email addresses and very short posts. The model learned from postings written in the 2010s, so the rules are there to catch newer tricks it has never seen. Each rule explains itself in plain English when it fires.

The two results are combined like this:

```
score = 100 × (0.6 × model probability + 0.4 × rule score)
```

High-severity rules are worth 3 points, medium 2 and low 1, and 6 points fills the rule score. If any high-severity rule fires, the score goes to at least 60, because something like a request for your SSN is reason enough to stop on its own. Scores under 35 are low risk, 35 to 59 medium, and 60 or more high.

## Results

Fake postings are rare in this data, so a model that always answers "real" is already 95.5% accurate while catching zero scams. Accuracy is the wrong yardstick here. We scored the fake class instead, with precision, recall, F1 and PR-AUC, on a stratified 20% test set of 3,195 postings the model never saw.

| Model | Precision | Recall | F1 | PR-AUC |
|---|---|---|---|---|
| Baseline (always "real") | 0.000 | 0.000 | 0.000 | 0.045 |
| TF-IDF + logistic regression, threshold 0.5 | 0.807 | 0.790 | 0.799 | 0.878 |
| TF-IDF + logistic regression, threshold 0.38 (used in the app) | 0.750 | 0.839 | 0.792 | 0.878 |
| TF-IDF + linear SVM | 0.877 | 0.748 | 0.808 | 0.886 |
| TF-IDF + metadata + logistic regression | 0.760 | 0.818 | 0.788 | 0.892 |

We lowered the threshold to 0.38 using 5-fold cross-validation on the training set, aiming to catch at least 85% of scams. Missing a scam hurts a job seeker more than a false alarm does, so we gave up some precision for recall. On the test set the app model catches 120 of 143 fake postings and raises 40 false alarms out of 3,052 real ones.

The metadata model is slightly better on PR-AUC, but it needs to know whether the posting had a company logo and screening questions. Someone pasting text into the app can't tell it that, so the app uses the text-only model.

| | |
|---|---|
| ![Confusion matrix](assets/confusion_matrix.png) | ![Words the model links to scams](assets/top_scam_words.png) |

## Running it

On Windows, double-click `run_app.bat`. It installs the packages and opens the app in your browser.

Anywhere else:

```bash
pip install -r requirements.txt
python -m streamlit run app.py
```

To retrain the model and redraw the charts, download the dataset (link below) to `data/fake_job_postings.csv` and run:

```bash
python src/train.py data/fake_job_postings.csv
```

## Project layout

```
job-catfish-detector/
├── app.py              Streamlit app
├── run_app.bat         one-click launcher for Windows
├── src/
│   ├── train.py        charts, training and evaluation
│   ├── rules.py        the red-flag rules
│   └── scorer.py       combines the model and the rules into one score
├── models/
│   ├── model.joblib    trained pipeline, threshold and metrics
│   └── metrics.json
├── assets/             charts used in this README
├── .streamlit/         theme settings
└── requirements.txt
```

## Data

[Real / Fake Job Posting Prediction](https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction) on Kaggle (CC0). It comes from the Employment Scam Aegean Dataset (EMSCAD) by the Laboratory of Information & Communication Systems Security at the University of the Aegean. There are 17,880 postings, 15,972 after we removed duplicates, and 714 of those are fake.

## Limitations

The training data is from the 2010s and mostly covers English-language postings in the US. Newer scam styles depend on the rules, not the model, and the model's score means little for postings in other languages.

The rules can also fire on real posts. A legitimate company that lists a WhatsApp number will get a medium flag.

The score is a screening aid. A low score doesn't prove a posting is safe.

## What we'd add next

We'd like the app to accept a link to a posting instead of pasted text, and to add recent student-focused scams (fake internships especially) to the training data. A browser extension that checks postings on job boards as you scroll would be the bigger version of this.

## Team

Minh Triet Nguyen and Khac Trung Nguyen.

## Built with

Python, scikit-learn, pandas, Streamlit, Altair and matplotlib.
