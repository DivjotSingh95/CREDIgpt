# CREDIgpt: Credit Risk Platform

**Which loan applicants are likely to default?** CREDIgpt is a web app that scores applicants with machine learning, shows the risk of the whole portfolio on a dashboard, and answers questions about it in plain English.

## The problem

Lenders lose money when borrowers don't repay, but rejecting too many people loses good customers. Going through every application by hand is slow. A lender needs to know **which applications to look at first, and why**.

## How it helps

- **Prioritise reviews:** every applicant gets a default probability and a risk band
- **See portfolio risk:** exposure, risk levels and main risk drivers in one dashboard
- **Test "what if":** change income, loan amount or credit ratings and see how the risk moves
- **Upload any file:** CSV or Excel columns are matched to the model automatically
- **Ask questions:** a chat assistant explains the loaded portfolio

## Model results

Tested on 61,503 applicants held out from the Home Credit Default Risk data.

| Metric | Result |
|---|---|
| ROC AUC | 0.759 |
| Defaulters caught (recall) | 66% |
| Precision | 17% |
| Accuracy | 72% |

**What this means for a lender**

| Group | Share of applicants | Actual default rate |
|---|---|---|
| Flagged as risky | 31% | 17.4% |
| Not flagged | 69% | 4.0% |
| Everyone | 100% | 8.1% |

By reviewing about **31% of applicants, a lender would find 66% of the defaulters**. Flagged applicants default over 4 times as often as the rest. Most flagged people still repay, so the flag should mean "review this", not "reject".

The strongest signals are external credit scores, followed by education, gender and employment details.

## Tech stack

- **Model:** XGBoost, Scikit-learn, Pandas
- **Backend:** FastAPI
- **Frontend:** HTML, CSS, JavaScript, Chart.js
- **Chat and column matching:** Gemini API, with a rule-based fallback when no key is set
- **Database:** PostgreSQL (optional)

## Run it

```bash
pip install -r requirements.txt
python server.py
```

Open http://127.0.0.1:8000 and load a sample dataset from the menu.

**Optional settings (environment variables)**
- `GEMINI_API_KEY` turns on the AI chat. The key stays on the server.
- `DB_HOST`, `DB_PORT`, `DB_NAME`, `DB_USER`, `DB_PASSWORD` save results to PostgreSQL. This also needs `pip install sqlalchemy psycopg2-binary`.

## Project structure

| Path | What it is |
|---|---|
| `server.py` | FastAPI backend |
| `static/index.html` | Web app |
| `extract_features.py`, `train_xgboost.py` | Feature preparation and model training |
| `xgboost_default_model.json`, `model_report.txt` | Trained model and its full report |
| `utils/`, `database/` | Column matching, validation and database code |
| `tests/` | Scripts that check the running API |
| `app.py`, `pages/` | Scoring functions, and the first Streamlit version. Run that version on your own computer only |
| `docs/` | Detailed technical documentation |

## Limitations

- The results above are for the XGBoost model. The app then adds hand-set risk weights, for example for very high debt, and these have not been tested against real outcomes.
- The test data was also used to decide when to stop training, so real performance may be a little lower.
- The model uses gender and age. A real lender would need a fairness and legal review before using it.
- This is a learning project, not a tool for real lending decisions.

**Data:** [Home Credit Default Risk](https://www.kaggle.com/c/home-credit-default-risk) on Kaggle.
