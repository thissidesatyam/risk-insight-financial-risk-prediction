# Risk Insight — Financial Risk & Loan Default Prediction System

> **Project Developed By:** Satyam Kumar

An industry-grade machine learning system for predicting loan defaults and generating applicant risk scores. Built with Python, Streamlit, scikit-learn, and XGBoost.

---

## Features

| Feature | Description |
|---|---|
| Data Pipeline | Automated cleaning, imputation, and feature engineering |
| EDA | 10+ interactive Plotly visualizations |
| ML Models | Random Forest + XGBoost with balanced class handling |
| Risk Scoring | Low / Medium / High tiers from predicted default probability |
| Interactive UI | Streamlit dashboard with real-time predictions |
| Model Persistence | Save / load trained models via joblib |

---

## Project Structure

```
loan-risk-system/
├── app.py                        # Main Streamlit application
├── requirements.txt              # Python dependencies
├── README.md                     # This file
│
├── .streamlit/
│   └── config.toml               # Streamlit server + theme configuration
│
├── src/
│   ├── data/
│   │   └── preprocessing.py      # Data loading, cleaning, feature engineering
│   ├── models/
│   │   └── train.py              # Model definitions, training, evaluation, persistence
│   ├── visualization/
│   │   └── plots.py              # All Plotly chart functions
│   └── utils/
│       └── helpers.py            # Risk classification, formatting, portfolio stats
│
├── data/
│   ├── raw/                      # Place raw CSVs here
│   └── processed/                # Auto-generated cleaned data
│
└── models/                       # Saved model artefacts (auto-created after training)
    ├── random_forest.pkl
    ├── xgboost.pkl
    ├── scaler.pkl
    ├── encoders.pkl
    └── feature_names.pkl
```

---

## Dataset

The system generates a **realistic synthetic dataset** (5,000 records by default) with:

| Feature | Description |
|---|---|
| `age` | Applicant age (21–70) |
| `income` | Annual income (log-normal distribution) |
| `loan_amount` | Requested loan amount |
| `credit_score` | FICO-style score (300–850) |
| `employment_years` | Years of employment |
| `debt_to_income_ratio` | DTI ratio (0–60 %) |
| `num_open_accounts` | Open credit lines |
| `num_delinquencies` | Past delinquencies |
| `loan_term_months` | Loan term in months |
| `education` | Education level |
| `home_ownership` | RENT / OWN / MORTGAGE |
| `loan_purpose` | Reason for the loan |
| `employment_status` | EMPLOYED / SELF_EMPLOYED / PART_TIME / UNEMPLOYED |
| `default` | **Target** — 1 = defaulted, 0 = repaid |

Default labels are generated from a logistic function that weights credit score (40 %), DTI (25 %), delinquencies (20 %), income (10 %), and loan-to-income (5 %).

You can also upload your own CSV — just make sure column names match the above.

---

## Models

### Random Forest
- 300 estimators, max depth 12
- `class_weight='balanced'` to handle class imbalance
- Parallelised with `n_jobs=-1`

### XGBoost
- 300 estimators, max depth 6, learning rate 0.05
- `scale_pos_weight=4` to compensate for the minority default class
- Subsample + column sample for regularisation

---

## Risk Score Tiers

| Tier | Default Probability | Recommendation |
|---|---|---|
| ✅ Low | < 35 % | Approve |
| ⚠️ Medium | 35 – 65 % | Review (collateral / co-signer) |
| 🔴 High | > 65 % | Decline |

---

## How to Run

```bash
# Install dependencies
pip install -r requirements.txt

# Launch dashboard
streamlit run app.py --server.port 5000
```

---

## Workflow

1. **Generate or upload** a dataset from the sidebar
2. Explore the **EDA** section for data insights
3. Click **Train Both Models** in the Model Training section
4. Go to **Risk Prediction** and fill in an applicant's details for an instant assessment

---

## Tech Stack

| Library | Purpose |
|---|---|
| Streamlit | Interactive web dashboard |
| scikit-learn | Random Forest, preprocessing, metrics |
| XGBoost | Gradient boosting classifier |
| Plotly | Interactive charts |
| pandas / numpy | Data manipulation |
| joblib | Model serialisation |

---

## Extending the System

- **Real data**: Replace `generate_sample_dataset()` with your own CSV loader
- **More models**: Add LightGBM, CatBoost, or a neural network in `src/models/train.py`
- **Hyperparameter tuning**: Wrap models in `sklearn.model_selection.GridSearchCV`
- **SHAP explanations**: Add `shap` to `requirements.txt` and a new visualization tab
- **Database**: Swap the file-based `data/` folder for a PostgreSQL connector
