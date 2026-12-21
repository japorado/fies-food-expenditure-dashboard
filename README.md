# 🇵🇭 FIES 2012 — Household Food Expenditure Dashboard

A machine learning project on the **2012 Family Income and Expenditure Survey (FIES), Vol. 1** that:

- Cleans and preprocesses the PSA microdata.
- Uploads the cleaned data to a **Supabase (PostgreSQL)** database.
- Trains a **regression model** to estimate **annual household food expenditure (`t_food`)**.
- Serves an interactive **Gradio dashboard** for single-household "what-if" estimates and batch estimates from a CSV.

---

## 👥 Team Members

> DAT204M – Group 2

- **Kiona Aguana**
- **Jonalaine Aporado**
- **Erwin Espiritu**
- **Dustin Jamias**
- **Hillary Laqui**
- **Vince Tadeo**

---

## 🔗 Live Dashboard

Hosted on **Hugging Face Spaces** from `app/app.py`:
👉 https://huggingface.co/spaces/jonalaineaporado/dat204m-fies-food-dashboard

---

## 📊 Results

Target: `t_food`, annual household food expenditure (PHP, 2012 pesos). Every row below uses the same
80/20 train/test split (seed 42) on its own set of rows and reports error on the held-out 20%.
Reproduce with `python -m src.evaluate` (writes `outputs/metrics.csv`).

| Model | Rows | R² | RMSE (PHP) | MAE (PHP) |
|---|---:|---:|---:|---:|
| Mean baseline (predict the average) | 40,171 | 0.000 | 47,958 | 34,645 |
| Linear, shipped features, first 20,000 rows (the shipped model) | 20,000 | 0.620 | 28,110 | 19,192 |
| Linear, shipped features, all rows | 40,171 | 0.646 | 28,526 | 19,481 |
| Linear, income + household only (no spending totals) | 40,171 | 0.454 | 35,445 | 24,096 |
| Gradient boosting, shipped features | 40,171 | 0.766 | 23,183 | 15,177 |
| Gradient boosting, income + household only | 40,171 | 0.739 | 24,517 | 15,951 |

What this shows:

- **The shipped model is far better than guessing the average.** Predicting the mean gives an RMSE of about ₱48,000; the shipped linear model gets about ₱28,000 (R² ≈ 0.62).
- **The spending totals do much of the work.** Dropping `t_nfood`, housing, transport, education and health spending lowers the linear model's R² from 0.646 to 0.454.
- **A non-linear model does better with the same inputs.** Gradient boosting reaches R² 0.766 on the shipped features, and R² 0.739 on income and household characteristics alone, which is better than the linear model with the spending totals (0.646). Only the linear model is deployed.
- **The shipped model was trained on the first 20,000 rows, not a random sample.** The Supabase query used `LIMIT 20000` with no `ORDER BY`, so the sample follows the file's row order. Region codes 9 and 12 do not appear in those rows at all. Refitting on all 40,171 rows gives R² 0.646 (second row vs. third row), so the effect here is small, but a random sample or the full table is the safer choice.

Limits to keep in mind:

- Single split, default settings, no cross-validation or tuning.
- Survey weights (`rfact`) are dropped during cleaning, so results describe the sample, not the national population.
- `t_nfood` and the other spending totals come from the same expenditure module as `t_food`. In practice you would not know a household's non-food spending without also knowing what it spends on food. Read the output as "estimated food spending given these other spending levels", or as a baseline, and not as a forecast from income alone.
- Region and urban/rural are collected by the dashboard form for the explanatory text only. The model does not use them.
- The dashboard compares each estimate with the **average of the FIES sample used to train the model (₱78,070)**. That is an unweighted sample mean, not an official national figure.

---

## 🧩 Model Overview

- **Target:** `t_food`, total annual household food expenditure.
- **Features:** `pcinc` (per-capita income), `fsize`, `members`, `age` and `sex` of the household head, `t_nfood`, `t_housing_water`, `t_transport`, `t_education`, `t_health`.
- **Model:** scikit-learn `LinearRegression`, kept simple so coefficients stay interpretable.
- **Findings from the analysis notebook:** income and non-food spending are the strongest predictors, consistent with Engel's law (the food share of spending falls as income rises while absolute food spending still rises). Larger households spend more on food in total.
- **Collinearity:** `outputs/vif_summary.csv` is a variance-inflation-factor table that no script in this repository generates. `src/cleaning.py` removes columns by name (see below), not by VIF.

---

## 📁 Repository Structure

```text
├── app/
│   ├── app.py                 # Gradio dashboard (single household + batch CSV)
│   └── model.pkl              # Shipped model + feature list (tracked on purpose)
├── data/
│   ├── raw/                   # Original PSA file (not tracked; see Data Availability)
│   └── processed/
│       └── fies_puf_2012_vol1.csv   # Cleaned data (tracked, ~12 MB)
├── notebook/
│   └── analysis.ipynb         # EDA, Supabase loading, model training
├── outputs/
│   ├── metrics.csv            # Written by src/evaluate.py
│   └── vif_summary.csv        # VIF table (not generated by the scripts here)
├── src/
│   ├── cleaning.py            # Cleaning pipeline
│   ├── db_upload.py           # Upload cleaned data to Supabase
│   ├── modeling.py            # Shared features, split and helpers
│   ├── train_model.py         # Train and save app/model.pkl
│   └── evaluate.py            # Reproducible model comparison (no database needed)
├── tests/                     # pytest: cleaning, shipped model, evaluation, dashboard
├── .github/workflows/ci.yml   # flake8 + pytest on every push and pull request
├── .env.example               # Template for the Supabase connection string
├── Dockerfile
├── docker-compose.yml
├── pytest.ini
├── requirements.txt           # Runtime dependencies
└── requirements-dev.txt       # flake8, pytest
```

---

## Data Availability

The raw **FIES 2012 Public Use File (Vol. 1)** is not stored in the repository because of its size.

- **Source:** Philippine Statistics Authority (PSA), 2012 FIES, Vol. 1, CSV.
- **Download:** https://drive.google.com/drive/folders/1V_rgGCf_wRw6_rFGMZgJSr_Ii6VBhQIw?usp=drive_link
- Save it as `data/raw/FIES_PUF_2012_Vol.1.csv`.

The **cleaned** file (`data/processed/fies_puf_2012_vol1.csv`, 40,171 households) is tracked so that training and
evaluation can be reproduced without Supabase or the raw file.

> The data is released by the PSA for academic and research use. Users are responsible for complying with the PSA's data use policies.

---

## ⚙️ Setup and Usage

Requires Python 3.9+ (CI uses 3.10).

```bash
git clone <this repository's URL>
cd <repository folder>

python -m venv venv
venv\Scripts\activate            # Windows
# source venv/bin/activate       # macOS / Linux

pip install -r requirements.txt
pip install -r requirements-dev.txt   # optional: flake8, pytest
```

Run everything from the repository root.

| Goal | Command |
|---|---|
| Run the dashboard locally | `python app/app.py` (opens at http://127.0.0.1:7860) |
| Reproduce the results table | `python -m src.evaluate` |
| Run the tests | `pytest -q` |
| Lint (as CI does) | `flake8 src app tests --max-line-length=100` |

### Rebuilding the data and model (optional)

1. **Clean the raw data** (needs `data/raw/FIES_PUF_2012_Vol.1.csv`):
   `python src/cleaning.py`
   This normalizes column names, converts numeric strings, fills missing values with 0, removes duplicate rows, and drops food-component, identifier, administrative and decile columns (listed in `drop_redundant_features`). It writes `data/processed/fies_puf_2012_vol1.csv`.
2. **Upload to Supabase** (optional): copy `.env.example` to `.env`, set `SUPABASE_DB_URL`, then run `python src/db_upload.py`.
3. **Train and save the model**:
   - `python -m src.train_model` reads from Supabase (the first 20,000 rows, as the shipped model did).
   - `python -m src.train_model --source csv` reads the tracked CSV (all rows) and needs no database.

   Both overwrite `app/model.pkl`. The shipped model was trained with the Supabase option; the CSV option gives the "all rows" result in the table above.

---

## 🖥️ Dashboard Features

### 1. Single Household Form
- Inputs: per-capita income, family size, members, age and sex of the household head, non-food spending components, and optional region and urban/rural fields (explanatory text only).
- Outputs: the estimated annual food expenditure (PHP), a short plain-language comparison with the FIES sample average, and a bar chart.

### 2. Batch CSV Upload
- Upload a CSV containing the ten feature columns (names are normalized to lower case with underscores).
- The app adds a `t_food_pred` column and shows the first 20 rows.

## 🚀 Optional: Run with Docker

```bash
docker build -t fies-food-dashboard .
docker run -p 7860:7860 fies-food-dashboard
```

Then open http://localhost:7860. The dashboard only needs `app/model.pkl` (tracked); no database credentials are needed to run it.

## ✅ CI (GitHub Actions)

`.github/workflows/ci.yml` runs on every push and pull request: **flake8** on `src`, `app` and `tests`, then **pytest**. The tests cover the cleaning functions, check that the shipped model loads and beats the mean baseline on held-out data, run the evaluation script on a sample, and call the dashboard's single and batch prediction functions.

## 🔭 Next Steps

- Use a random sample or the full table, instead of the first 20,000 rows, when training from Supabase.
- Cross-validate and tune a gradient-boosting model, then compare it with the linear baseline using the same folds.
- Apply the survey weights (`rfact`) so results describe the national population.
- Model `log(t_food)` to handle the right-skewed target, and consider adding region and urban/rural as real features.
