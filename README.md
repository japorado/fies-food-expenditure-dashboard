# 🇵🇭 FIES 2012 — Household Food Expenditure Dashboard

An end-to-end machine learning project using the **2012 Family Income and Expenditure Survey (FIES), Vol. 1** to:

- Clean and preprocess the PSA microdata.
- Upload a processed subset to a **Supabase (PostgreSQL)** database.
- Train a **regression model** to predict **annual household food expenditure (`t_food`)**.
- Serve an interactive **Gradio dashboard** for:
  - Single-household “what-if” predictions, and  
  - Batch predictions via CSV upload.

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

> Hosted on **Hugging Face Spaces** using the Gradio app in `app/app.py`.

👉 **Live demo:** *[[https://huggingface.co/spaces/your-org-or-username/fies-2012-food-dashboard](https://huggingface.co/spaces/jonalaineaporado/dat204m-fies-food-dashboard](https://huggingface.co/spaces/jonalaineaporado/dat204m-fies-food-dashboard)](https://jonalaineaporado-dat204m-fies-food-dashboard.hf.space)*

---

## 📁 Repository Structure

```text
dat204m-grp2-finalproject/
├── app/
│   ├── app.py                 # Gradio dashboard (single HH + batch CSV prediction)
│   └── model.pkl              # Trained regression model + feature list (created by train_model.py)
├── data/
│   ├── raw/
│   │   └── FIES_PUF_2012_Vol.1.csv   # Original PSA microdata (not tracked in git)
│   └── processed/
│       └── fies_puf_2012_vol1.csv    # Cleaned dataset from cleaning.py
├── notebook/
│   └── analysis.ipynb         # EDA, sanity checks, and model exploration
├── outputs/
│   └── ...                    # Plots, logs, and exported artifacts
├── src/
│   ├── __init__.py
│   ├── cleaning.py            # Data cleaning pipeline
│   ├── train_model.py         # Supabase query + train regression + save app/model.pkl
│   └── utils/                 # Helper functions (if any)
├── tests/
│   └── test_basic.py          # Smoke tests for data & model (used in CI)
├── .github/
│   └── workflows/
│       └── ci.yml             # GitHub Actions: lint + tests on every push/PR
├── .gradio/                   # Local Gradio / Spaces metadata (auto-generated)
├── .dockerignore
├── .gitignore
├── .env                       # Local environment variables (ignored by git)
├── .env.example               # Template for Supabase & config variables
├── Dockerfile                 # Container image for running the dashboard
├── docker-compose.yml         # (Optional) Local container orchestration
├── requirements.txt           # Runtime dependencies
├── requirements-dev.txt       # Dev/CI dependencies (ruff, pytest, etc.)
└── README.md                  # This file
```

## 🧩 Model Overview & Key Findings
### - Target variable:
  - `t_food` – total annual household food expenditure (PHP, 2012 pesos).
### - Main predictors used in the final regression model:
  - `pcinc` – per-capita income
  - `fsize` – family size
  - `members` – number of household members
  - `age`, `sex` – characteristics of the household head
  - `t_nfood` – total non-food expenditure
  - `t_housing_water`, `t_transport`, `t_education`, `t_health` – major non-food components
### - Training data:
  - Subsampled from Supabase table fies_puf_2012_vol1, using around 20,000 households (to respect Supabase query limits / timeouts).
### - High-level findings (from our analysis notebook):
  - Income and total non-food expenditure are the strongest predictors of t_food.
  - Consistent with Engel’s law, the share of food in total expenditure tends to decrease as income rises, even though absolute spending on food still increases.
  - Larger households (higher fsize / members) spend more on food in total, but per-capita food spending grows more slowly.
  - After VIF-based feature selection, we removed highly collinear variables to keep the linear model interpretable and reduce multicollinearity issues.
  - On the held-out test set, the linear regression model achieves a reasonable RMSE (in the tens of thousands of pesos) for annual food expenditure, suitable as a baseline policy tool rather than an exact budgeting calculator.

> For exact metrics (RMSE, R², etc.), see the printed summary from `src/train_model.py` and the plots in `notebook/analysis.ipynb`.

## Data Availability

Due to GitHub file size limits, the **raw FIES 2012 dataset** is not stored directly in this repository.

### Raw Data (Google Drive)

- **Dataset:** Family Income and Expenditure Survey (FIES) 2012 – Public Use File (Volume 1)
- **Source:** Philippine Statistics Authority (PSA)
- **Format:** CSV

📥 **Download link:**  
👉 https://drive.google.com/drive/folders/1V_rgGCf_wRw6_rFGMZgJSr_Ii6VBhQIw?usp=drive_link

> Note: The dataset is publicly released by the PSA for academic and research use.  
> Users are responsible for complying with PSA data use policies.

### How the Data Is Used

- The raw CSV is **cleaned and preprocessed** using `src/cleaning.py`
- Cleaned output is saved to:

## ⚙️ Local Setup & Usage
### 1. Prerequisites
- Python 3.9+
- Git (recommended)
- Docker (optional, for containerized run)

### 2. Clone the Repository
```bash
git clone https://github.com/your-org-or-username/dat204m-fies-2012-food.git
cd dat204m-fies-2012-food
```
### 3. Create and Activate a Virtual Environment
```bash
# Create venv
python -m venv venv

# Activate (Windows)
venv\Scripts\activate

# Activate (macOS / Linux)
source venv/bin/activate
```
### 4. Install Dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt

# Optional (for linting, tests, and pre-commit hooks)
pip install -r requirements-dev.txt
```
### 5. Configure Environment Variables
1. Copy the template:
   ```bash
   cp .env.example .env
2. Open .env and fill in the required values, especially:
- Supabase / PostgreSQL connection (host, database, user, password, port)
- SQLAlchemy database URL, if used (matches your Supabase project)
- Supabase table name: fies_puf_2012_vol1

> .env.example documents all required keys.
> The raw FIES CSV is not stored in the repo and must be placed in `data/raw/`.

6. Place the Raw FIES Data
Download FIES_PUF_2012_Vol.1.csv from the PSA microdata portal and save it as:
```text
data/raw/FIES_PUF_2012_Vol.1.csv
```
_(The filename and path are what `src/cleaning.py` expects.)_

7. Run the Cleaning Pipeline
```bash
python src/cleaning.py
```

This will:
- Normalize column names.
- Convert numeric strings to numbers.
- Handle missing values and duplicates.
- Drop leakage-prone and redundant columns.
- Run a VIF check and remove variables with VIF > 10 to reduce multicollinearity.
- Save the cleaned dataset to:

```text
data/processed/fies_puf_2012_vol1.csv
```
8. Upload Cleaned Data to Supabase
If you have a helper script (e.g., `src/upload_supabase.py`), run:
```bash
python src/upload_supabase.py
```
This script reads `data/processed/fies_puf_2012_vol1.csv` and upserts it into the Supabase table `fies_puf_2012_vol1` using your `.env` credentials.
_(If you uploaded via the Supabase web UI, you can skip this step.)_

9. Train the Model and Export `model.pkl`
```bash
python src/train_model.py
```

This will:
- Query a subset of rows from Supabase (to avoid query timeouts).
- Select the modeling features listed above.
- Train a linear regression model (train/test split).
- Print evaluation metrics to the console.
- Save a payload containing the model and feature list to:
```text
app/model.pkl
```

You should see a message similar to:
```text
✅ Model saved to app\model.pkl
```

10. Run the Gradio Dashboard Locally
```bash
python app/app.py
```

Gradio will print a local URL like:
```text
Running on local URL:  http://127.0.0.1:7860
```
Open this link in your browser to access the dashboard.


## 🖥️ Dashboard Features
### 1. Single Household Form
- Inputs:
  - Per-capita income (pcinc)
  - Family size (fsize) and number of members (members)
  - Age and sex of household head
  - Major non-food components (t_nfood, t_housing_water, t_transport, t_education, t_health)
  - Optional narrative fields: region and urban/rural status
- Outputs:
  - Predicted annual food expenditure (t_food, PHP)
  - A short policy-style explanation (e.g., whether the prediction is above/below national average and what drives it)
  - A bar chart comparing predicted vs. 2012 national average food spending

### 2. Batch CSV Upload
- Upload a CSV with at least the feature columns used for training.
- The app:
   - Normalizes column names,
  - Computes t_food_pred for each row,
  - Displays a preview of the first 20 predictions.

## 🚀 Optional: Run with Docker
If you want to containerize the dashboard:
1. Build the image:
```bash
docker build -t fies-food-dashboard .
```
2. Run the container:
```bash
docker run -p 7860:7860 --env-file .env fies-food-dashboard
```
3. Open `http://localhost:7860` in your browser.
_(Make sure app/model.pkl already exists before building the image.)_

## ✅ CI/CD (GitHub Actions)
The repo includes a simple GitHub Actions workflow (`.github/workflows/ci.yml`) that runs on every push and pull request:
- Linting (ruff/flake-like checks, if configured)
- Unit tests in `tests/` (e.g., basic checks that cleaning/model code runs)
This helps ensure that the notebook logic, cleaning script, and training pipeline remain reproducible and do not silently break as you modify the project.
