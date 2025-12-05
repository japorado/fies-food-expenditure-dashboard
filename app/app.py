"""
app.py

FIES 2012 – Household Food Expenditure Dashboard

- Loads a trained regression model + feature list from model.pkl (created by src/train_model.py).
- Provides:
  1) A single-household form UI for prediction.
  2) A CSV upload tab for batch predictions (adds t_food_pred).
"""

import os
import traceback

import gradio as gr
import pandas as pd
import joblib
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------
# 1. MODEL LOADING
# ---------------------------------------------------------------------

MODEL_PATH = os.path.join(os.path.dirname(__file__), "model.pkl")


def load_model_payload(path: str = MODEL_PATH):
    """
    Load the trained model and feature list from model.pkl.

    Expected structure:
        {
            "model": <fitted sklearn model>,
            "features": [list of feature column names]
        }
    """
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Model file not found at {path}. "
            "Run `python src/train_model.py` first."
        )

    payload = joblib.load(path)
    if not isinstance(payload, dict) or "model" not in payload or "features" not in payload:
        raise ValueError(
            "Invalid model.pkl: expected a dict with 'model' and 'features' keys."
        )

    return payload["model"], payload["features"]


try:
    MODEL, FEATURE_COLS = load_model_payload()
    print("✅ Loaded model and feature columns:")
    print(FEATURE_COLS)
except Exception:
    traceback.print_exc()
    MODEL, FEATURE_COLS = None, []


# Official FIES 2012 Regions (for display only – not used by the model)
REGIONS = [
    "National Capital Region (NCR)", "Cordillera Administrative Region (CAR)",
    "Region I (Ilocos)", "Region II (Cagayan Valley)", "Region III (Central Luzon)",
    "Region IV-A (CALABARZON)", "Region IV-B (MIMAROPA)", "Region V (Bicol)",
    "Region VI (Western Visayas)", "Region VII (Central Visayas)", "Region VIII (Eastern Visayas)",
    "Region IX (Zamboanga Peninsula)", "Region X (Northern Mindanao)", "Region XI (Davao)",
    "Region XII (SOCCSKSARGEN)", "Region XIII (Caraga)", "BARMM"
]

# Approximate national average annual food expenditure (PHP, 2012 pesos)
NATIONAL_AVG_2012 = 138_000


# ---------------------------------------------------------------------
# 2. HELPERS
# ---------------------------------------------------------------------

def t_food_like_guard(pred):
    """
    Helper to construct a rough guard for comparing non-food to food.
    Very simple heuristic: treat 'typical' food as half of predicted if positive.
    Used only for determining a narrative 'key factor'.
    """
    if pred <= 0:
        return 1.0
    return pred * 0.5


# ---------------------------------------------------------------------
# 3. SINGLE-HOUSEHOLD PREDICTION FUNCTION
# ---------------------------------------------------------------------

def predict_food_expenditure(
    pcinc,
    fsize,
    members,
    age,
    sex,
    t_nfood,
    t_housing_water,
    t_transport,
    t_education,
    t_health,
    region,
    urban_rural
):
    """
    Predict annual household food expenditure using the trained regression model.

    Returns:
    - predicted_exp (float): predicted t_food
    - insight (str): simple textual interpretation
    - fig (matplotlib.figure.Figure): bar chart comparing predicted vs national average
    """

    # Safety: check model availability
    if MODEL is None or not FEATURE_COLS:
        return (
            "Model not loaded. Please ensure model.pkl is present.",
            "Unable to generate insights without a loaded model.",
            None,
        )

    try:
        # Build a single-row DataFrame for the model
        input_dict = {
            "pcinc": pcinc,
            "fsize": fsize,
            "members": members,
            "age": age,
            "sex": sex,
            "t_nfood": t_nfood,
            "t_housing_water": t_housing_water,
            "t_transport": t_transport,
            "t_education": t_education,
            "t_health": t_health,
        }

        # Ensure original feature order from training
        row = pd.DataFrame([[input_dict.get(col, 0) for col in FEATURE_COLS]], columns=FEATURE_COLS)

        # Predict using the trained model
        predicted_exp = float(MODEL.predict(row)[0])
        predicted_exp = max(0.0, predicted_exp)  # clamp negative predictions to 0

        # ---------------- Policy-style insight ----------------
        if predicted_exp > NATIONAL_AVG_2012 * 1.2:
            level = "**significantly above**"
        elif predicted_exp < NATIONAL_AVG_2012 * 0.8:
            level = "**significantly below**"
        else:
            level = "**close to**"

        # Determine a simple "key factor"
        if pcinc is not None and pcinc > 20_000:
            key_factor = "**Higher per-capita income**"
        elif t_nfood > t_food_like_guard(predicted_exp):
            key_factor = "**Large non-food expenditure relative to food**"
        elif fsize is not None and fsize >= 6:
            key_factor = "**Large household size**"
        else:
            key_factor = "**Combined effects of income, household size, and basic expenditures**"

        region_note = f"in **{region}**" if region else "in the selected region"
        urban_note = f" and **{urban_rural}** areas" if urban_rural else ""

        insight = (
            f"The predicted annual food expenditure of this household is {level} "
            f"the estimated 2012 national average of **₱{NATIONAL_AVG_2012:,.0f}**. "
            f"The main driver appears to be {key_factor}. "
            f"This reflects typical spending patterns for households {region_note}{urban_note}."
        )

        # ---------------- Bar chart comparison ----------------
        categories = ["Predicted Food Exp.", "National Avg. (2012)"]
        values = [predicted_exp, NATIONAL_AVG_2012]

        fig, ax = plt.subplots(figsize=(8, 4))
        bars = ax.bar(categories, values, color=["#2a9d8f", "#f4a261"])
        ax.set_title("Food Expenditure Comparison (Annual PHP)")
        ax.set_ylabel("Expenditure (PHP)")
        ax.set_ylim(0, max(values) * 1.5)

        # Format Y-axis into K (thousands)
        def format_thousands(value, _pos):
            return f"₱{int(value / 1000)}K"

        ax.yaxis.set_major_formatter(plt.FuncFormatter(format_thousands))


        # Add labels on top of bars
        for bar in bars:
            yval = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                yval + (0.02 * max(values)),
                f"₱{yval:,.0f}",
                ha="center",
                va="bottom",
            )

        plt.tight_layout()
        plt.close(fig)

        return predicted_exp, insight, fig

    except Exception as e:
        traceback.print_exc()
        return (
            "Error during prediction.",
            f"Details: {str(e)[:300]}",
            None,
        )


# ---------------------------------------------------------------------
# 4. BATCH CSV PREDICTION FUNCTION
# ---------------------------------------------------------------------

def batch_predict_from_csv(file_obj):
    """
    Accepts an uploaded CSV, predicts t_food for each row,
    and returns a summary + a preview DataFrame with a new 't_food_pred' column.

    Requirements:
    - CSV must contain all FEATURE_COLS (case-insensitive, spaces -> underscores allowed).
    """
    if MODEL is None or not FEATURE_COLS:
        return "Model not loaded. Please ensure model.pkl is present.", None

    if file_obj is None:
        return "Please upload a CSV file.", None

    try:
        # Gradio usually passes a tempfile-like object with a .name attribute
        if hasattr(file_obj, "name"):
            df = pd.read_csv(file_obj.name)
        else:
            df = pd.read_csv(file_obj)

        # Normalize column names to match training convention
        df.columns = (
            df.columns
            .str.strip()
            .str.lower()
            .str.replace(" ", "_")
        )

        missing = [c for c in FEATURE_COLS if c not in df.columns]
        if missing:
            msg = (
                "❌ The uploaded CSV is missing the following required columns "
                f"(after normalization): {', '.join(missing)}\n\n"
                f"Expected feature columns: {', '.join(FEATURE_COLS)}"
            )
            return msg, None

        X = df[FEATURE_COLS].copy()
        preds = MODEL.predict(X)

        df_out = df.copy()
        df_out["t_food_pred"] = preds

        summary = (
            f"✅ Successfully ran predictions on **{len(df_out)}** rows.\n\n"
            f"A new column **`t_food_pred`** was added to the data. "
            "Below is a preview of the first 20 rows."
        )

        # Show only first 20 rows in the UI
        preview = df_out.head(20)

        return summary, preview

    except Exception as e:
        traceback.print_exc()
        return f"Error processing CSV: {str(e)[:300]}", None


# ---------------------------------------------------------------------
# 5. GRADIO DASHBOARD
# ---------------------------------------------------------------------

with gr.Blocks(title="FIES Food Expenditure Dashboard") as demo:
    gr.Markdown(
        """
# 🍚 FIES 2012 Filipino Household Food Expenditure Predictor

This dashboard uses a **regression model trained on the 2012 Family Income and
Expenditure Survey (FIES)** to estimate a household's **annual food expenditure
(`t_food`)** based on income, household characteristics, and key non-food
expenditures.
        """
    )

    if MODEL is None or not FEATURE_COLS:
        gr.Markdown(
            "⚠️ **Model not loaded.** Please ensure `model.pkl` is present in the `app/` folder "
            "and was generated by `python src/train_model.py`."
        )
    else:
        with gr.Tab("Single Household Form"):
            with gr.Row():
                # --- LEFT COLUMN: INPUTS ---
                with gr.Column(scale=1):
                    gr.Markdown("### ➡️ 1. Household Inputs (Predictors)")

                    gr.Markdown("#### 💰 Economic & Expenditure Factors")

                    pcinc_input = gr.Slider(
                        minimum=0,
                        maximum=50_000,
                        step=500,
                        value=15_000,
                        label="Per Capita Income (PHP)",
                        info="Annual per-person income in PHP (pcinc).",
                    )

                    t_nfood_input = gr.Slider(
                        minimum=0,
                        maximum=500_000,
                        step=1_000,
                        value=120_000,
                        label="Total Non-Food Expenditure (PHP)",
                        info="Annual household non-food expenditure (t_nfood).",
                    )

                    t_housing_input = gr.Slider(
                        minimum=0,
                        maximum=300_000,
                        step=1_000,
                        value=60_000,
                        label="Housing, Water, Electricity, Fuels (PHP)",
                        info="Annual housing & utilities expenditure (t_housing_water).",
                    )

                    t_transport_input = gr.Slider(
                        minimum=0,
                        maximum=200_000,
                        step=1_000,
                        value=30_000,
                        label="Transport Expenditure (PHP)",
                        info="Annual transport expenditure (t_transport).",
                    )

                    t_education_input = gr.Slider(
                        minimum=0,
                        maximum=200_000,
                        step=1_000,
                        value=20_000,
                        label="Education Expenditure (PHP)",
                        info="Annual education expenditure (t_education).",
                    )

                    t_health_input = gr.Slider(
                        minimum=0,
                        maximum=200_000,
                        step=1_000,
                        value=10_000,
                        label="Health Expenditure (PHP)",
                        info="Annual health expenditure (t_health).",
                    )

                    gr.Markdown("---")

                    gr.Markdown("#### 👪 Demographic Factors")

                    fsize_input = gr.Slider(
                        minimum=1,
                        maximum=20,
                        step=1,
                        value=5,
                        label="Family Size (fsize)",
                        info="Number of people in the family.",
                    )

                    members_input = gr.Slider(
                        minimum=1,
                        maximum=20,
                        step=1,
                        value=5,
                        label="Number of Household Members (members)",
                        info="Total household members recorded in FIES.",
                    )

                    age_input = gr.Slider(
                        minimum=18,
                        maximum=90,
                        step=1,
                        value=40,
                        label="Age of Household Head (years)",
                        info="Age in completed years.",
                    )

                    sex_input = gr.Radio(
                        choices=[1, 2],
                        value=1,
                        label="Sex of Household Head",
                        info="1 = Male, 2 = Female (FIES coding).",
                    )

                    gr.Markdown("---")

                    gr.Markdown("#### 🌍 Geographic Context (Narrative Only)")

                    region_input = gr.Dropdown(
                        REGIONS,
                        value="Region IV-A (CALABARZON)",
                        label="Region of Residence",
                    )

                    urban_rural_input = gr.Radio(
                        ["Urban", "Rural"],
                        value="Urban",
                        label="Urban/Rural Status",
                    )

                    predict_button = gr.Button(
                        "PREDICT FOOD EXPENDITURE",
                        variant="primary",
                    )

                # --- RIGHT COLUMN: OUTPUTS & INSIGHTS ---
                with gr.Column(scale=2):
                    gr.Markdown("### 📊 2. Prediction Output & Policy Insights")

                    predicted_exp_output = gr.Number(
                        label="Predicted Annual Food Expenditure (t_food, PHP)",
                        precision=0,
                        value=0,
                        info="Model-predicted annual food expenditure in Philippine Pesos.",
                    )

                    gr.Markdown("---")

                    insight_output = gr.Markdown(
                        "Prediction result and key factors will appear here.",
                        label="Key Policy Insight",
                    )

                    plot_output = gr.Plot(
                        label="Predicted vs National Average (2012)"
                    )

            # Wiring button → single-prediction function
            predict_button.click(
                fn=predict_food_expenditure,
                inputs=[
                    pcinc_input,
                    fsize_input,
                    members_input,
                    age_input,
                    sex_input,
                    t_nfood_input,
                    t_housing_input,
                    t_transport_input,
                    t_education_input,
                    t_health_input,
                    region_input,
                    urban_rural_input,
                ],
                outputs=[
                    predicted_exp_output,
                    insight_output,
                    plot_output,
                ],
            )

        # --------- TAB 2: CSV UPLOAD FOR BATCH PREDICTIONS ---------
        with gr.Tab("Batch CSV Upload"):
            gr.Markdown(
                """
### 📂 Batch Prediction via CSV Upload

Upload a CSV file that contains the same feature columns used during training.

Required columns (case-insensitive, spaces allowed; they will be normalized):
- `pcinc`, `fsize`, `members`, `age`, `sex`,
- `t_nfood`, `t_housing_water`, `t_transport`, `t_education`, `t_health`.

The app will add a new column **`t_food_pred`** with the model's predictions.
                """
            )

            csv_input = gr.File(
                label="Upload CSV file",
                file_types=[".csv"],
            )

            batch_summary = gr.Markdown()
            batch_table = gr.Dataframe(
                label="Preview of Predictions (first 20 rows)",
                interactive=False,
            )

            run_batch_btn = gr.Button("Run Batch Prediction")

            run_batch_btn.click(
                fn=batch_predict_from_csv,
                inputs=[csv_input],
                outputs=[batch_summary, batch_table],
            )


if __name__ == "__main__":
    demo.launch(share=True)


