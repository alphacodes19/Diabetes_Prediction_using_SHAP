"""
Diabetes Risk Predictor - Flask Backend
Loads pre-trained model, scaler, and SHAP explainer from .pkl files.
Serves simple.html and exposes /predict and /model_info endpoints.
"""

import os
import json
import numpy as np
import joblib
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS

app = Flask(__name__, static_folder=".")
CORS(app)

# ── Feature order expected by the model (from Train_model.ipynb) ──────────────
FEATURE_NAMES = [
    "RIDAGEYR",   # Age
    "RIAGENDR",   # Gender (1=Male, 2=Female)
    "BMXBMI",     # BMI
    "DBP_mean",   # Diastolic BP
    "SBP_mean",   # Systolic BP
    "LBXGLU",     # Glucose
    "LBXGH",      # HbA1c
]

# HTML form field → model feature mapping
FIELD_TO_FEATURE = {
    "Age":                "RIDAGEYR",
    "Gender":             "RIAGENDR",
    "BMI":                "BMXBMI",
    "Waist_Circumference": None,       # not used by model, kept for UI
    "Systolic_BP":        "SBP_mean",
    "Diastolic_BP":       "DBP_mean",
    "Glucose":            "LBXGLU",
    "HbA1c":              "LBXGH",
}

# ── Load artifacts ─────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def load_artifacts():
    global model, scaler, shap_explainer
    model           = joblib.load(os.path.join(BASE_DIR, "diabetes_model.pkl"))
    scaler          = joblib.load(os.path.join(BASE_DIR, "scaler.pkl"))
    try:
        shap_explainer = joblib.load(os.path.join(BASE_DIR, "shap_explainer.pkl"))
    except Exception as e:
        print(f"[WARN] Could not load SHAP explainer: {e}")
        shap_explainer = None
    print("[OK] Model, scaler, and SHAP explainer loaded.")

# ── Helper: build ordered feature vector from POST body ───────────────────────
def build_feature_vector(body: dict) -> list:
    """
    Maps the 8 HTML form fields to the 7 model features (Waist_Circumference is dropped).
    Returns a list in FEATURE_NAMES order.
    """
    lookup = {}
    for field, feat in FIELD_TO_FEATURE.items():
        if feat is not None:
            lookup[feat] = float(body.get(field, 0) or 0)

    return [lookup.get(f, 0.0) for f in FEATURE_NAMES]


# ── Prediction logic ───────────────────────────────────────────────────────────
def predict_diabetes(features: list) -> dict | None:
    try:
        features_array  = np.array(features).reshape(1, -1)
        features_scaled = scaler.transform(features_array)

        prediction  = int(model.predict(features_scaled)[0])
        proba       = model.predict_proba(features_scaled)[0]
        probability = float(proba[1])
        confidence  = float(max(proba))

        # Risk level
        risk_percent = round(probability * 100, 1)
        health_score = round(100 - risk_percent, 1)

        if risk_percent < 30:
            risk_level, risk_color = "Low",       "green"
        elif risk_percent < 50:
            risk_level, risk_color = "Moderate",  "yellow"
        elif risk_percent < 70:
            risk_level, risk_color = "High",      "orange"
        else:
            risk_level, risk_color = "Very High", "red"

        # BMI  → index 2 in FEATURE_NAMES = BMXBMI
        # SBP  → index 4 in FEATURE_NAMES = SBP_mean
        bmi      = features[2]
        systolic = features[4]

        if bmi < 25:
            obesity_risk, obesity_color = "Normal",     "green"
        elif bmi < 30:
            obesity_risk, obesity_color = "Overweight", "yellow"
        else:
            obesity_risk, obesity_color = "Obese",      "red"

        if systolic < 120:
            hypertension_risk, hypertension_color = "Normal",   "green"
        elif systolic < 140:
            hypertension_risk, hypertension_color = "Elevated", "yellow"
        else:
            hypertension_risk, hypertension_color = "High",     "red"

        result = {
            "prediction":         prediction,
            "probability":        probability,
            "confidence":         confidence,
            "risk_percent":       risk_percent,
            "health_score":       health_score,
            "risk_level":         risk_level,
            "risk_color":         risk_color,
            "obesity_risk":       obesity_risk,
            "obesity_color":      obesity_color,
            "hypertension_risk":  hypertension_risk,
            "hypertension_color": hypertension_color,
        }

        # SHAP explanation (optional)
        if shap_explainer is not None:
            try:
                import shap as _shap
                sv = shap_explainer(features_scaled)
                # Handle both old-style (array) and new-style (Explanation) objects
                if hasattr(sv, "values"):
                    vals = sv.values[0]
                    # For multi-output take class-1 column if 2-D
                    if vals.ndim == 2:
                        vals = vals[:, 1]
                else:
                    vals = np.array(sv)[0]
                    if vals.ndim == 2:
                        vals = vals[:, 1]

                result["explanation"] = {
                    "feature_names":   FEATURE_NAMES,
                    "shap_values":     [round(float(v), 5) for v in vals],
                    "feature_values":  [round(float(v), 4) for v in features],
                }
            except Exception as e:
                print(f"[WARN] SHAP computation failed: {e}")

        return result

    except Exception as e:
        print(f"[ERROR] Prediction error: {e}")
        return None


# ── Routes ─────────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return send_from_directory(BASE_DIR, "simple.html")


@app.route("/predict", methods=["POST"])
def predict():
    body = request.get_json(force=True, silent=True)
    if not body:
        return jsonify({"error": "No JSON body received"}), 400

    features = build_feature_vector(body)
    result   = predict_diabetes(features)

    if result is None:
        return jsonify({"error": "Prediction failed. Check server logs."}), 500

    return jsonify(result)


@app.route("/model_info", methods=["GET"])
def model_info():
    try:
        importances = model.feature_importances_
        fi = {name: round(float(imp), 5)
              for name, imp in zip(FEATURE_NAMES, importances)}
        fi_sorted = dict(sorted(fi.items(), key=lambda x: x[1], reverse=True))

        return jsonify({
            "model_type":        type(model).__name__,
            "n_features":        len(FEATURE_NAMES),
            "feature_names":     FEATURE_NAMES,
            "feature_importance": fi_sorted,
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


# ── Entry point ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    load_artifacts()
    print("Starting Flask app on http://localhost:5000 ...")
    app.run(debug=True, host="0.0.0.0", port=5000)