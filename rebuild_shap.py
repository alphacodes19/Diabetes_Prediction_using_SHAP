"""
Run this ONCE to rebuild shap_explainer.pkl using your current SHAP version.
Place in E:\College_Project\ and run: python rebuild_shap.py
"""
import joblib, shap, numpy as np
print(f"SHAP version: {shap.__version__}")

model  = joblib.load("diabetes_model.pkl")
scaler = joblib.load("scaler.pkl")

# Build a fresh explainer from the loaded model
explainer = shap.TreeExplainer(model)

# Quick smoke-test with a dummy row to confirm it works
dummy = np.zeros((1, 7))
sv = explainer.shap_values(dummy)
print(f"Smoke-test shap_values type: {type(sv)}, "
      f"len: {len(sv) if isinstance(sv, list) else 'N/A'}")
if isinstance(sv, list):
    print(f"  class-1 shape: {np.array(sv[1]).shape}")
else:
    print(f"  shape: {np.array(sv).shape}")

joblib.dump(explainer, "shap_explainer.pkl")
print("Done — shap_explainer.pkl rebuilt successfully.")