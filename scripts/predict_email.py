"""
Standalone Inference Utility Using Saved Checkpoints in `models/checkpoints/`.

Loads any saved task/model bundle (`.joblib`), cleans incoming raw email text,
extracts the 525 features (25 stylometric + 500 TF-IDF), predicts class probabilities,
and reports top SHAP feature attributions (for tree/linear models).
"""

import sys
import argparse
from pathlib import Path
import joblib
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import src.config as config
from src.cleaning import clean_email_body
from src.features import StylometricExtractor
from src.explainers import XAIFramework


def predict_single_email(text: str, task: str = "task_a_phishing_authorship", model_name: str = "lightgbm", top_k: int = 8) -> dict:
    ckpt_dir = config.CHECKPOINTS_DIR / task
    vec_bundle = joblib.load(ckpt_dir / "tfidf_and_features.joblib")
    clf = joblib.load(ckpt_dir / f"{model_name}.joblib")

    cleaned = clean_email_body(text)
    stylo_ext = StylometricExtractor()
    X_s = np.nan_to_num(stylo_ext.transform([cleaned]), nan=0.0, posinf=0.0, neginf=0.0)
    X_w = vec_bundle["vec_word"].transform([cleaned]).toarray()
    X_c = vec_bundle["vec_char"].transform([cleaned]).toarray()
    X_vec = np.nan_to_num(np.hstack([X_s, X_w, X_c]), nan=0.0, posinf=0.0, neginf=0.0)

    pred_idx = int(clf.predict(X_vec)[0])
    probs = clf.predict_proba(X_vec)[0]
    label_map = vec_bundle["label_mapping"]
    pred_label = label_map.get(pred_idx, str(pred_idx))

    prob_dict = {label_map.get(i, str(i)): round(float(p), 4) for i, p in enumerate(probs)}

    # Local SHAP explanation for tree and linear models
    top_reasons = []
    if any(k in model_name for k in ["random_forest", "lightgbm", "logistic_regression"]):
        xai = XAIFramework(clf, model_name, vec_bundle["feature_names"], X_background=vec_bundle.get("bg_mean"))
        if xai.shap_type in ("tree", "linear"):
            x_trans = xai._transform_instance(X_vec)
            raw_sv = xai.shap_explainer.shap_values(x_trans)
            if isinstance(raw_sv, list):
                sv = np.array(raw_sv[pred_idx][0], dtype=float)
            elif raw_sv.ndim == 3:
                sv = np.array(raw_sv[0, :, pred_idx], dtype=float)
            elif raw_sv.ndim == 2:
                sv = np.array(raw_sv[0], dtype=float)
            else:
                sv = np.array(raw_sv, dtype=float)
            idxs = np.argsort(np.abs(sv))[-top_k:][::-1]
            top_reasons = [
                {"feature": vec_bundle["feature_names"][i], "shap_value": round(float(sv[i]), 5)}
                for i in idxs
            ]

    return {
        "task": task,
        "model": model_name,
        "predicted_class": pred_label,
        "probabilities": prob_dict,
        "top_shap_drivers": top_reasons,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Classify an email using saved model checkpoints.")
    parser.add_argument("--task", default="task_a_phishing_authorship", help="Checkpoint task directory")
    parser.add_argument("--model", default="lightgbm", help="Model filename stem (e.g. lightgbm, random_forest, logistic_regression, xgboost, naive_bayes)")
    parser.add_argument(
        "--text",
        default=(
            "Dear User, We detected an unauthorized sign-in attempt on your corporate account. "
            "To avoid immediate suspension within 24 hours, please verify your credentials "
            "promptly at https://company-verify.internal/login. Sincerely, Security Team."
        ),
        help="Raw email body text to inspect",
    )
    args = parser.parse_args()
    out = predict_single_email(args.text, task=args.task, model_name=args.model)
    import json
    print(json.dumps(out, indent=2))
