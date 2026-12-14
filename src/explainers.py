"""
Explainability (XAI) Module:
- SHAP:
  - TreeExplainer for Random Forest, XGBoost, and LightGBM (exact Shapley values)
  - LinearExplainer for Logistic Regression (exact in scaled pipeline space)
  - KernelExplainer for Naive Bayes (explicitly labeled approximate)
- LIME:
  - LimeTabularExplainer for engineered + TF-IDF feature attributions (bug-free index mapping via local_exp)
  - LimeTextExplainer for token-level highlights directly on raw email text
- Grouped-Feature Attribution:
  - Aggregates attributions across correlated feature groups (readability, stylometry, POS, sentiment, word/char TF-IDF)
"""

import numpy as np
import shap
from lime.lime_text import LimeTextExplainer
from lime.lime_tabular import LimeTabularExplainer


FEATURE_GROUPS = {
    "readability_and_length": [
        "char_count", "word_count", "sentence_count",
        "avg_word_length", "avg_sentence_length",
        "flesch_kincaid_grade", "gunning_fog", "coleman_liau_index"
    ],
    "surface_stylometry": [
        "uppercase_ratio", "digit_ratio", "punct_ratio",
        "exclamation_ratio", "question_ratio"
    ],
    "pos_and_syntax": [
        "modal_verb_ratio", "passive_construction_count",
        "imperative_sentence_ratio", "noun_ratio", "verb_ratio",
        "adj_ratio", "adv_ratio"
    ],
    "sentiment_and_urgency": [
        "vader_pos", "vader_neg", "vader_neu", "vader_compound", "urgency_score"
    ],
    "word_ngrams_tfidf": ["word_tfidf_"],
    "char_ngrams_tfidf": ["char_tfidf_"]
}


def unwrap_pipeline_and_data(model, X_background):
    """If model is an sklearn Pipeline with scaler + clf, return transformed data and final estimator."""
    if hasattr(model, "named_steps"):
        steps = list(model.named_steps.items())
        est = steps[-1][1]
        X_trans = X_background
        for _, step in steps[:-1]:
            X_trans = step.transform(X_trans)
        return est, X_trans, steps[:-1]
    return model, X_background, []


class XAIFramework:
    """Unified explainer interface managing SHAP, LIME Tabular/Text, and grouped attributions."""

    def __init__(self, model, model_name: str, feature_names: list, X_background: np.ndarray = None, random_state: int = 42):
        self.full_model = model
        self.model_name = model_name.lower()
        self.feature_names = list(feature_names)
        self.X_background = X_background
        self.random_state = random_state

        est, X_bg_trans, pre_steps = unwrap_pipeline_and_data(model, X_background)
        self.est = est
        self.pre_steps = pre_steps
        self.X_bg_trans = X_bg_trans

        if any(k in self.model_name for k in ["rf", "random_forest", "xgb", "xgboost", "lgb", "lightgbm"]):
            try:
                self.shap_explainer = shap.TreeExplainer(self.est)
                self.shap_type = "tree"
            except Exception:
                # Fallback for XGBoost 3.x bracketed base_score incompatibility with TreeExplainer
                bg = X_bg_trans if X_bg_trans is not None else np.zeros((10, len(self.feature_names)))
                masker = shap.maskers.Independent(bg, max_samples=min(20, len(bg)))
                self.shap_explainer = shap.PermutationExplainer(self.est.predict_proba, masker, seed=self.random_state)
                self.shap_type = "permutation"
        elif any(k in self.model_name for k in ["lr", "logistic_regression"]):
            bg = X_bg_trans if X_bg_trans is not None else np.zeros((1, len(self.feature_names)))
            self.shap_explainer = shap.LinearExplainer(self.est, bg)
            self.shap_type = "linear"
        else:
            # Approximate model-agnostic KernelExplainer for Naive Bayes (with summarized median background)
            bg = X_background if X_background is not None else np.zeros((10, len(self.feature_names)))
            bg_summary = shap.kmeans(bg, min(15, len(bg)))
            self.shap_explainer = shap.KernelExplainer(self.full_model.predict_proba, bg_summary)
            self.shap_type = "kernel_approx"

        if self.X_background is not None:
            self.lime_tabular = LimeTabularExplainer(
                training_data=self.X_background,
                feature_names=self.feature_names,
                class_names=["Human", "LLM"],
                mode="classification",
                random_state=self.random_state
            )
        else:
            self.lime_tabular = None

        self.lime_text = LimeTextExplainer(class_names=["Human", "LLM"], random_state=self.random_state)

    def _transform_instance(self, x_instance: np.ndarray) -> np.ndarray:
        arr = x_instance.reshape(1, -1) if x_instance.ndim == 1 else x_instance
        for _, step in self.pre_steps:
            arr = step.transform(arr)
        return arr

    def explain_instance_shap(self, x_instance: np.ndarray, nsamples_kernel: int = 120) -> np.ndarray:
        """Compute SHAP attribution vector of length len(feature_names) for positive class (class 1)."""
        x_in = x_instance.reshape(1, -1) if x_instance.ndim == 1 else x_instance

        if self.shap_type in ["tree", "linear"]:
            x_trans = self._transform_instance(x_in)
            shap_values = self.shap_explainer.shap_values(x_trans)
            if isinstance(shap_values, list):
                return np.array(shap_values[1][0], dtype=float)
            elif shap_values.ndim == 3:
                return np.array(shap_values[0, :, 1], dtype=float)
            elif shap_values.ndim == 2:
                return np.array(shap_values[0], dtype=float)
            return np.array(shap_values, dtype=float)
        elif self.shap_type == "permutation":
            x_trans = self._transform_instance(x_in)
            max_evals = max(2 * len(self.feature_names) + 1, 1200)
            exp = self.shap_explainer(x_trans, max_evals=max_evals, silent=True)
            vals = exp.values
            if vals.ndim == 3:
                return np.array(vals[0, :, 1], dtype=float)
            return np.array(vals[0], dtype=float)
        else:
            vals = self.shap_explainer.shap_values(x_in, nsamples=nsamples_kernel, silent=True)
            if isinstance(vals, list):
                return np.array(vals[1][0], dtype=float)
            elif vals.ndim == 3:
                return np.array(vals[0, :, 1], dtype=float)
            return np.array(vals[0], dtype=float)

    def explain_instance_lime_vector(
        self, x_instance: np.ndarray, num_features: int = 15, num_samples: int = 1000, seed: int = None
    ) -> tuple:
        """
        Compute LIME tabular explanation returning BOTH:
        - signed dense numpy attribution vector across all features (enabling exact faithfulness tests!)
        - ordered list of top feature names ranked by absolute LIME weight (bug-free index lookup via local_exp!)
        """
        if self.lime_tabular is None:
            raise ValueError("LIME Tabular Explainer requires background training data.")
        if x_instance.ndim > 1:
            x_instance = x_instance.flatten()

        if seed is not None and seed != self.lime_tabular.random_state:
            explainer = LimeTabularExplainer(
                training_data=self.X_background,
                feature_names=self.feature_names,
                class_names=["Human", "LLM"],
                mode="classification",
                random_state=seed
            )
        else:
            explainer = self.lime_tabular

        exp = explainer.explain_instance(
            x_instance,
            self.full_model.predict_proba,
            num_features=num_features,
            num_samples=num_samples
        )

        dense_vec = np.zeros(len(self.feature_names), dtype=float)
        ranked_pairs = []
        label_key = 1 if 1 in exp.local_exp else list(exp.local_exp.keys())[0]
        for feat_idx, weight in exp.local_exp[label_key]:
            dense_vec[feat_idx] = float(weight)
            ranked_pairs.append((self.feature_names[feat_idx], float(weight)))

        ranked_pairs.sort(key=lambda pair: abs(pair[1]), reverse=True)
        top_feature_names = [name for name, _ in ranked_pairs]
        return dense_vec, top_feature_names

    def explain_text_lime_tokens(
        self, raw_text: str, predict_fn, num_features: int = 10, num_samples: int = 500, seed: int = 42
    ) -> list:
        """Compute LIME token-level highlights directly on raw email text; returns ranked list of tokens."""
        explainer = LimeTextExplainer(class_names=["Human", "LLM"], random_state=seed)
        exp = explainer.explain_instance(
            raw_text,
            predict_fn,
            num_features=num_features,
            num_samples=num_samples
        )
        pairs = sorted(exp.as_list(label=1), key=lambda x: abs(x[1]), reverse=True)
        return [tok for tok, _ in pairs]

    def group_attributions(self, single_attributions: dict) -> dict:
        """Aggregate mean absolute attributions across functional linguistic groups."""
        grouped = {group_name: 0.0 for group_name in FEATURE_GROUPS}
        grouped["other"] = 0.0

        for feat_name, score in single_attributions.items():
            assigned = False
            for group_name, members in FEATURE_GROUPS.items():
                if any(feat_name == m or feat_name.startswith(m) for m in members):
                    grouped[group_name] += abs(float(score))
                    assigned = True
                    break
            if not assigned:
                grouped["other"] += abs(float(score))

        return grouped
