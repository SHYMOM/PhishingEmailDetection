"""
Classifier Model Families, Nested Hyperparameter Tuning, and Statistical Testing:
1. Naive Bayes (MinMaxScaler + MultinomialNB)
2. Logistic Regression (StandardScaler + LogisticRegression)
3. Random Forest
4. Gradient-Boosted Trees (XGBoost & LightGBM)

Implements:
- Fold-safe multimodal feature construction (Stylometry + Word/Char TF-IDF fitted strictly inside training fold)
- Inner-fold hyperparameter selection (nested CV)
- Binary & Multi-class metric evaluation (Accuracy, Precision, Recall, F1, MCC, ROC-AUC, Confusion Matrix)
- Nadeau & Bengio (2003) Corrected Resampled t-test
"""

import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, matthews_corrcoef, confusion_matrix
)
from scipy import stats
import src.config as config


PARAM_GRIDS = {
    "naive_bayes": {"clf__alpha": [0.1, 0.5, 1.0]},
    "logistic_regression": {"clf__C": [0.1, 1.0, 5.0]},
    "random_forest": {"clf__max_depth": [10, 16, None], "clf__n_estimators": [150]},
    "xgboost": {"clf__max_depth": [4, 6], "clf__learning_rate": [0.05, 0.1]},
    "lightgbm": {"clf__max_depth": [4, 6], "clf__learning_rate": [0.05, 0.1]},
}


def get_classifier(model_name: str, random_state: int = config.RANDOM_SEED, scaled_pipeline: bool = False):
    """Instantiate classifier by name with fixed random seed."""
    name = model_name.lower()
    if name in ["nb", "naive_bayes"]:
        clf = MultinomialNB(alpha=1.0)
        return Pipeline([("scaler", MinMaxScaler()), ("clf", clf)])
    elif name in ["lr", "logistic_regression"]:
        clf = LogisticRegression(C=1.0, max_iter=1500, random_state=random_state, solver="lbfgs")
        return Pipeline([("scaler", StandardScaler()), ("clf", clf)]) if scaled_pipeline else clf
    elif name in ["rf", "random_forest"]:
        clf = RandomForestClassifier(n_estimators=150, max_depth=16, random_state=random_state, n_jobs=-1)
        return Pipeline([("clf", clf)]) if scaled_pipeline else clf
    elif name in ["xgb", "xgboost"]:
        clf = XGBClassifier(
            n_estimators=150, max_depth=6, learning_rate=0.1,
            random_state=random_state, eval_metric="logloss", n_jobs=-1
        )
        return Pipeline([("clf", clf)]) if scaled_pipeline else clf
    elif name in ["lgb", "lgbm", "lightgbm"]:
        clf = LGBMClassifier(
            n_estimators=150, max_depth=6, learning_rate=0.1,
            random_state=random_state, verbose=-1, n_jobs=-1
        )
        return Pipeline([("clf", clf)]) if scaled_pipeline else clf
    else:
        raise ValueError(f"Unknown model name: {model_name}")


def fit_nested_classifier(model_name: str, X_train, y_train, groups_train=None, inner_splits: int = 3, random_state: int = config.RANDOM_SEED):
    """
    Perform inner-fold cross-validation tuning strictly inside the training fold,
    returning the best fitted estimator pipeline and selected hyperparameters.
    """
    pipe = get_classifier(model_name, random_state=random_state, scaled_pipeline=True)
    grid = PARAM_GRIDS.get(model_name.lower(), {})

    if not grid:
        pipe.fit(X_train, y_train)
        return pipe, {}

    if groups_train is not None and len(np.unique(groups_train)) >= inner_splits:
        cv = StratifiedGroupKFold(n_splits=inner_splits, shuffle=True, random_state=random_state)
        split_iter = list(cv.split(X_train, y_train, groups=groups_train))
    else:
        from sklearn.model_selection import StratifiedKFold
        cv = StratifiedKFold(n_splits=inner_splits, shuffle=True, random_state=random_state)
        split_iter = cv

    gs = GridSearchCV(
        pipe,
        param_grid=grid,
        cv=split_iter,
        scoring="f1_macro" if len(np.unique(y_train)) > 2 else "f1",
        n_jobs=-1,
        refit=True,
    )
    gs.fit(X_train, y_train)
    return gs.best_estimator_, gs.best_params_


def evaluate_predictions(y_true, y_pred, y_prob=None):
    """Compute binary or multi-class classification metrics including MCC and ROC-AUC."""
    unique_classes = np.unique(np.concatenate([y_true, y_pred]))
    is_multiclass = len(unique_classes) > 2
    avg_mode = "macro" if is_multiclass else "binary"

    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, average=avg_mode, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, average=avg_mode, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, average=avg_mode, zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }

    if y_prob is not None:
        try:
            if is_multiclass:
                metrics["roc_auc"] = float(roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro"))
            elif y_prob.ndim == 2 and y_prob.shape[1] > 1:
                metrics["roc_auc"] = float(roc_auc_score(y_true, y_prob[:, 1]))
            else:
                metrics["roc_auc"] = float(roc_auc_score(y_true, y_prob))
        except Exception:
            metrics["roc_auc"] = None
    else:
        metrics["roc_auc"] = None

    return metrics


def corrected_resampled_ttest(diff_scores: np.ndarray, n_train: int, n_test: int):
    """
    Nadeau & Bengio (2003) corrected resampled t-test for comparing models across CV folds.
    Corrects variance underestimation caused by overlapping training data across folds.
    """
    diff = np.array(diff_scores, dtype=float)
    k = len(diff)
    if k <= 1:
        return 0.0, 1.0

    mean_diff = float(np.mean(diff))
    var_diff = float(np.var(diff, ddof=1))

    correction = (1.0 / k) + (float(n_test) / float(n_train))
    denom = np.sqrt(correction * var_diff)

    if denom <= 1e-12:
        return 0.0, 1.0

    t_stat = mean_diff / denom
    df = k - 1
    p_value = 2.0 * (1.0 - stats.t.cdf(np.abs(t_stat), df))
    return float(t_stat), float(p_value)
