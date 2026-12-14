"""
Train and Export Final Verified Classifier Checkpoints to `models/checkpoints/`.

Uses the exact cleaned, deduplicated 8,000-email 4-cell corpus (`data/processed/balanced_corpus.csv`),
exact 25 Stylometric/Readability/POS/VADER features, and fold-consistent Word/Char TF-IDF (525 features total).

Exports self-contained `.joblib` checkpoints for all 5 model families across:
- `task_a_phishing_authorship` (Human vs. LLM Phishing, n=4,000; inner grouped CV tuned)
- `task_c_pooled_authorship` (Human vs. LLM Pooled, n=8,000)
- `task_d_intent_detection` (Benign vs. Phishing Intent, n=8,000)
- `task_e_four_class_cell` (4-Class Cell Attribution, n=8,000)

Also saves a native XGBoost JSON and LightGBM text booster alongside `.joblib` files,
and generates `models/checkpoints/model_manifest.json` with SHA-256 checksums.
"""

import sys
import json
import time
import hashlib
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import src.config as config
from src.features import StylometricExtractor
from src.models import get_classifier, fit_nested_classifier


MODEL_NAMES = ["naive_bayes", "logistic_regression", "random_forest", "xgboost", "lightgbm"]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def train_and_export_task(
    task_dir_name: str,
    df_sub: pd.DataFrame,
    X_stylo_sub: np.ndarray,
    y: np.ndarray,
    label_mapping: dict,
    stylo_names: list,
    use_nested_tuning: bool = False,
) -> dict:
    """Fit TF-IDF vectorizers + all 5 classifier pipelines and serialize to `models/checkpoints/<task>`."""
    out_dir = config.CHECKPOINTS_DIR / task_dir_name
    out_dir.mkdir(parents=True, exist_ok=True)

    texts = df_sub["text"].values
    groups = df_sub["seed_id"].values

    vec_word = TfidfVectorizer(max_features=300, ngram_range=(1, 2), stop_words="english")
    X_w = vec_word.fit_transform(texts).toarray()
    word_names = [f"word_tfidf_{w}" for w in vec_word.get_feature_names_out()]

    vec_char = TfidfVectorizer(analyzer="char_wb", max_features=200, ngram_range=(3, 5))
    X_c = vec_char.fit_transform(texts).toarray()
    char_names = [f"char_tfidf_{c}" for c in vec_char.get_feature_names_out()]

    X_full = np.nan_to_num(np.hstack([X_stylo_sub, X_w, X_c]), nan=0.0, posinf=0.0, neginf=0.0)
    feature_names = list(stylo_names) + word_names + char_names

    vec_bundle_path = out_dir / "tfidf_and_features.joblib"
    bg_mean = np.mean(X_full, axis=0, keepdims=True)
    joblib.dump(
        {
            "vec_word": vec_word,
            "vec_char": vec_char,
            "stylo_names": stylo_names,
            "feature_names": feature_names,
            "label_mapping": label_mapping,
            "bg_mean": bg_mean,
        },
        vec_bundle_path,
        compress=3,
    )

    task_info = {
        "n_samples": int(len(df_sub)),
        "n_features": int(X_full.shape[1]),
        "label_mapping": label_mapping,
        "vectorizer_file": str(vec_bundle_path.relative_to(config.PROJECT_ROOT)),
        "models": {},
    }

    print(f"\n=== Training & Exporting [{task_dir_name}] (n={len(df_sub)}, d={X_full.shape[1]}) ===")
    for m_name in MODEL_NAMES:
        t0 = time.time()
        if use_nested_tuning:
            clf, best_params = fit_nested_classifier(
                m_name, X_full, y, groups_train=groups, inner_splits=3, random_state=config.RANDOM_SEED
            )
        else:
            clf = get_classifier(m_name, random_state=config.RANDOM_SEED, scaled_pipeline=True)
            clf.fit(X_full, y)
            best_params = {}

        model_path = out_dir / f"{m_name}.joblib"
        joblib.dump(clf, model_path, compress=3)

        extra_exports = {}
        # Also save native booster representations for XGBoost and LightGBM
        est = clf.named_steps["clf"] if hasattr(clf, "named_steps") else clf
        if m_name == "xgboost":
            xgb_json = out_dir / "xgboost_native.json"
            est.save_model(xgb_json)
            extra_exports["native_json"] = str(xgb_json.relative_to(config.PROJECT_ROOT))
        elif m_name == "lightgbm":
            lgb_txt = out_dir / "lightgbm_native.txt"
            est.booster_.save_model(str(lgb_txt))
            extra_exports["native_txt"] = str(lgb_txt.relative_to(config.PROJECT_ROOT))

        train_acc = float(np.mean(clf.predict(X_full) == y))
        size_kb = round(model_path.stat().st_size / 1024.0, 1)
        task_info["models"][m_name] = {
            "file": str(model_path.relative_to(config.PROJECT_ROOT)),
            "size_kb": size_kb,
            "sha256": sha256_file(model_path),
            "best_params": best_params,
            "in_sample_sanity_acc": round(train_acc, 4),
            "fit_seconds": round(time.time() - t0, 2),
            **extra_exports,
        }
        print(f"  [SAVED] {m_name:20s} -> {model_path.name} ({size_kb} KB, train_acc={train_acc*100:.2f}%, {time.time()-t0:.1f}s)")

    return task_info


def main():
    t_start = time.time()
    corpus_csv = config.PROCESSED_DATA_DIR / "balanced_corpus.csv"
    stylo_cache = config.PROCESSED_DATA_DIR / "stylo_features.npy"

    if not corpus_csv.exists():
        raise FileNotFoundError(f"Missing {corpus_csv}. Run scripts/run_experiments.py first.")

    df = pd.read_csv(corpus_csv)
    stylo_ext = StylometricExtractor()
    stylo_names = list(stylo_ext.get_feature_names_out())

    if stylo_cache.exists() and np.load(stylo_cache).shape[0] == len(df):
        X_stylo = np.load(stylo_cache)
    else:
        X_stylo = np.nan_to_num(stylo_ext.transform(df["text"].values), nan=0.0, posinf=0.0, neginf=0.0)
        np.save(stylo_cache, X_stylo)

    manifest = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "corpus_file": str(corpus_csv.relative_to(config.PROJECT_ROOT)),
        "total_corpus_rows": int(len(df)),
        "random_seed": config.RANDOM_SEED,
        "tasks": {},
    }

    # 1. Task A: Human Phishing vs. LLM Phishing (nested 3-fold grouped hyperparameter tuning)
    mask_a = (df["intent"] == "phishing").values
    df_a = df[mask_a].reset_index(drop=True)
    y_a = (df_a["author_type"] == "llm").astype(int).values
    manifest["tasks"]["task_a_phishing_authorship"] = train_and_export_task(
        "task_a_phishing_authorship",
        df_a, X_stylo[mask_a], y_a,
        {0: "human_phishing", 1: "llm_phishing"},
        stylo_names,
        use_nested_tuning=True,
    )

    # 2. Task C: Pooled Authorship (Human vs. LLM)
    y_c = (df["author_type"] == "llm").astype(int).values
    manifest["tasks"]["task_c_pooled_authorship"] = train_and_export_task(
        "task_c_pooled_authorship",
        df, X_stylo, y_c,
        {0: "human", 1: "llm"},
        stylo_names,
        use_nested_tuning=False,
    )

    # 3. Task D: Intent Detection (Benign vs. Phishing)
    y_d = (df["intent"] == "phishing").astype(int).values
    manifest["tasks"]["task_d_intent_detection"] = train_and_export_task(
        "task_d_intent_detection",
        df, X_stylo, y_d,
        {0: "benign", 1: "phishing"},
        stylo_names,
        use_nested_tuning=False,
    )

    # 4. Task E: Full 4-Class Cell Matrix
    y_e = df["cell_id"].values
    manifest["tasks"]["task_e_four_class_cell"] = train_and_export_task(
        "task_e_four_class_cell",
        df, X_stylo, y_e,
        {0: "human_benign", 1: "human_phishing", 2: "llm_benign", 3: "llm_phishing"},
        stylo_names,
        use_nested_tuning=False,
    )

    manifest["total_elapsed_sec"] = round(time.time() - t_start, 2)
    manifest_path = config.CHECKPOINTS_DIR / "model_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(f"\n[SUCCESS] All checkpoints trained, serialized, and checksummed in {manifest['total_elapsed_sec']}s.")
    print(f"Manifest saved to: {manifest_path}")


if __name__ == "__main__":
    main()
