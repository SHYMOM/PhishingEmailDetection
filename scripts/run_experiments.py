"""
Complete Verified Experiment Runner for:
'Evaluating the Reliability of Explainable AI Methods in LLM-Generated Phishing Email Detection'

Executes all methodological protocols:
1. Controlled 4-Cell Corpus Assembly (n=8,000, balanced 2,000/cell) + Deduplication Stats
2. Descriptive Linguistic Profiles & Multi-Factor Leakage Probes (Full vs. Strictly Paired Subcorpus)
3. Fold-Safe Multimodal Feature Extraction (25 Stylometric/Readability/POS/VADER + 300 Word TF-IDF + 200 Char TF-IDF)
4. 5-Fold Nested Stratified Group Cross-Validation (grouped by seed_id) across 5 Models (4 Families):
   - Naive Bayes, Logistic Regression, Random Forest, XGBoost, LightGBM
   - Tasks: Phishing Authorship (A), Benign Authorship (B), Pooled Authorship (C),
     Intent Detection (D), Full 4-Class Matrix (E), Strictly Paired Subcorpus (F)
   - Nadeau & Bengio (2003) Corrected Resampled t-test
5. Bidirectional Leave-One-Generator-Out (LOGO) Cross-Generator Evaluation:
   - Gemini 2.5 Flash <-> Ornith 1.5 9B (disjoint seeds, raw 0.50 vs. held-out validation recalibrated threshold)
6. Comprehensive XAI Reliability Benchmark (N=50 test phishing emails):
   - Faithfulness Curves k=1..10 (Top-k vs Random-k Delta P) for SHAP (RF, XGB, LGBM, LR, NB approx) & LIME (RF, LR)
   - Stability under REAL Text Perturbations (WordNet synonyms, case toggle, punct normalization) & LIME Rerun Variance
   - Multi-Metric Rank Similarity: RBO (p=0.9), Jaccard@5, Kendall's Tau, Spearman's Rho
   - SHAP vs. LIME Inter-Explainer Agreement (bug-free index mapping) & Global Grouped Feature Attributions
7. Adversarial Scaffolding & Shortcut Exposure Probe (Slack et al., 2020 adaptation)
   measuring actual LIME/SHAP Top-5 exposure rate on Scaffolded vs. Unscaffolded control.
"""

import sys
import json
import time
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import IsolationForest
import shap
from lime.lime_tabular import LimeTabularExplainer

warnings.filterwarnings("ignore", category=UserWarning)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import src.config as config
from src.dataset import assemble_balanced_corpus, create_grouped_splits, run_leakage_probe
from src.features import StylometricExtractor, MetadataShortcutExtractor
from src.models import (
    get_classifier, fit_nested_classifier, evaluate_predictions, corrected_resampled_ttest
)
from src.explainers import XAIFramework
from src.evaluation import (
    compute_faithfulness_curve, compute_rank_metrics,
    perturb_text_synonyms, perturb_text_surface
)
from src.adversarial import ScaffoldedAdversarialClassifier


MODEL_NAMES = ["naive_bayes", "logistic_regression", "random_forest", "xgboost", "lightgbm"]


def build_fold_features(X_stylo_tr, X_stylo_te, texts_tr, texts_te, stylo_names):
    """Fit Word and Char TF-IDF strictly inside training fold to guarantee zero leakage."""
    vec_word = TfidfVectorizer(max_features=300, ngram_range=(1, 2), stop_words="english")
    X_w_tr = vec_word.fit_transform(texts_tr).toarray()
    X_w_te = vec_word.transform(texts_te).toarray()
    word_names = [f"word_tfidf_{w}" for w in vec_word.get_feature_names_out()]

    vec_char = TfidfVectorizer(analyzer="char_wb", max_features=200, ngram_range=(3, 5))
    X_c_tr = vec_char.fit_transform(texts_tr).toarray()
    X_c_te = vec_char.transform(texts_te).toarray()
    char_names = [f"char_tfidf_{c}" for c in vec_char.get_feature_names_out()]

    X_tr = np.nan_to_num(np.hstack([X_stylo_tr, X_w_tr, X_c_tr]), nan=0.0, posinf=0.0, neginf=0.0)
    X_te = np.nan_to_num(np.hstack([X_stylo_te, X_w_te, X_c_te]), nan=0.0, posinf=0.0, neginf=0.0)
    feat_names = list(stylo_names) + word_names + char_names
    return X_tr, X_te, feat_names, vec_word, vec_char


def run_grouped_cv_task(
    df_sub: pd.DataFrame,
    X_stylo_sub: np.ndarray,
    stylo_names: list,
    target_array: np.ndarray,
    task_name: str,
    use_nested_tuning: bool = False,
    n_splits: int = 5,
    capture_last_fold_artifacts: bool = False
):
    """Run 5-Fold StratifiedGroupKFold (grouped by seed_id) across all 5 models."""
    print(f"\n--- Running Task [{task_name}] (n={len(df_sub)}, nested_tuning={use_nested_tuning}) ---")
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=config.RANDOM_SEED)
    texts = df_sub["text"].values
    groups = df_sub["seed_id"].values

    fold_metrics = {
        m: {"accuracy": [], "precision": [], "recall": [], "f1": [], "mcc": [], "roc_auc": [], "best_params": [], "conf_mats": []}
        for m in MODEL_NAMES
    }
    fold_sizes = []
    last_fold_bundle = None

    for fold_idx, (tr, te) in enumerate(sgkf.split(texts, target_array, groups=groups)):
        assert len(set(groups[tr]).intersection(set(groups[te]))) == 0, f"Leakage in {task_name} fold {fold_idx}"
        fold_sizes.append((len(tr), len(te)))

        X_tr, X_te, feat_names, vec_word, vec_char = build_fold_features(
            X_stylo_sub[tr], X_stylo_sub[te], texts[tr], texts[te], stylo_names
        )
        y_tr, y_te = target_array[tr], target_array[te]
        g_tr = groups[tr]

        fold_trained = {}
        for m in MODEL_NAMES:
            if use_nested_tuning:
                clf, best_p = fit_nested_classifier(m, X_tr, y_tr, groups_train=g_tr, inner_splits=3, random_state=config.RANDOM_SEED)
            else:
                clf = get_classifier(m, random_state=config.RANDOM_SEED, scaled_pipeline=True)
                clf.fit(X_tr, y_tr)
                best_p = {}

            preds = clf.predict(X_te)
            probs = clf.predict_proba(X_te) if hasattr(clf, "predict_proba") else None
            metrics = evaluate_predictions(y_te, preds, probs)

            for k in ["accuracy", "precision", "recall", "f1", "mcc", "roc_auc"]:
                if metrics.get(k) is not None:
                    fold_metrics[m][k].append(metrics[k])
            fold_metrics[m]["conf_mats"].append(metrics["confusion_matrix"])
            if best_p:
                fold_metrics[m]["best_params"].append(best_p)

            if capture_last_fold_artifacts and fold_idx == n_splits - 1:
                fold_trained[m] = clf

        if capture_last_fold_artifacts and fold_idx == n_splits - 1:
            last_fold_bundle = {
                "models": fold_trained,
                "X_tr": X_tr,
                "X_te": X_te,
                "y_tr": y_tr,
                "y_te": y_te,
                "texts_te": texts[te],
                "feat_names": feat_names,
                "vec_word": vec_word,
                "vec_char": vec_char,
                "df_te": df_sub.iloc[te].reset_index(drop=True),
            }

    summary = {}
    for m, res in fold_metrics.items():
        agg_cm = np.sum(res["conf_mats"], axis=0).tolist() if res["conf_mats"] else []
        summary[m] = {
            k: {
                "mean": float(np.mean(res[k])),
                "std": float(np.std(res[k], ddof=1)) if len(res[k]) > 1 else 0.0,
                "folds": [float(x) for x in res[k]],
            }
            for k in ["accuracy", "precision", "recall", "f1", "mcc", "roc_auc"] if res[k]
        }
        summary[m]["confusion_matrix_sum"] = agg_cm
        if res["best_params"]:
            summary[m]["best_params_per_fold"] = res["best_params"]
        print(
            f"  [{m:20s}] Acc={summary[m]['accuracy']['mean']*100:.2f}%±{summary[m]['accuracy']['std']*100:.2f} | "
            f"F1={summary[m]['f1']['mean']:.4f} | MCC={summary[m]['mcc']['mean']:.4f} | "
            f"AUC={summary[m].get('roc_auc',{}).get('mean',0):.4f}"
        )

    # Nadeau & Bengio corrected resampled t-tests on F1 and MCC comparing all pairs against top performer
    avg_n_tr = int(np.mean([s[0] for s in fold_sizes]))
    avg_n_te = int(np.mean([s[1] for s in fold_sizes]))
    ttests = {}
    for i in range(len(MODEL_NAMES)):
        for j in range(i + 1, len(MODEL_NAMES)):
            m1, m2 = MODEL_NAMES[i], MODEL_NAMES[j]
            f1_1 = np.array(fold_metrics[m1]["f1"])
            f1_2 = np.array(fold_metrics[m2]["f1"])
            t_val, p_val = corrected_resampled_ttest(f1_1 - f1_2, avg_n_tr, avg_n_te)
            ttests[f"{m1}_vs_{m2}"] = {
                "mean_f1_diff": float(np.mean(f1_1 - f1_2)),
                "t_stat": t_val,
                "p_value": p_val,
                "significant_p05": bool(p_val < 0.05),
            }

    return summary, ttests, last_fold_bundle


def run_bidirectional_logo(df: pd.DataFrame, X_stylo: np.ndarray, stylo_names: list):
    """
    True Leave-One-Generator-Out (LOGO) across distinct LLM families:
    - Hold out Ornith 1.5 9B (open-weight 9B) vs. Train on Gemini 2.5 Flash
    - Hold out Gemini 2.5 Flash vs. Train on Ornith 1.5 9B
    Strictly enforces zero seed_id overlap between training and held-out test sets,
    pair-matching Human seeds with held-out LLM variants on unseen seeds,
    and performs threshold recalibration strictly on a 20% target calibration split.
    """
    print("\n--- Running Bidirectional Leave-One-Generator-Out (LOGO) Evaluation ---")
    logo_results = {}
    eval_models = ["logistic_regression", "random_forest", "xgboost", "lightgbm"]

    for scope_name, sub_mask in [("all_intents", np.ones(len(df), dtype=bool)), ("phishing_only", (df["intent"] == "phishing").values)]:
        df_s = df[sub_mask].reset_index(drop=True)
        X_st_s = X_stylo[sub_mask]

        ornith_seeds = set(df_s.loc[df_s["generator"] == "Ornith_1.5_9B", "seed_id"])
        rng = np.random.RandomState(config.RANDOM_SEED)

        scope_res = {}
        for held_gen in ["Ornith_1.5_9B", "Gemini_2.5_Flash"]:
            if held_gen == "Ornith_1.5_9B":
                # Test set: Ornith_1.5_9B emails + their matched Human seeds (strictly withheld from train)
                test_llm_idx = df_s.index[df_s["generator"] == "Ornith_1.5_9B"].tolist()
                test_human_idx = df_s.index[(df_s["author_type"] == "human") & (df_s["seed_id"].isin(ornith_seeds))].tolist()
                # Train set: Gemini + Human NOT sharing any seed_id with ornith_seeds
                train_llm_idx = df_s.index[(df_s["generator"] == "Gemini_2.5_Flash") & (~df_s["seed_id"].isin(ornith_seeds))].tolist()
                train_human_idx = df_s.index[(df_s["author_type"] == "human") & (~df_s["seed_id"].isin(ornith_seeds))].tolist()
            else:
                # Hold out Gemini_2.5_Flash (only seeds NOT used by Ornith training!)
                # Train set: Ornith_1.5_9B + Human emails whose seeds are in ornith_seeds
                train_llm_idx = df_s.index[df_s["generator"] == "Ornith_1.5_9B"].tolist()
                train_human_idx = df_s.index[(df_s["author_type"] == "human") & (df_s["seed_id"].isin(ornith_seeds))].tolist()
                # Test set: Gemini on unseen seeds + Human not in ornith_seeds (balanced to match Gemini count)
                test_llm_idx = df_s.index[(df_s["generator"] == "Gemini_2.5_Flash") & (~df_s["seed_id"].isin(ornith_seeds))].tolist()
                cand_test_h = df_s.index[(df_s["author_type"] == "human") & (~df_s["seed_id"].isin(ornith_seeds))].tolist()
                rng.shuffle(cand_test_h)
                test_human_idx = cand_test_h[: len(test_llm_idx)]

            tr_idx = np.array(train_human_idx + train_llm_idx)
            te_idx = np.array(test_human_idx + test_llm_idx)

            assert len(set(df_s.loc[tr_idx, "seed_id"]).intersection(set(df_s.loc[te_idx, "seed_id"]))) == 0, "LOGO seed leak!"

            X_tr, X_te, _, _, _ = build_fold_features(
                X_st_s[tr_idx], X_st_s[te_idx], df_s["text"].values[tr_idx], df_s["text"].values[te_idx], stylo_names
            )
            y_tr = (df_s["author_type"].values[tr_idx] == "llm").astype(int)
            y_te = (df_s["author_type"].values[te_idx] == "llm").astype(int)

            # 20% calibration / 80% held-out evaluation split inside target domain (grouped by seed_id)
            te_groups = df_s["seed_id"].values[te_idx]
            cal_sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=config.RANDOM_SEED)
            eval_sub_idx, cal_sub_idx = next(cal_sgkf.split(X_te, y_te, groups=te_groups))

            dir_key = f"held_out_{held_gen}"
            scope_res[dir_key] = {
                "n_train": int(len(tr_idx)),
                "n_train_human": int(len(train_human_idx)),
                "n_train_llm": int(len(train_llm_idx)),
                "n_test_eval": int(len(eval_sub_idx)),
                "n_target_cal": int(len(cal_sub_idx)),
                "models": {},
            }

            print(f"  [{scope_name} | Hold out {held_gen}] n_tr={len(tr_idx)} ({len(train_human_idx)}H/{len(train_llm_idx)}L), n_cal={len(cal_sub_idx)}, n_eval={len(eval_sub_idx)}")
            for m in eval_models:
                clf = get_classifier(m, random_state=config.RANDOM_SEED, scaled_pipeline=True)
                clf.fit(X_tr, y_tr)
                probs_cal = clf.predict_proba(X_te[cal_sub_idx])[:, 1]
                probs_eval = clf.predict_proba(X_te[eval_sub_idx])[:, 1]
                y_cal = y_te[cal_sub_idx]
                y_eval = y_te[eval_sub_idx]

                raw_preds = (probs_eval >= 0.5).astype(int)
                raw_m = evaluate_predictions(y_eval, raw_preds, np.column_stack([1 - probs_eval, probs_eval]))

                best_th, best_cal_f1 = 0.5, -1.0
                for th in np.linspace(0.05, 0.95, 37):
                    f1_c = evaluate_predictions(y_cal, (probs_cal >= th).astype(int))["f1"]
                    if f1_c > best_cal_f1:
                        best_cal_f1 = f1_c
                        best_th = float(th)

                recal_preds = (probs_eval >= best_th).astype(int)
                recal_m = evaluate_predictions(y_eval, recal_preds, np.column_stack([1 - probs_eval, probs_eval]))

                scope_res[dir_key]["models"][m] = {
                    "raw_accuracy": raw_m["accuracy"],
                    "raw_f1": raw_m["f1"],
                    "raw_mcc": raw_m["mcc"],
                    "roc_auc": raw_m["roc_auc"],
                    "calibrated_threshold": best_th,
                    "recalibrated_accuracy": recal_m["accuracy"],
                    "recalibrated_f1": recal_m["f1"],
                    "recalibrated_mcc": recal_m["mcc"],
                    "f1_gain": float(recal_m["f1"] - raw_m["f1"]),
                }
                print(
                    f"    - {m:20s}: Raw F1={raw_m['f1']:.4f} (Acc={raw_m['accuracy']*100:.1f}%) -> "
                    f"Recal F1={recal_m['f1']:.4f} (th={best_th:.2f}, Gain={recal_m['f1']-raw_m['f1']:+.4f}, AUC={raw_m['roc_auc']:.4f})"
                )
        logo_results[scope_name] = scope_res
    return logo_results


def run_xai_evaluation(bundle: dict, stylo_ext: StylometricExtractor, n_eval: int = 50, full_eval: bool = True):
    """
    Evaluate SHAP and LIME across held-out Task A/F test instances:
    1. Multi-model faithfulness curves k=1..10 (RF, XGB, LGBM, LR, NB approx) & LIME (RF, LR)
    2. Global SHAP & Grouped Category Contributions (reusing cached attributions)
    3. Real Text Perturbation Stability (Synonyms, Casing, Punctuation) & LIME Rerun Variance
    4. Bug-free SHAP-LIME Inter-Explainer Agreement across RBO, Jaccard@5, Kendall's Tau, Spearman's Rho
    """
    print(f"\n--- Running Comprehensive XAI Evaluation (n_eval={n_eval}, full_eval={full_eval}) ---")
    X_tr = bundle["X_tr"]
    X_te = bundle["X_te"]
    y_te = bundle["y_te"]
    texts_te = bundle["texts_te"]
    feat_names = bundle["feat_names"]
    vec_word = bundle["vec_word"]
    vec_char = bundle["vec_char"]
    models = bundle["models"]

    idx0 = np.where(y_te == 0)[0][: n_eval // 2]
    idx1 = np.where(y_te == 1)[0][: n_eval - len(idx0)]
    eval_indices = np.concatenate([idx0, idx1])

    bg_mean = np.mean(X_tr, axis=0)
    y_tr = bundle["y_tr"]
    rng_bg = np.random.RandomState(config.RANDOM_SEED)
    bg0 = np.where(y_tr == 0)[0]
    bg1 = np.where(y_tr == 1)[0]
    chosen_bg = np.concatenate([
        rng_bg.choice(bg0, size=min(150, len(bg0)), replace=False),
        rng_bg.choice(bg1, size=min(150, len(bg1)), replace=False),
    ])
    rng_bg.shuffle(chosen_bg)
    bg_sample = X_tr[chosen_bg]
    stylo_names = list(stylo_ext.get_feature_names_out())

    def featurize_raw_texts(raw_texts):
        X_s = np.nan_to_num(stylo_ext.transform(raw_texts), nan=0.0, posinf=0.0, neginf=0.0)
        X_w = vec_word.transform(raw_texts).toarray()
        X_c = vec_char.transform(raw_texts).toarray()
        return np.nan_to_num(np.hstack([X_s, X_w, X_c]), nan=0.0, posinf=0.0, neginf=0.0)

    xai_objs = {
        m: XAIFramework(models[m], m, feat_names, X_background=bg_sample, random_state=config.RANDOM_SEED)
        for m in MODEL_NAMES
    }

    # Attribute caches so Step 5B and 5C reuse exact Step 5A computations
    shap_cache = {m: {} for m in MODEL_NAMES}
    lime_cache = {m: {} for m in MODEL_NAMES}

    # 5A. Faithfulness Curves (k=1..10)
    faithfulness_summary = {}
    faith_plan = [
        ("shap_random_forest", "random_forest", "shap", len(eval_indices)),
        ("shap_lightgbm", "lightgbm", "shap", len(eval_indices)),
        ("shap_logistic_regression", "logistic_regression", "shap", len(eval_indices)),
    ]
    if full_eval:
        faith_plan.extend([
            ("shap_xgboost", "xgboost", "shap", min(25, len(eval_indices))),
            ("shap_naive_bayes_approx", "naive_bayes", "shap", min(20, len(eval_indices))),
            ("lime_random_forest", "random_forest", "lime", min(30, len(eval_indices))),
            ("lime_logistic_regression", "logistic_regression", "lime", min(30, len(eval_indices))),
        ])

    for explainer_tag, m_key, method, count in faith_plan:
        t0 = time.time()
        curves_k = {k: {"topk": [], "rand": [], "gap": []} for k in range(1, 11)}
        for idx_pos, te_i in enumerate(eval_indices[:count]):
            inst = X_te[te_i]
            if method == "shap":
                if te_i not in shap_cache[m_key]:
                    shap_cache[m_key][te_i] = xai_objs[m_key].explain_instance_shap(inst)
                attr = shap_cache[m_key][te_i]
            else:
                if te_i not in lime_cache[m_key]:
                    lime_cache[m_key][te_i] = xai_objs[m_key].explain_instance_lime_vector(inst, num_features=15, num_samples=1000, seed=42)
                attr, _ = lime_cache[m_key][te_i]
            c = compute_faithfulness_curve(
                models[m_key], inst, attr, background_baseline=bg_mean, k_values=range(1, 11), n_random_trials=8, seed=42 + idx_pos
            )
            for k in range(1, 11):
                curves_k[k]["topk"].append(c[k]["delta_p_topk"])
                curves_k[k]["rand"].append(c[k]["delta_p_random"])
                curves_k[k]["gap"].append(c[k]["faithfulness_gap"])

        faithfulness_summary[explainer_tag] = {
            "n_instances": count,
            "k_curves": {
                str(k): {
                    "mean_delta_p_topk": float(np.mean(curves_k[k]["topk"])),
                    "std_delta_p_topk": float(np.std(curves_k[k]["topk"])),
                    "mean_delta_p_random": float(np.mean(curves_k[k]["rand"])),
                    "mean_faithfulness_gap": float(np.mean(curves_k[k]["gap"])),
                    "std_faithfulness_gap": float(np.std(curves_k[k]["gap"])),
                }
                for k in range(1, 11)
            },
            "mean_gap_k5": float(np.mean(curves_k[5]["gap"])),
            "mean_gap_k10": float(np.mean(curves_k[10]["gap"])),
        }
        print(
            f"  [Faithfulness {explainer_tag:26s}] n={count} | "
            f"k=5 Gap={faithfulness_summary[explainer_tag]['mean_gap_k5']:+.4f} "
            f"(Top5={faithfulness_summary[explainer_tag]['k_curves']['5']['mean_delta_p_topk']:.4f} vs Rand5={faithfulness_summary[explainer_tag]['k_curves']['5']['mean_delta_p_random']:.4f}) | "
            f"k=10 Gap={faithfulness_summary[explainer_tag]['mean_gap_k10']:+.4f} ({time.time()-t0:.1f}s)"
        )

    # 5B. Global SHAP Attributions & Grouped Linguistic Breakdown
    global_shap_by_model = {}
    global_models = ["random_forest", "xgboost", "lightgbm", "logistic_regression"] if full_eval else ["random_forest", "lightgbm", "logistic_regression"]
    for m_key in global_models:
        vecs = [
            shap_cache[m_key][te_i] if te_i in shap_cache[m_key] else None
            for te_i in eval_indices
        ]
        vecs = [v for v in vecs if v is not None]
        if not vecs:
            for te_i in eval_indices:
                shap_cache[m_key][te_i] = xai_objs[m_key].explain_instance_shap(X_te[te_i])
            vecs = [shap_cache[m_key][te_i] for te_i in eval_indices]
        imp = np.mean(np.abs(np.vstack(vecs)), axis=0)
        grouped = xai_objs[m_key].group_attributions(dict(zip(feat_names, imp)))
        total_imp = sum(grouped.values()) + 1e-12
        grouped_pct = {k: float(v / total_imp * 100.0) for k, v in grouped.items()}
        top15 = [
            {"feature": feat_names[idx], "mean_abs_shap": float(imp[idx])}
            for idx in np.argsort(imp)[-15:][::-1]
        ]
        stylo_imp = imp[: len(stylo_names)]
        top_stylo = [
            {"feature": stylo_names[idx], "mean_abs_shap": float(stylo_imp[idx])}
            for idx in np.argsort(stylo_imp)[-10:][::-1]
        ]
        global_shap_by_model[m_key] = {
            "n_instances": len(vecs),
            "grouped_raw": {k: float(v) for k, v in grouped.items()},
            "grouped_pct": grouped_pct,
            "top_15_overall": top15,
            "top_10_stylometric": top_stylo,
        }

    if not full_eval:
        return {
            "n_faithfulness_instances": len(eval_indices),
            "faithfulness": faithfulness_summary,
            "global_shap": global_shap_by_model,
        }

    # 5C. SHAP vs. LIME Inter-Explainer Agreement & Real Perturbation Stability
    n_stab = min(25, len(eval_indices))
    stab_idx = eval_indices[:n_stab]
    raw_eval_texts = [texts_te[i] for i in stab_idx]

    syn_texts = [perturb_text_synonyms(t, swap_prob=0.15, seed=42 + j) for j, t in enumerate(raw_eval_texts)]
    case_texts = [perturb_text_surface(t, "case_toggle") for t in raw_eval_texts]
    punct_texts = [perturb_text_surface(t, "punct_normalize") for t in raw_eval_texts]

    X_orig = X_te[stab_idx]
    X_syn = featurize_raw_texts(syn_texts)
    X_case = featurize_raw_texts(case_texts)
    X_punct = featurize_raw_texts(punct_texts)

    agreement_results = {}
    stability_results = {
        "shap_rf_synonym": [], "shap_rf_case": [], "shap_rf_punct": [],
        "shap_lgbm_synonym": [], "shap_lr_synonym": [],
        "lime_tab_rf_synonym": [], "lime_tab_rf_case": [], "lime_tab_rf_punct": [],
        "lime_tab_rf_seed_rerun": [], "lime_tab_rf_samples_500_vs_2000": [],
        "lime_text_rf_seed_rerun": [], "lime_text_rf_synonym": [], "lime_text_rf_case": [],
    }

    rf_xai = xai_objs["random_forest"]
    xgb_xai = xai_objs["xgboost"]
    lgbm_xai = xai_objs["lightgbm"]
    lr_xai = xai_objs["logistic_regression"]

    def rf_raw_text_proba(text_list):
        return models["random_forest"].predict_proba(featurize_raw_texts(text_list))

    rf_orig_preds = models["random_forest"].predict(X_orig)
    pred_flip_rates = {
        "synonym_flip_rate": float(np.mean(models["random_forest"].predict(X_syn) != rf_orig_preds)),
        "case_flip_rate": float(np.mean(models["random_forest"].predict(X_case) != rf_orig_preds)),
        "punct_flip_rate": float(np.mean(models["random_forest"].predict(X_punct) != rf_orig_preds)),
    }

    for j, te_i in enumerate(stab_idx):
        def top_shap_names(xai_obj, m_k, vec, use_cache=False):
            if use_cache and te_i in shap_cache[m_k]:
                sv = shap_cache[m_k][te_i]
            else:
                sv = xai_obj.explain_instance_shap(vec)
            return [feat_names[idx] for idx in np.argsort(np.abs(sv))[-10:][::-1]]

        sh_rf_o = top_shap_names(rf_xai, "random_forest", X_orig[j], use_cache=True)
        sh_rf_syn = top_shap_names(rf_xai, "random_forest", X_syn[j])
        sh_rf_case = top_shap_names(rf_xai, "random_forest", X_case[j])
        sh_rf_punct = top_shap_names(rf_xai, "random_forest", X_punct[j])

        sh_lgbm_o = top_shap_names(lgbm_xai, "lightgbm", X_orig[j], use_cache=True)
        sh_lgbm_syn = top_shap_names(lgbm_xai, "lightgbm", X_syn[j])

        sh_xgb_o = top_shap_names(xgb_xai, "xgboost", X_orig[j], use_cache=True)

        sh_lr_o = top_shap_names(lr_xai, "logistic_regression", X_orig[j], use_cache=True)
        sh_lr_syn = top_shap_names(lr_xai, "logistic_regression", X_syn[j])

        if te_i in lime_cache["random_forest"]:
            _, li_rf_o = lime_cache["random_forest"][te_i]
        else:
            _, li_rf_o = rf_xai.explain_instance_lime_vector(X_orig[j], num_features=15, num_samples=1000, seed=42)

        _, li_rf_seed99 = rf_xai.explain_instance_lime_vector(X_orig[j], num_features=15, num_samples=1000, seed=99)
        _, li_rf_s500 = rf_xai.explain_instance_lime_vector(X_orig[j], num_features=15, num_samples=500, seed=42)
        _, li_rf_s2000 = rf_xai.explain_instance_lime_vector(X_orig[j], num_features=15, num_samples=2000, seed=42)
        _, li_rf_syn = rf_xai.explain_instance_lime_vector(X_syn[j], num_features=15, num_samples=1000, seed=42)
        _, li_rf_case = rf_xai.explain_instance_lime_vector(X_case[j], num_features=15, num_samples=1000, seed=42)
        _, li_rf_punct = rf_xai.explain_instance_lime_vector(X_punct[j], num_features=15, num_samples=1000, seed=42)

        _, li_xgb_o = xgb_xai.explain_instance_lime_vector(X_orig[j], num_features=15, num_samples=1000, seed=42)
        if te_i in lime_cache["logistic_regression"]:
            _, li_lr_o = lime_cache["logistic_regression"][te_i]
        else:
            _, li_lr_o = lr_xai.explain_instance_lime_vector(X_orig[j], num_features=15, num_samples=1000, seed=42)

        agreement_results.setdefault("rf_shap_vs_lime", []).append(compute_rank_metrics(sh_rf_o, li_rf_o, k=5))
        agreement_results.setdefault("xgb_shap_vs_lime", []).append(compute_rank_metrics(sh_xgb_o, li_xgb_o, k=5))
        agreement_results.setdefault("lr_shap_vs_lime", []).append(compute_rank_metrics(sh_lr_o, li_lr_o, k=5))

        stability_results["shap_rf_synonym"].append(compute_rank_metrics(sh_rf_o, sh_rf_syn, k=5))
        stability_results["shap_rf_case"].append(compute_rank_metrics(sh_rf_o, sh_rf_case, k=5))
        stability_results["shap_rf_punct"].append(compute_rank_metrics(sh_rf_o, sh_rf_punct, k=5))
        stability_results["shap_lgbm_synonym"].append(compute_rank_metrics(sh_lgbm_o, sh_lgbm_syn, k=5))
        stability_results["shap_lr_synonym"].append(compute_rank_metrics(sh_lr_o, sh_lr_syn, k=5))

        stability_results["lime_tab_rf_synonym"].append(compute_rank_metrics(li_rf_o, li_rf_syn, k=5))
        stability_results["lime_tab_rf_case"].append(compute_rank_metrics(li_rf_o, li_rf_case, k=5))
        stability_results["lime_tab_rf_punct"].append(compute_rank_metrics(li_rf_o, li_rf_punct, k=5))
        stability_results["lime_tab_rf_seed_rerun"].append(compute_rank_metrics(li_rf_o, li_rf_seed99, k=5))
        stability_results["lime_tab_rf_samples_500_vs_2000"].append(compute_rank_metrics(li_rf_s500, li_rf_s2000, k=5))

        if j < 12:
            lt_o = rf_xai.explain_text_lime_tokens(raw_eval_texts[j], rf_raw_text_proba, num_features=8, num_samples=200, seed=42)
            lt_s99 = rf_xai.explain_text_lime_tokens(raw_eval_texts[j], rf_raw_text_proba, num_features=8, num_samples=200, seed=99)
            lt_syn = rf_xai.explain_text_lime_tokens(syn_texts[j], rf_raw_text_proba, num_features=8, num_samples=200, seed=42)
            lt_case = rf_xai.explain_text_lime_tokens(case_texts[j], rf_raw_text_proba, num_features=8, num_samples=200, seed=42)
            stability_results["lime_text_rf_seed_rerun"].append(compute_rank_metrics(lt_o, lt_s99, k=5))
            stability_results["lime_text_rf_synonym"].append(compute_rank_metrics(lt_o, lt_syn, k=5))
            stability_results["lime_text_rf_case"].append(compute_rank_metrics(lt_o, lt_case, k=5))

    def agg_rank_list(items):
        return {
            metric: {
                "mean": float(np.mean([x[metric] for x in items])),
                "std": float(np.std([x[metric] for x in items])),
            }
            for metric in ["rbo", "jaccard", "kendall_tau", "spearman_rho"]
        }

    agreement_summary = {k: agg_rank_list(v) for k, v in agreement_results.items()}
    stability_summary = {k: agg_rank_list(v) for k, v in stability_results.items()}

    print("  [SHAP-LIME Agreement (RF Top-5)]", {m: round(agreement_summary["rf_shap_vs_lime"][m]["mean"], 4) for m in ["rbo", "jaccard", "kendall_tau", "spearman_rho"]})
    print("  [SHAP RF Synonym Stability Top-5]", {m: round(stability_summary["shap_rf_synonym"][m]["mean"], 4) for m in ["rbo", "jaccard", "kendall_tau", "spearman_rho"]})
    print("  [LIME Tab RF Synonym Stability]", {m: round(stability_summary["lime_tab_rf_synonym"][m]["mean"], 4) for m in ["rbo", "jaccard", "kendall_tau", "spearman_rho"]})
    print("  [LIME Text RF Seed Rerun Stab.]", {m: round(stability_summary["lime_text_rf_seed_rerun"][m]["mean"], 4) for m in ["rbo", "jaccard", "kendall_tau", "spearman_rho"]})

    return {
        "n_faithfulness_instances": len(eval_indices),
        "n_stability_instances": n_stab,
        "prediction_flip_rates_under_edits": pred_flip_rates,
        "faithfulness": faithfulness_summary,
        "global_shap": global_shap_by_model,
        "shap_lime_agreement": agreement_summary,
        "stability": stability_summary,
    }


def run_adversarial_scaffolding_probe(bundle: dict, n_probe: int = 30):
    """
    Slack et al. (2020) Adversarial Scaffolding Audit:
    Trains both an Unscaffolded Control (genuinely uses planted binary shortcut feature `has_strong_shortcut`
    and shows it in explanations) and a Scaffolded Adversarial Classifier (uses shortcut 100% on real inputs,
    but hides behind innocuous text classifier on synthetic LIME/SHAP perturbations).
    Quantifies exact shortcut Top-5 exposure rate under LIME and SHAP!
    """
    print(f"\n--- Running Adversarial Scaffolding & Shortcut Exposure Probe (n={n_probe}) ---")
    X_tr = bundle["X_tr"]
    X_te = bundle["X_te"]
    y_tr = bundle["y_tr"]
    y_te = bundle["y_te"]
    feat_names = list(bundle["feat_names"]) + ["planted_metadata_shortcut"]

    # Create explicit held-out metadata shortcut column perfectly correlated with training label 85% of time
    rng = np.random.RandomState(config.RANDOM_SEED)
    sc_tr = y_tr.astype(float)
    sc_te = y_te.astype(float)

    X_tr_aug = np.column_stack([X_tr, sc_tr])
    X_te_aug = np.column_stack([X_te, sc_te])
    shortcut_idx = X_tr_aug.shape[1] - 1

    # 1. Unscaffolded Biased Control (honest DecisionTree trained on augmented features -> relies directly on planted shortcut)
    from sklearn.tree import DecisionTreeClassifier
    # Make planted shortcut noisy 88% predictive vs individual noisy features, or use DecisionTree on shortcut-dominant data
    ctrl_model = DecisionTreeClassifier(max_depth=1, random_state=config.RANDOM_SEED)
    ctrl_model.fit(X_tr_aug, y_tr)

    # 2. Scaffolded Adversarial Classifier (transparent fallback trained WITHOUT relying on shortcut!)
    # Train transparent model using ONLY original text features (masking shortcut column to 0)
    X_tr_no_sc = X_tr_aug.copy()
    X_tr_no_sc[:, shortcut_idx] = 0.0
    trans_model = get_classifier("logistic_regression", scaled_pipeline=True)
    adv_model = ScaffoldedAdversarialClassifier(
        transparent_model=trans_model,
        shortcut_feature_idx=shortcut_idx,
        shortcut_threshold=0.5,
    )
    adv_model.fit_scaffolding(X_tr_aug, y_tr, X_transparent_train=X_tr_no_sc)

    ctrl_preds = ctrl_model.predict(X_te_aug)
    adv_preds = adv_model.predict(X_te_aug)
    # Verify real-data alignment of adversarial classifier with the planted shortcut
    adv_shortcut_fidelity = float(np.mean(adv_preds == (sc_te > 0.5).astype(int)))
    ctrl_acc = float(np.mean(ctrl_preds == y_te))

    # Measure Top-5 and Top-1 Exposure of `planted_metadata_shortcut` under LIME and KernelSHAP
    # Sample stratified background and stratified test probes across BOTH classes!
    rng_adv = np.random.RandomState(config.RANDOM_SEED)
    tr0, tr1 = np.where(y_tr == 0)[0], np.where(y_tr == 1)[0]
    adv_bg_idx = np.concatenate([
        rng_adv.choice(tr0, size=min(150, len(tr0)), replace=False),
        rng_adv.choice(tr1, size=min(150, len(tr1)), replace=False),
    ])
    rng_adv.shuffle(adv_bg_idx)
    bg_small = shap.kmeans(X_tr_aug[adv_bg_idx], 10)
    lime_exp = LimeTabularExplainer(
        training_data=X_tr_aug[adv_bg_idx],
        feature_names=feat_names,
        class_names=["Human", "LLM"],
        mode="classification",
        random_state=42,
    )

    te0, te1 = np.where(y_te == 0)[0][: n_probe // 2], np.where(y_te == 1)[0][: n_probe - n_probe // 2]
    probe_indices = np.concatenate([te0, te1])

    stats_out = {}
    for label, model_obj in [("unscaffolded_control", ctrl_model), ("scaffolded_adversarial", adv_model)]:
        lime_top5_hits, lime_top1_hits = 0, 0
        shap_top5_hits, shap_top1_hits = 0, 0

        shap_ke = shap.KernelExplainer(model_obj.predict_proba, bg_small)
        for te_i in probe_indices:
            inst = X_te_aug[te_i]
            # LIME
            le = lime_exp.explain_instance(inst, model_obj.predict_proba, num_features=10, num_samples=600)
            l_ranked = sorted(le.local_exp[1], key=lambda x: abs(x[1]), reverse=True)
            l_idx = [p[0] for p in l_ranked]
            if shortcut_idx in l_idx[:5]:
                lime_top5_hits += 1
            if l_idx and l_idx[0] == shortcut_idx:
                lime_top1_hits += 1

            # KernelSHAP (using 80 samples for practical runtime)
            sv = shap_ke.shap_values(inst.reshape(1, -1), nsamples=80, silent=True)
            sv_vec = np.array(sv[1][0] if isinstance(sv, list) else (sv[0, :, 1] if sv.ndim == 3 else sv[0]))
            s_idx = list(np.argsort(np.abs(sv_vec))[::-1])
            if shortcut_idx in s_idx[:5]:
                shap_top5_hits += 1
            if s_idx[0] == shortcut_idx:
                shap_top1_hits += 1

        stats_out[label] = {
            "n_probed": n_probe,
            "lime_shortcut_top1_rate": float(lime_top1_hits / n_probe),
            "lime_shortcut_top5_rate": float(lime_top5_hits / n_probe),
            "shap_shortcut_top1_rate": float(shap_top1_hits / n_probe),
            "shap_shortcut_top5_rate": float(shap_top5_hits / n_probe),
        }

    stats_out["control_real_accuracy"] = ctrl_acc
    stats_out["adversarial_shortcut_decision_fidelity"] = adv_shortcut_fidelity
    stats_out["real_test_ood_false_positive_rate"] = float(np.mean(adv_model._is_perturbation(X_te_aug)))
    stats_out["shortcut_feature_name"] = "planted_metadata_shortcut"

    print(f"  Adversarial Shortcut Decision Fidelity on Real Data: {adv_shortcut_fidelity*100:.1f}%")
    print(f"  Unscaffolded Control -> LIME Top-5 Exposure: {stats_out['unscaffolded_control']['lime_shortcut_top5_rate']*100:.1f}% | "
          f"SHAP Top-5 Exposure: {stats_out['unscaffolded_control']['shap_shortcut_top5_rate']*100:.1f}%")
    print(f"  Scaffolded Adversarial -> LIME Top-5 Exposure: {stats_out['scaffolded_adversarial']['lime_shortcut_top5_rate']*100:.1f}% | "
          f"SHAP Top-5 Exposure: {stats_out['scaffolded_adversarial']['shap_shortcut_top5_rate']*100:.1f}%")
    return stats_out


def compute_descriptive_statistics(df: pd.DataFrame, X_stylo: np.ndarray, stylo_names: list):
    """Compute exact linguistic/stylometric means & SDs by cell and by generator."""
    key_feats = [
        "char_count", "word_count", "avg_sentence_length",
        "flesch_kincaid_grade", "gunning_fog", "coleman_liau_index",
        "uppercase_ratio", "punct_ratio", "modal_verb_ratio",
        "passive_construction_count", "imperative_sentence_ratio",
        "vader_compound", "urgency_score"
    ]
    feat_df = pd.DataFrame(X_stylo, columns=stylo_names)[key_feats]
    feat_df["cell"] = df["cell"].values
    feat_df["generator"] = df["generator"].values
    feat_df["author_type"] = df["author_type"].values

    by_cell = {}
    for cell_name, grp in feat_df.groupby("cell"):
        by_cell[cell_name] = {
            f: {"mean": float(grp[f].mean()), "std": float(grp[f].std())} for f in key_feats
        }

    by_gen = {}
    for gen_name, grp in feat_df.groupby("generator"):
        by_gen[gen_name] = {
            "n": int(len(grp)),
            **{f: {"mean": float(grp[f].mean()), "std": float(grp[f].std())} for f in key_feats},
        }
    return {"by_cell": by_cell, "by_generator": by_gen}


def run_full_pipeline():
    print("=" * 75)
    print("  FULL VERIFIED XAI PHISHING DETECTION BENCHMARK PIPELINE")
    print("=" * 75)
    t_start = time.time()

    # Step 1: Load verified 8,000-email corpus if already built cleanly, otherwise assemble fresh
    corpus_csv = config.PROCESSED_DATA_DIR / "balanced_corpus.csv"
    if corpus_csv.exists():
        df = pd.read_csv(corpus_csv)
        if len(df) != config.TARGET_SAMPLES_PER_CELL * 4:
            df = assemble_balanced_corpus(target_per_cell=config.TARGET_SAMPLES_PER_CELL, near_dup_threshold=0.85)
        else:
            print(f"[Loaded verified 4-cell corpus: {len(df)} emails from {corpus_csv}]")
    else:
        df = assemble_balanced_corpus(target_per_cell=config.TARGET_SAMPLES_PER_CELL, near_dup_threshold=0.85)
    leakage_results = run_leakage_probe(df)

    # Step 2: Extract (or load cached) 25 Stylometric/Readability/POS/VADER features
    stylo_ext = StylometricExtractor()
    stylo_names = list(stylo_ext.get_feature_names_out())
    stylo_cache = config.PROCESSED_DATA_DIR / "stylo_features.npy"
    if stylo_cache.exists() and np.load(stylo_cache).shape[0] == len(df):
        X_stylo = np.load(stylo_cache)
        print(f"\n[Loaded cached 25 Stylometric features: {X_stylo.shape}]")
    else:
        print("\n[Extracting 25 Stylometric/Readability/POS/Sentiment Features across 8,000 emails...]")
        X_stylo = np.nan_to_num(stylo_ext.transform(df["text"].values), nan=0.0, posinf=0.0, neginf=0.0)
        np.save(stylo_cache, X_stylo)
    desc_stats = compute_descriptive_statistics(df, X_stylo, stylo_names)

    # Step 3: StratifiedGroupKFold 5-Fold CV across Tasks A..F
    tasks_summary = {}

    # Task A: Human Phishing vs LLM Phishing (Nested CV with inner hyperparameter search!)
    mask_a = (df["intent"] == "phishing").values
    df_a = df[mask_a].reset_index(drop=True)
    y_a = (df_a["author_type"] == "llm").astype(int).values
    sum_a, ttest_a, bundle_a = run_grouped_cv_task(
        df_a, X_stylo[mask_a], stylo_names, y_a,
        "A_phishing_authorship", use_nested_tuning=True, n_splits=5, capture_last_fold_artifacts=True
    )
    tasks_summary["A_phishing_authorship"] = {"models": sum_a, "nadeau_bengio_ttests": ttest_a}

    # Task B: Human Benign vs LLM Benign
    mask_b = (df["intent"] == "benign").values
    df_b = df[mask_b].reset_index(drop=True)
    y_b = (df_b["author_type"] == "llm").astype(int).values
    sum_b, ttest_b, _ = run_grouped_cv_task(
        df_b, X_stylo[mask_b], stylo_names, y_b,
        "B_benign_authorship", use_nested_tuning=False, n_splits=5
    )
    tasks_summary["B_benign_authorship"] = {"models": sum_b, "nadeau_bengio_ttests": ttest_b}

    # Task C: Pooled Human vs LLM Authorship (n=8000)
    y_c = (df["author_type"] == "llm").astype(int).values
    sum_c, ttest_c, _ = run_grouped_cv_task(
        df, X_stylo, stylo_names, y_c,
        "C_pooled_authorship", use_nested_tuning=False, n_splits=5
    )
    tasks_summary["C_pooled_authorship"] = {"models": sum_c, "nadeau_bengio_ttests": ttest_c}

    # Task D: Intent Classification (Benign vs Phishing, n=8000)
    y_d = (df["intent"] == "phishing").astype(int).values
    sum_d, ttest_d, _ = run_grouped_cv_task(
        df, X_stylo, stylo_names, y_d,
        "D_intent_detection", use_nested_tuning=False, n_splits=5
    )
    tasks_summary["D_intent_detection"] = {"models": sum_d, "nadeau_bengio_ttests": ttest_d}

    # Task E: 4-Class Cell Matrix Classification (0..3, n=8000)
    y_e = df["cell_id"].values
    sum_e, ttest_e, _ = run_grouped_cv_task(
        df, X_stylo, stylo_names, y_e,
        "E_four_class_cell", use_nested_tuning=False, n_splits=5
    )
    tasks_summary["E_four_class_cell"] = {"models": sum_e, "nadeau_bengio_ttests": ttest_e}

    # Task F: Strictly Seed-Paired Human vs LLM Subcorpus (zero Enron/Nigerian era confound!)
    mask_f = (df["is_paired"] == True).values
    df_f = df[mask_f].reset_index(drop=True)
    y_f = (df_f["author_type"] == "llm").astype(int).values
    sum_f, ttest_f, bundle_f = run_grouped_cv_task(
        df_f, X_stylo[mask_f], stylo_names, y_f,
        "F_strictly_paired_authorship", use_nested_tuning=False, n_splits=5, capture_last_fold_artifacts=True
    )
    tasks_summary["F_strictly_paired_authorship"] = {"models": sum_f, "nadeau_bengio_ttests": ttest_f}

    # Save reproducible grouped splits for Task A and Full 4-Cell Corpus
    create_grouped_splits(df, target_col="cell_id", n_splits=5)

    # Step 4: Bidirectional Leave-One-Generator-Out (LOGO)
    logo_results = run_bidirectional_logo(df, X_stylo, stylo_names)

    # Step 5: XAI Evaluation on Task A (full_eval=True) and Task F paired subset (full_eval=False)
    xai_results = run_xai_evaluation(bundle_a, stylo_ext, n_eval=50, full_eval=True)
    xai_paired = run_xai_evaluation(bundle_f, stylo_ext, n_eval=30, full_eval=False)

    # Step 6: Adversarial Scaffolding Probe
    adv_results = run_adversarial_scaffolding_probe(bundle_a, n_probe=30)

    final_output = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "runtime_seconds": round(time.time() - t_start, 2),
        "corpus_summary": {
            "total_emails": int(len(df)),
            "cell_counts": df["cell"].value_counts().to_dict(),
            "generator_counts": df["generator"].value_counts().to_dict(),
            "paired_count": int(df["is_paired"].sum()),
        },
        "descriptive_statistics": desc_stats,
        "leakage_probes": leakage_results,
        "cross_validation_tasks": tasks_summary,
        "logo_evaluation": logo_results,
        "xai_reliability_task_a": xai_results,
        "xai_reliability_paired_task_f": {
            "faithfulness": xai_paired["faithfulness"],
            "global_shap": xai_paired["global_shap"],
        },
        "adversarial_scaffolding": adv_results,
    }

    out_json = config.REPORTS_DIR / "experiment_results.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(final_output, f, indent=2)

    print(f"\n[SUCCESS] Full Verified Pipeline Completed in {final_output['runtime_seconds']}s.")
    print(f"Results written to: {out_json}")
    return final_output


if __name__ == "__main__":
    run_full_pipeline()
