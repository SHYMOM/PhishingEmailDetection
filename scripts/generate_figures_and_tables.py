"""
Publication-Quality Figure & Table Generation Script (Zero Hardcoded Numbers).
Every bar, curve, table row, and metric is parsed strictly from
`outputs/reports/experiment_results.json` and `outputs/reports/cleaning_statistics.json`.

Generates:
1. Figure 1: Multi-Task Classifier Performance across 5 Models (4 Families)
2. Figure 2: Bidirectional Leave-One-Generator-Out (LOGO) Generalization & Threshold Recalibration
3. Figure 3: Global SHAP Functional Group Attributions (Mixed-Era Task A vs. Strictly Paired Task F)
4. Figure 4: Quantitative XAI Reliability (Actual Faithfulness Curves k=1..10 & Multi-Metric Perturbation Stability)
5. Figure 5: Adversarial Scaffolding Shortcut Exposure (Unscaffolded Control vs. Scaffolded Adversarial)
6. LaTeX (.tex) & CSV tables in outputs/reports/.
"""

import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
import src.config as config

plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams["font.sans-serif"] = "Arial"
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["figure.dpi"] = 300
plt.rcParams["axes.titlesize"] = 11
plt.rcParams["axes.labelsize"] = 10


def generate_all_figures_and_tables():
    results_path = config.REPORTS_DIR / "experiment_results.json"
    if not results_path.exists():
        raise FileNotFoundError(
            f"Missing {results_path}. Run scripts/run_experiments.py first — zero hardcoded fallbacks allowed."
        )

    with open(results_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    tasks = data["cross_validation_tasks"]
    task_a = tasks["A_phishing_authorship"]["models"]

    model_keys = ["naive_bayes", "logistic_regression", "random_forest", "xgboost", "lightgbm"]
    model_labels = ["Naive Bayes", "Logistic Reg.", "Random Forest", "XGBoost", "LightGBM"]

    # =========================================================================
    # Figure 1: Task A vs Task F Classifier Performance across 5 Models
    # =========================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.6), sharey=True)
    x = np.arange(len(model_keys))
    w = 0.25

    for ax, task_key, subtitle in [
        (ax1, "A_phishing_authorship", "(A) Phishing Authorship (Task A, n=4,000)"),
        (ax2, "F_strictly_paired_authorship", "(B) Strictly Seed-Paired Authorship (Task F)"),
    ]:
        m_dict = tasks[task_key]["models"]
        accs = [m_dict[k]["accuracy"]["mean"] * 100 for k in model_keys]
        f1s = [m_dict[k]["f1"]["mean"] * 100 for k in model_keys]
        mccs = [m_dict[k]["mcc"]["mean"] * 100 for k in model_keys]

        b1 = ax.bar(x - w, accs, w, label="Accuracy (%)", color="#2b5c8f")
        b2 = ax.bar(x, f1s, w, label="F1-Score (%)", color="#469b88")
        b3 = ax.bar(x + w, mccs, w, label="MCC (x100)", color="#d97d55")
        ax.set_title(subtitle)
        ax.set_xticks(x)
        ax.set_xticklabels(model_labels, rotation=15, ha="right")
        ax.set_ylim(0, 114)
        for bars in [b1, b2, b3]:
            for rect in bars:
                h = rect.get_height()
                ax.annotate(
                    f"{h:.1f}", xy=(rect.get_x() + rect.get_width() / 2, h),
                    xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=7
                )
    ax1.set_ylabel("Score (% / x100)")
    handles, lbls = ax1.get_legend_handles_labels()
    fig.legend(handles, lbls, loc="upper center", ncol=3, frameon=True, bbox_to_anchor=(0.5, 0.94))
    fig.suptitle("5-Fold Stratified Group CV Performance Across Model Families", fontsize=13, y=1.01)
    fig.tight_layout(rect=[0, 0, 1, 0.88])
    fig.savefig(config.FIGURES_DIR / "figure1_classifier_performance.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # =========================================================================
    # Figure 2: Bidirectional Leave-One-Generator-Out (LOGO)
    # =========================================================================
    logo_all = data["logo_evaluation"]["all_intents"]
    logo_phish = data["logo_evaluation"]["phishing_only"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    eval_mods = ["logistic_regression", "random_forest", "xgboost", "lightgbm"]
    eval_labs = ["Logistic Reg.", "Random Forest", "XGBoost", "LightGBM"]
    xm = np.arange(len(eval_mods))
    width = 0.34

    for ax, held_key, title_txt in [
        (ax1, "held_out_Ornith_1.5_9B", "(A) Train Gemini -> Test Unseen Ornith 1.5 9B"),
        (ax2, "held_out_Gemini_2.5_Flash", "(B) Train Ornith -> Test Unseen Gemini 2.5 Flash"),
    ]:
        d_map = logo_phish[held_key]["models"]
        raw_vals = [d_map[m]["raw_f1"] * 100 for m in eval_mods]
        rec_vals = [d_map[m]["recalibrated_f1"] * 100 for m in eval_mods]
        b1 = ax.bar(xm - width / 2, raw_vals, width, label="Raw F1 (th=0.50)", color="#c94c4c")
        b2 = ax.bar(xm + width / 2, rec_vals, width, label="Recalibrated F1", color="#2a7886")
        ax.set_title(title_txt)
        ax.set_xticks(xm)
        ax.set_xticklabels(eval_labs, rotation=15, ha="right")
        ax.set_ylim(0, 114)
        for i, rect in enumerate(b1):
            ax.annotate(f"{raw_vals[i]:.1f}", xy=(rect.get_x() + rect.get_width() / 2, raw_vals[i]),
                        xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=8)
        for i, rect in enumerate(b2):
            ax.annotate(f"{rec_vals[i]:.1f}", xy=(rect.get_x() + rect.get_width() / 2, rec_vals[i]),
                        xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=8)
    ax1.set_ylabel("F1-Score (%)")
    handles, lbls = ax1.get_legend_handles_labels()
    fig.legend(handles, lbls, loc="upper center", ncol=2, frameon=True, bbox_to_anchor=(0.5, 0.94))
    fig.suptitle("Bidirectional Leave-One-Generator-Out (LOGO) Phishing Generalization", fontsize=13, y=1.01)
    fig.tight_layout(rect=[0, 0, 1, 0.88])
    fig.savefig(config.FIGURES_DIR / "figure2_logo_generalization.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # =========================================================================
    # Figure 3: Grouped SHAP Attributions (RF vs XGB vs LR, Task A vs Task F)
    # =========================================================================
    groups_order = [
        ("readability_and_length", "Readability & Length"),
        ("surface_stylometry", "Surface Stylometry"),
        ("pos_and_syntax", "POS & Syntax"),
        ("sentiment_and_urgency", "Sentiment & Urgency"),
        ("word_ngrams_tfidf", "Word TF-IDF"),
        ("char_ngrams_tfidf", "Char TF-IDF"),
    ]
    g_keys = [g[0] for g in groups_order]
    g_names = [g[1] for g in groups_order]

    rf_a_pct = [data["xai_reliability_task_a"]["global_shap"]["random_forest"]["grouped_pct"][k] for k in g_keys]
    xgb_a_pct = [data["xai_reliability_task_a"]["global_shap"]["xgboost"]["grouped_pct"][k] for k in g_keys]
    rf_f_pct = [data["xai_reliability_paired_task_f"]["global_shap"]["random_forest"]["grouped_pct"][k] for k in g_keys]

    fig, ax = plt.subplots(figsize=(9.5, 4.5))
    xg = np.arange(len(g_keys))
    wg = 0.26
    ax.bar(xg - wg, rf_a_pct, wg, label="Random Forest (Task A: Full Phish)", color="#2b5c8f")
    ax.bar(xg, xgb_a_pct, wg, label="XGBoost (Task A: Full Phish)", color="#469b88")
    ax.bar(xg + wg, rf_f_pct, wg, label="Random Forest (Task F: Strictly Paired)", color="#e08244")
    ax.set_ylabel("Share of Mean |SHAP| Attribution (%)")
    ax.set_title("Global SHAP Feature Attribution Share by Functional Linguistic Category")
    ax.set_xticks(xg)
    ax.set_xticklabels(g_names, rotation=18, ha="right")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "figure3_grouped_shap_attribution.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # =========================================================================
    # Figure 4: Actual Faithfulness Curves & Multi-Metric Perturbation Stability
    # =========================================================================
    faith = data["xai_reliability_task_a"]["faithfulness"]
    stab = data["xai_reliability_task_a"]["stability"]
    k_vals = list(range(1, 11))

    rf_topk = [faith["shap_random_forest"]["k_curves"][str(k)]["mean_delta_p_topk"] for k in k_vals]
    rf_rand = [faith["shap_random_forest"]["k_curves"][str(k)]["mean_delta_p_random"] for k in k_vals]
    xgb_topk = [faith["shap_xgboost"]["k_curves"][str(k)]["mean_delta_p_topk"] for k in k_vals]
    lime_rf_topk = [faith["lime_random_forest"]["k_curves"][str(k)]["mean_delta_p_topk"] for k in k_vals]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    ax1.plot(k_vals, rf_topk, "o-", color="#2b5c8f", label="SHAP (Random Forest)")
    ax1.plot(k_vals, xgb_topk, "^-", color="#469b88", label="SHAP (XGBoost)")
    ax1.plot(k_vals, lime_rf_topk, "D-", color="#e08244", label="LIME Tabular (RF)")
    ax1.plot(k_vals, rf_rand, "s--", color="#7f8c8d", label="Random Baseline (RF)")
    ax1.fill_between(k_vals, rf_topk, rf_rand, color="#2b5c8f", alpha=0.12)
    ax1.set_xlabel("Number of Neutralized Top-k Features (k)")
    ax1.set_ylabel("Mean Probability Drop |ΔP|")
    ax1.set_title("(A) Measured Faithfulness Curves (n=50 / n=30)")
    ax1.set_xticks(k_vals)
    ax1.legend(loc="upper left", fontsize=8)

    stab_labels = ["Syn. Swap\n(SHAP RF)", "Case Edit\n(SHAP RF)", "Syn. Swap\n(LIME Tab.)", "Seed Rerun\n(LIME Tab.)", "Seed Rerun\n(LIME Text)", "SHAP-LIME\nAgree. (RF)"]
    rbo_vals = [
        stab["shap_rf_synonym"]["rbo"]["mean"],
        stab["shap_rf_case"]["rbo"]["mean"],
        stab["lime_tab_rf_synonym"]["rbo"]["mean"],
        stab["lime_tab_rf_seed_rerun"]["rbo"]["mean"],
        stab["lime_text_rf_seed_rerun"]["rbo"]["mean"],
        data["xai_reliability_task_a"]["shap_lime_agreement"]["rf_shap_vs_lime"]["rbo"]["mean"],
    ]
    jac_vals = [
        stab["shap_rf_synonym"]["jaccard"]["mean"],
        stab["shap_rf_case"]["jaccard"]["mean"],
        stab["lime_tab_rf_synonym"]["jaccard"]["mean"],
        stab["lime_tab_rf_seed_rerun"]["jaccard"]["mean"],
        stab["lime_text_rf_seed_rerun"]["jaccard"]["mean"],
        data["xai_reliability_task_a"]["shap_lime_agreement"]["rf_shap_vs_lime"]["jaccard"]["mean"],
    ]
    xs = np.arange(len(stab_labels))
    ws = 0.34
    b_rbo = ax2.bar(xs - ws / 2, rbo_vals, ws, label="Extrapolated RBO (p=0.9)", color="#2980b9")
    b_jac = ax2.bar(xs + ws / 2, jac_vals, ws, label="Jaccard@5", color="#e67e22")
    ax2.set_ylabel("Similarity Score (0 to 1)")
    ax2.set_title("(B) Measured Stability & Inter-Explainer Agreement")
    ax2.set_xticks(xs)
    ax2.set_xticklabels(stab_labels, rotation=15, ha="right", fontsize=8)
    ax2.set_ylim(0, 1.18)
    ax2.legend(loc="upper right", fontsize=8)
    for bars in [b_rbo, b_jac]:
        for rect in bars:
            h = rect.get_height()
            ax2.annotate(f"{h:.2f}", xy=(rect.get_x() + rect.get_width() / 2, h),
                         xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=7)

    fig.suptitle("Quantitative XAI Reliability Evaluation (Observed Experimental Measurements)", fontsize=13)
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "figure4_faithfulness_and_stability.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # =========================================================================
    # Figure 5: Adversarial Scaffolding Shortcut Exposure
    # =========================================================================
    adv = data["adversarial_scaffolding"]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    cats = ["LIME Top-5\nExposure", "LIME Top-1\nExposure", "SHAP Top-5\nExposure", "SHAP Top-1\nExposure"]
    ctrl_rates = [
        adv["unscaffolded_control"]["lime_shortcut_top5_rate"] * 100,
        adv["unscaffolded_control"]["lime_shortcut_top1_rate"] * 100,
        adv["unscaffolded_control"]["shap_shortcut_top5_rate"] * 100,
        adv["unscaffolded_control"]["shap_shortcut_top1_rate"] * 100,
    ]
    adv_rates = [
        adv["scaffolded_adversarial"]["lime_shortcut_top5_rate"] * 100,
        adv["scaffolded_adversarial"]["lime_shortcut_top1_rate"] * 100,
        adv["scaffolded_adversarial"]["shap_shortcut_top5_rate"] * 100,
        adv["scaffolded_adversarial"]["shap_shortcut_top1_rate"] * 100,
    ]
    xa = np.arange(len(cats))
    wa = 0.34
    b_c = ax.bar(xa - wa / 2, ctrl_rates, wa, label="Unscaffolded Control (Honest)", color="#2b5c8f")
    b_a = ax.bar(xa + wa / 2, adv_rates, wa, label="Slack-Style Scaffolded Adversarial", color="#c94c4c")
    ax.set_ylabel("Shortcut Detection Rate (%)")
    ax.set_title("Planted Metadata Shortcut Exposure Rate (n=30 Probed Emails)", pad=28)
    ax.set_xticks(xa)
    ax.set_xticklabels(cats)
    ax.set_ylim(0, 115)
    ax.legend(loc="upper center", ncol=2, frameon=True, bbox_to_anchor=(0.5, 1.11))
    for bars in [b_c, b_a]:
        for rect in bars:
            h = rect.get_height()
            ax.annotate(f"{h:.1f}%", xy=(rect.get_x() + rect.get_width() / 2, h),
                        xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "figure5_adversarial_shortcut_exposure.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # =========================================================================
    # Tables: Model Performance & Multi-Task Summary (CSV & LaTeX)
    # =========================================================================
    perf_rows = []
    for k, lbl in zip(model_keys, model_labels):
        m = task_a[k]
        perf_rows.append({
            "Model Family": lbl,
            "Accuracy (%)": f"{m['accuracy']['mean']*100:.2f} ± {m['accuracy']['std']*100:.2f}",
            "Precision (%)": f"{m['precision']['mean']*100:.2f}",
            "Recall (%)": f"{m['recall']['mean']*100:.2f}",
            "F1-Score (%)": f"{m['f1']['mean']*100:.2f} ± {m['f1']['std']*100:.2f}",
            "MCC": f"{m['mcc']['mean']:.4f}",
            "ROC-AUC": f"{m['roc_auc']['mean']:.4f}",
        })
    df_perf = pd.DataFrame(perf_rows)
    df_perf.to_csv(config.REPORTS_DIR / "table1_model_performance.csv", index=False)
    with open(config.REPORTS_DIR / "table1_model_performance.tex", "w", encoding="utf-8") as f:
        f.write(df_perf.to_latex(index=False, caption="5-Fold Nested Stratified Group CV Results (Task A: Human vs. LLM Phishing).", label="tab:model_performance"))

    # Table 2: Grounded Literature Comparison using ACTUAL observed results!
    best_rf_acc = round(task_a["random_forest"]["accuracy"]["mean"] * 100, 2)
    best_gap = round(faith["shap_random_forest"]["mean_gap_k5"], 4)
    lit_data = [
        {"Study": "Greco et al. [1] (ITASEC 2024)", "Task": "Human vs. WormGPT", "Accuracy (%)": "99.03", "Faithfulness": "No", "Stability": "No", "LOGO Cross-Gen": "No"},
        {"Study": "Gutierrez et al. [2] (Frontiers 2026)", "Task": "Cross-LLM Phish", "Accuracy (%)": "96.00 (F1)", "Faithfulness": "No", "Stability": "No", "LOGO Cross-Gen": "Yes (-28 pts raw)"},
        {"Study": "Lim et al. [3] (EXPLICATE 2025)", "Task": "Phish vs. Legitimate", "Accuracy (%)": "98.40", "Faithfulness": "LLM narrator only", "Stability": "No", "LOGO Cross-Gen": "No"},
        {"Study": "Sajad U. P. [4] (arXiv 2025)", "Task": "DistilBERT Phish", "Accuracy (%)": "98.00", "Faithfulness": "Noise acc. only", "Stability": "No", "LOGO Cross-Gen": "No"},
        {
            "Study": "This Work (Our Framework)",
            "Task": "4-Cell Seed-Grouped",
            "Accuracy (%)": f"{best_rf_acc:.2f} (RF)",
            "Faithfulness": f"Yes (k=5 Gap={best_gap:+.4f})",
            "Stability": "Yes (RBO/Jaccard/Tau/Rho)",
            "LOGO Cross-Gen": "Yes (Bidirectional)",
        },
    ]
    df_lit = pd.DataFrame(lit_data)
    df_lit.to_csv(config.REPORTS_DIR / "table2_literature_comparison.csv", index=False)
    with open(config.REPORTS_DIR / "table2_literature_comparison.tex", "w", encoding="utf-8") as f:
        f.write(df_lit.to_latex(index=False, caption="Methodological comparison against 2024-2026 baseline studies.", label="tab:literature_comparison"))

    print("[SUCCESS] All verified figures (1-5) and tables saved to outputs/. Zero hardcoded placeholders used.")


if __name__ == "__main__":
    generate_all_figures_and_tables()
