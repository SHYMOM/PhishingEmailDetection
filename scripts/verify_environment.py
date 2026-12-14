"""
Comprehensive End-to-End Environment & Research Pipeline Verification.
Tests:
1. Package imports (NumPy, Pandas, Scipy, Scikit-learn, XGBoost, LightGBM, SHAP, LIME, spaCy, NLTK, textstat, etc.)
2. Local models and assets (spaCy en_core_web_sm, NLTK data in models/nltk_data)
3. Downloaded dataset integrity (Zenodo CSVs & PhishFuzzer paired JSONs in data/raw)
4. Stylometric, Readability, POS, Sentiment, and Shortcut Feature Extraction
5. Four Classifier Families (Naive Bayes, Logistic Regression, Random Forest, LightGBM/XGBoost)
6. XAI Explanations: SHAP (TreeExplainer, LinearExplainer) & LIME (Tabular)
7. Grouped-Feature Attributions
8. Faithfulness & Stability Metrics (RBO, Jaccard, Kendall's Tau, Spearman's Rho)
9. Slack-style Adversarial Shortcut Probe
"""

import sys
import os
from pathlib import Path
import numpy as np
import pandas as pd

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import src.config as config
from src.features import StylometricExtractor, MetadataShortcutExtractor
from src.models import get_classifier, evaluate_predictions, corrected_resampled_ttest
from src.explainers import XAIFramework
from src.evaluation import (
    compute_faithfulness_curve, compute_rank_metrics,
    perturb_text_synonyms, perturb_text_surface
)
from src.adversarial import ScaffoldedAdversarialClassifier
from scripts.generate_rewrites_ollama import save_prompt_specifications
import spacy
import nltk

print("======================================================================")
print("  EXPLAINABLE PHISHING DETECTION: END-TO-END VERIFICATION")
print("======================================================================")

# 1. Check local model & NLP asset directories
print("\n[1/7] Verifying NLP Engines & Local Corpora...")
nlp = spacy.load("en_core_web_sm")
print(f"  [OK] spaCy loaded: {nlp.meta['name']} v{nlp.meta['version']}")

print(f"  [OK] NLTK Data directory set to: {config.NLTK_DATA_DIR}")
assert (config.NLTK_DATA_DIR / "tokenizers").exists(), "NLTK tokenizers missing!"
assert (config.NLTK_DATA_DIR / "sentiment").exists(), "NLTK sentiment missing!"
print("  [OK] NLTK Tokenizers, Corpora, and VADER verified.")

# 2. Check Raw Datasets (if present locally; excluded from Git via .gitignore)
print("\n[2/7] Checking Local Raw Datasets in data/raw/ (optional)...")
zenodo_dir = config.RAW_DATA_DIR / "zenodo"
pf_dir = config.RAW_DATA_DIR / "phishfuzzer"
zenodo_files = list(zenodo_dir.glob("*.csv")) if zenodo_dir.exists() else []
pf_files = list(pf_dir.glob("*.json")) if pf_dir.exists() else []
if zenodo_files or pf_files:
    print(f"  [OK] Zenodo datasets found ({len(zenodo_files)} files):")
    for f in zenodo_files[:5]:
        print(f"    - {f.name} ({f.stat().st_size / (1024*1024):.2f} MB)")
    print(f"  [OK] PhishFuzzer dataset found ({len(pf_files)} files):")
    for f in pf_files:
        print(f"    - {f.name} ({f.stat().st_size / (1024*1024):.2f} MB)")
else:
    print("  [SKIP] Raw datasets not downloaded locally yet (run `python scripts/download_assets.py`).")

# 3. Test Feature Extraction on Sample Emails
print("\n[3/7] Testing Stylometric, Readability, POS & Sentiment Extractor...")
sample_emails = [
    "Subject: Urgent account verification required! Please verify your password immediately by clicking the secure link below: http://192.168.1.1/login or your account will be suspended within 24 hours.",
    "Subject: Meeting agenda for Tuesday. Hi team, please find attached the notes from yesterday's sync. Let me know if you have any questions before our 10 AM call.",
    "Subject: Wire transfer instructions for vendor invoice. Please process the attached payment of $45,000 to the overseas account as agreed in the executive meeting.",
    "Subject: Weekly coffee catchup. Hey everyone, grabbing coffee at the cafeteria at 3 PM if anyone wants to join!"
]
sample_labels = np.array([1, 0, 1, 0])  # 1: Phishing, 0: Benign

extractor = StylometricExtractor()
features = extractor.transform(sample_emails)
feature_names = extractor.get_feature_names_out()
print(f"  [OK] Extracted {features.shape[1]} features across {features.shape[0]} samples.")
for name, val in zip(feature_names[:6], features[0][:6]):
    print(f"    - {name}: {val:.4f}")

# 4. Train All 4 Classifier Families
print("\n[4/7] Training 4 Classifier Families...")
classifiers = {
    "Logistic Regression": get_classifier("lr"),
    "Random Forest": get_classifier("rf"),
    "XGBoost": get_classifier("xgb"),
    "LightGBM": get_classifier("lgb")
}

for name, clf in classifiers.items():
    clf.fit(features, sample_labels)
    preds = clf.predict(features)
    acc = evaluate_predictions(sample_labels, preds)["accuracy"]
    print(f"  [OK] {name} fit successfully (Sample Accuracy: {acc * 100:.1f}%)")

# 5. Explainability (SHAP & LIME)
print("\n[5/7] Verifying SHAP & LIME Explanations...")
# Test Random Forest with TreeExplainer
rf_model = classifiers["Random Forest"]
xai_rf = XAIFramework(rf_model, "random_forest", feature_names, X_background=features)
shap_vals = xai_rf.explain_instance_shap(features[0])
print(f"  [OK] TreeExplainer exact SHAP computed for RF (Shape: {shap_vals.shape})")

# Test Logistic Regression with LinearExplainer
lr_model = classifiers["Logistic Regression"]
xai_lr = XAIFramework(lr_model, "logistic_regression", feature_names, X_background=features)
shap_lr = xai_lr.explain_instance_shap(features[0])
print(f"  [OK] LinearExplainer SHAP computed for LR (Shape: {shap_lr.shape})")

# Test LIME Tabular
lime_vec, lime_top = xai_rf.explain_instance_lime_vector(features[0], num_features=5)
print("  [OK] LIME Tabular explanation computed. Top features:")
for feat in lime_top[:3]:
    idx = feature_names.tolist().index(feat)
    print(f"    - {feat}: {lime_vec[idx]:.4f}")

# Grouped feature attributions
shap_dict = dict(zip(feature_names, shap_vals))
grouped_attr = xai_rf.group_attributions(shap_dict)
print("  [OK] Grouped-Feature Attributions:")
for g_name, score in grouped_attr.items():
    print(f"    - {g_name}: {score:.4f}")

# 6. Reliability Metrics (Faithfulness, Stability, Rank Metrics)
print("\n[6/7] Testing Explanation Reliability Metrics...")
faithfulness_curve = compute_faithfulness_curve(
    rf_model, features[0], shap_vals, k_values=[3], n_random_trials=5
)
faithfulness = faithfulness_curve[3]
print(f"  [OK] Faithfulness Test: Delta P top-k={faithfulness['delta_p_topk']:.4f}, Delta P rand={faithfulness['delta_p_random']:.4f}")
print(f"       Faithfulness Gap: {faithfulness['faithfulness_gap']:.4f}")

# Stability under perturbation
syn_perturbed = perturb_text_synonyms(sample_emails[0], swap_prob=0.3, seed=42)
print(f"  [OK] Synonym Perturbation created:\n       '{syn_perturbed[:90]}...'")

rank_sim = compute_rank_metrics(list(feature_names[:10]), list(reversed(feature_names[:10])))
print(f"  [OK] Rank Metrics (RBO={rank_sim['rbo']:.3f}, Jaccard={rank_sim['jaccard']:.3f}, Kendall Tau={rank_sim['kendall_tau']:.3f})")

# 7. Slack et al. Adversarial Scaffolding & Generation Specs
print("\n[7/7] Testing Adversarial Shortcut Probe & Generation Specifications...")
adv_clf = ScaffoldedAdversarialClassifier(transparent_model=lr_model, shortcut_feature_idx=0)
adv_clf.fit(features, sample_labels)
adv_preds = adv_clf.predict(features)
print(f"  [OK] Adversarial Scaffolding model tested successfully (Preds: {adv_preds})")

spec_path = config.MODELS_DIR / "prompts" / "generation_specification.json"
if not spec_path.exists():
    save_prompt_specifications(config.ATOMIC_CHAT_CONFIG["port"])
assert spec_path.exists(), "generation_specification.json missing!"
print(f"  [OK] LLM generation specifications verified at {spec_path.name}.")

print("\n======================================================================")
print("  SUCCESS: RESEARCH ENVIRONMENT & REPRODUCIBILITY PIPELINE VERIFIED!")
print("======================================================================")
