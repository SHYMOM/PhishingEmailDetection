# Can Analysts Trust Explanations of LLM-Generated Phishing Detectors? A Controlled Test of SHAP and LIME

Reproducible Python pipeline, pre-trained CPU model checkpoints, fixed 5-fold grouped splits, publication figures, and JSON/CSV/LaTeX benchmark reports auditing the **faithfulness, stability, cross-explainer agreement, and adversarial robustness** of **SHAP** and **LIME** on lightweight machine-learning detectors of LLM-generated phishing emails.

> **Classify an email right now?** Skip ahead to **[Classify an Email Right Now](#4-classify-an-email-right-now)** — all 20 pre-trained checkpoints (`LightGBM`, `XGBoost`, `Random Forest`, `Logistic Regression`, `Naive Bayes` across 4 tasks) are already saved in [`models/checkpoints/`](models/checkpoints/).

---

## 1. Benchmark Corpus & Anti-Leakage Design

To disentangle **authorship** (`Human` vs. `LLM`) from **malicious intent** (`Benign` vs. `Phishing`) without topic or temporal leakage, we built an **8,000-email balanced four-cell corpus** (`2,000` emails per cell) combining public human corpora, Gemini 2.5 Flash rewrites (`PhishFuzzer`), and locally synthesized **Ornith 1.5 9B** paired rewrites (Atomic Chat / OpenAI-compatible server, rejecting 60/460 drafts with disclaimers or high verbatim overlap).

| Cell (`intent × author`) | Total Rows | Data Sources & Generators |
| :--- | :---: | :--- |
| **`human_benign`** | `2,000` | PhishFuzzer human benign (`887`) + Enron non-spam (`1,113`) |
| **`human_phishing`** | `2,000` | PhishFuzzer human phishing (`893`) + Nazario (`554`) + Nigerian Fraud (`553`) |
| **`llm_benign`** | `2,000` | PhishFuzzer `Gemini 2.5 Flash` (`1,800`) + local `Ornith 1.5 9B` paired rewrites (`200`) |
| **`llm_phishing`** | `2,000` | PhishFuzzer `Gemini 2.5 Flash` (`1,800`) + local `Ornith 1.5 9B` paired rewrites (`200`) |
| **Total Balanced Corpus** | **`8,000`** | **5-Fold `StratifiedGroupKFold` grouped by `seed_id` (`5,780` strictly paired rows)** |

Every email is stripped of MIME headers/HTML, masked (`[URL]`, `[EMAIL]`, `[YEAR]`), deduplicated across sources (`178` exact + `269` near-duplicates removed in Nazario alone), and converted into **525 features**: `25` stylometric/readability/POS/VADER features + `300` word TF-IDF n-grams + `200` character TF-IDF n-grams.

### Using the Cleaned Dataset Directly

The cleaned, balanced corpus is included directly in [`data/processed/`](data/processed/) (`14.45 MB` total) alongside precomputed `25`-feature stylometry and the `400` paired Ornith 1.5 9B rewrites:

| File | Shape / Count | Description |
| :--- | :---: | :--- |
| [`data/processed/balanced_corpus.csv`](data/processed/balanced_corpus.csv) | `(8000, 15)` | Cleaned & masked 4-cell corpus (`id`, `seed_id`, `seed_no`, `text`, `subject`, `cell`, `cell_id`, `author_type`, `intent`, `generator`, `source`, `year`, `is_paired`, `length_type`, `entity_type`) |
| [`data/processed/stylo_features.npy`](data/processed/stylo_features.npy) | `(8000, 25)` | Precomputed numeric stylometric, readability, POS, and VADER feature matrix |
| [`data/processed/llm_rewrites_ornith_paired.json`](data/processed/llm_rewrites_ornith_paired.json) | `400` records | Clean paired local **Ornith 1.5 9B** rewrites (`200` benign + `200` phishing) |

```python
import numpy as np
import pandas as pd

df = pd.read_csv("data/processed/balanced_corpus.csv")
X_stylo = np.load("data/processed/stylo_features.npy")
print(df["cell"].value_counts())  # 2,000 emails per cell
```

---

## 2. Visual Results Showcase

### 2.1 Detector Performance Across Model Families & Tasks (Seed = 42, 5-Fold Group CV)

![5-Fold Stratified Group CV Performance Across Model Families](outputs/figures/figure1_classifier_performance.png)

#### Task A: Human Phishing vs. LLM Phishing (`n = 4,000`)

| Model Family | Accuracy (%) | Precision (%) | Recall (%) | F1-Score (%) | MCC | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | **`96.72 ± 1.02`** | `97.31` | **`96.10`** | **`96.70 ± 1.04`** | **`0.9346`** | `0.9933` |
| **LightGBM** | `96.18 ± 0.47` | `98.53` | `93.75` | `96.08 ± 0.50` | `0.9247` | **`0.9942`** |
| **XGBoost** | `96.13 ± 0.54` | `98.12` | `94.05` | `96.04 ± 0.57` | `0.9233` | `0.9936` |
| **Random Forest** | `95.38 ± 0.63` | **`99.08`** | `91.60` | `95.19 ± 0.70` | `0.9102` | `0.9905` |
| **Naive Bayes** | `91.70 ± 1.15` | `92.59` | `90.65` | `91.60 ± 1.23` | `0.8343` | `0.9714` |

#### Cross-Task Accuracy & Macro-F1 Summary (`Tasks A–F`)

| Task | Scope | Logistic Reg. (Acc / F1) | XGBoost (Acc / F1) | LightGBM (Acc / F1) | Random Forest (Acc / F1) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Task A** | Phishing Authorship (`n=4,000`) | **`96.72%`** / `96.70%` | `96.13%` / `96.04%` | `96.18%` / `96.08%` | `95.38%` / `95.19%` |
| **Task B** | Benign Authorship (`n=4,000`) | `93.15%` / `93.15%` | **`95.15%`** / `95.08%` | `95.10%` / `95.03%` | `93.90%` / `93.67%` |
| **Task C** | Pooled Authorship (`n=8,000`) | `94.64%` / `94.63%` | **`95.67%`** / `95.58%` | `95.63%` / `95.53%` | `94.34%` / `94.10%` |
| **Task D** | Intent: Benign vs. Phish (`n=8,000`) | `95.44%` / `95.45%` | `96.60%` / `96.61%` | **`96.88%`** / `96.89%` | `95.30%` / `95.31%` |
| **Task E** | 4-Class Cell Prediction (`n=8,000`) | `90.75%` / `90.75%` | `93.04%` / `93.02%` | **`93.51%`** / `93.50%` | `90.66%` / `90.62%` |
| **Task F** | Strictly Seed-Paired (`n=5,780`) | `92.82%` / `94.82%` | `94.13%` / `95.70%` | **`94.33%`** / `95.85%` | `92.51%` / `94.48%` |

---

### 2.2 Bidirectional Leave-One-Generator-Out (LOGO) Transfer to Unseen LLMs

![Bidirectional Leave-One-Generator-Out (LOGO) Phishing Generalization](outputs/figures/figure2_logo_generalization.png)

When trained on `Gemini 2.5 Flash` phishing emails and tested blind on unseen `Ornith 1.5 9B` phishing (`n_test_eval = 306`, `n_target_cal = 76`), default `th = 0.50` F1 collapses (`0.1695–0.3385`) even though `ROC-AUC` remains `0.78–0.83`; target-threshold recalibration lifts Random Forest F1 from **`0.2796` to `0.7568` (`+0.4772`)**. In the reverse direction (`Ornith → Gemini`, `n_test_eval = 2,260`), raw F1 immediately reaches **`0.8402–0.8629`** (`ROC-AUC = 0.91–0.95`).

---

### 2.3 What Drives Predictions? Global SHAP Attribution by Linguistic Category

![Global SHAP Feature Attribution Share by Functional Linguistic Category](outputs/figures/figure3_grouped_shap_attribution.png)

- **Lexical/character patterns dominate**, accounting for **`82.55%`** of Random Forest mean `|SHAP|` (`35.43%` word + `47.12%` char TF-IDF) and **`68.93%`** for XGBoost (`31.28%` word + `37.65%` char) on Task A.
- When topic/sender priors are stripped out in **strictly seed-paired emails (Task F)**, **readability & length cues double** in Random Forest from **`8.76%` → `17.51%`**, showing detectors fall back on structural/stylometric rhythm once shared content is held constant.

---

### 2.4 Quantitative XAI Audit: Faithfulness, Stability & Explainer Agreement

![Quantitative XAI Reliability Evaluation](outputs/figures/figure4_faithfulness_and_stability.png)

| Audit Dimension | Key Observed Measurements | Takeaway |
| :--- | :--- | :--- |
| **Deletion Faithfulness (`k=5` Gap vs. Random)** | LightGBM TreeSHAP **`+0.2824`** · XGBoost PermSHAP **`+0.2730`** · LR LinearSHAP **`+0.2001`** · RF TreeSHAP `+0.0912` · RF Tabular LIME `+0.0846` · **LR Tabular LIME `-0.0043`** | Exact SHAP variants reliably drop predicted confidence when top features are neutralized; LIME on Logistic Regression performs worse than random deletion. |
| **Perturbation Stability (`RBO` / `Jaccard@5`)** | RF TreeSHAP: `0.8786` / `0.8286` (synonym), `0.7540` / `0.7019` (casing) · **Text LIME**: `0.5788` / `0.4104` (seed rerun), **`0.3522` / `0.2480`** (casing) · Tabular LIME `500 vs 2000` samples: **`0.2171` / `0.1194`** | TreeSHAP stays stable across meaning-preserving rewrites, whereas Text LIME shifts rankings simply by rerunning a seed or changing letter case. |
| **SHAP vs. LIME Agreement (`RBO` / `Jaccard@5` / `tau`)** | Random Forest: `0.3920` / `0.3000` / `-0.1849` · XGBoost: `0.3685` / `0.2141` / `-0.1409` · **Logistic Regression**: **`0.0342` / `0.0222` / `-0.6754`** | Analysts shown SHAP vs. LIME on the exact same flagged email frequently receive contradictory feature lists. |

---

### 2.5 Adversarial Shortcut Concealment (Slack et al. Scaffolding Trap)

![Planted Metadata Shortcut Exposure Rate](outputs/figures/figure5_adversarial_shortcut_exposure.png)

Using a controlled `Slack et al.` scaffolding detector (`1.000` shortcut decision fidelity on in-manifold probes, `0.005` real OOD false-positive rate), a biased classifier that decides solely via `planted_metadata_shortcut` fooled perturbation explainers into hiding the shortcut:

| Audit Regime (`n = 30` Probed Emails) | LIME Top-5 Exposure | LIME Top-1 Exposure | KernelSHAP Top-5 Exposure | KernelSHAP Top-1 Exposure |
| :--- | :---: | :---: | :---: | :---: |
| **Unscaffolded Control (Honest Classifier)** | `100.0%` | `100.0%` | `96.7%` | `70.0%` |
| **Slack-Style Scaffolded Adversarial Detector** | **`0.0%`** | **`0.0%`** | **`13.3%`** | **`6.7%`** |

---

## 3. Comparison with Related Literature

| Study | Task | Accuracy (%) | Faithfulness Tested | Stability Tested | LOGO Cross-Generator |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Greco et al. (ITASEC 2024) | Human vs. WormGPT | `99.03` | No | No | No |
| Gutierrez et al. (Frontiers 2026) | Cross-LLM Phishing | `96.00` (F1) | No | No | Yes (`-28 pts` raw) |
| Lim et al. (EXPLICATE 2025) | Phish vs. Legitimate | `98.40` | LLM narrator only | No | No |
| Sajad U. P. (arXiv 2025) | DistilBERT Phish | `98.00` | Noise accuracy only | No | No |
| **This Work (Our Framework)** | **4-Cell Seed-Grouped (`n=8,000`)** | **`96.72` (LR) / `95.38` (RF)** | **Yes (`k=5` / `k=10` deletion)** | **Yes (`RBO`, `Jaccard@5`, `tau`, `rho`)** | **Yes (Bidirectional + Calibration)** |

*(Full table sources are available in [`outputs/reports/table1_model_performance.csv`](outputs/reports/table1_model_performance.csv), [`outputs/reports/table2_literature_comparison.csv`](outputs/reports/table2_literature_comparison.csv), and [`outputs/reports/experiment_results.json`](outputs/reports/experiment_results.json).)*

---

## 4. Classify an Email Right Now

All trained `.joblib` model pipelines and TF-IDF/stylometric bundles are already included in [`models/checkpoints/`](models/checkpoints/) with integrity hashes in [`models/checkpoints/model_manifest.json`](models/checkpoints/model_manifest.json).

### Step 1: Install Dependencies & Local NLTK Assets (First-Time Setup Only)

```powershell
# Windows PowerShell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python scripts/download_assets.py
```

```bash
# Linux / macOS
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_assets.py
```

### Step 2: Run Single-Email Prediction & Local SHAP Attribution

```powershell
# Windows PowerShell (inline email text using default Task A + LightGBM)
.\.venv\Scripts\python.exe scripts/predict_email.py `
  --task task_a_phishing_authorship `
  --model lightgbm `
  --text "Dear Customer, Your corporate mailbox will be suspended within 24 hours due to suspicious activity. Verify your password immediately at https://auth-portal.example/reset."
```

```powershell
# Windows PowerShell (read email directly from a saved .txt or .eml file)
.\.venv\Scripts\python.exe scripts/predict_email.py `
  --task task_a_phishing_authorship `
  --model lightgbm `
  --text "$(Get-Content path\to\email.txt -Raw)"
```

```bash
# Linux / macOS
python scripts/predict_email.py \
  --task task_a_phishing_authorship \
  --model lightgbm \
  --text "$(cat path/to/email.txt)"
```

### Supported `--task` and `--model` Options

| Flag | Available Values | Description |
| :--- | :--- | :--- |
| `--task` | `task_a_phishing_authorship` *(default)* | Separates `human_phishing` vs. `llm_phishing` |
| | `task_c_pooled_authorship` | Separates `human` vs. `llm` across both benign & phishing |
| | `task_d_intent_detection` | Separates `benign` vs. `phishing` intent |
| | `task_e_four_class_cell` | Predicts all 4 cells (`human_benign`, `human_phishing`, `llm_benign`, `llm_phishing`) |
| `--model` | `lightgbm` *(default)*, `random_forest`, `logistic_regression` | Returns predicted class, probabilities, and **top 8 local SHAP drivers** |
| | `xgboost`, `naive_bayes` | Returns predicted class and probabilities |
| `--text` | `"<raw email string>"` | Raw email text (HTML/headers stripped automatically before 525-feature extraction) |

**Example JSON Output (`scripts/predict_email.py`):**

```json
{
  "task": "task_a_phishing_authorship",
  "model": "lightgbm",
  "predicted_class": "human_phishing",
  "probabilities": {
    "human_phishing": 0.9389,
    "llm_phishing": 0.0611
  },
  "top_shap_drivers": [
    { "feature": "word_tfidf_https", "shap_value": 2.0659 },
    { "feature": "char_tfidf_ure", "shap_value": -1.18483 },
    { "feature": "avg_word_length", "shap_value": 0.99992 },
    { "feature": "char_tfidf_ th", "shap_value": -0.77231 },
    { "feature": "uppercase_ratio", "shap_value": 0.5508 },
    { "feature": "vader_compound", "shap_value": -0.48942 },
    { "feature": "char_tfidf_at ", "shap_value": 0.39713 },
    { "feature": "avg_sentence_length", "shap_value": 0.39593 }
  ]
}
```

---

## 5. Repository Structure

```text
PhishingEmailDetection/
├── src/
│   ├── config.py                      # Paths, global seed (42), hyperparameters
│   ├── cleaning.py                    # HTML/MIME stripping, English filter, [YEAR] & domain masking
│   ├── dataset.py                     # 4-cell assembly, Enron spam filtering, deduplication, leakage probes
│   ├── features.py                    # 25 stylometric/readability/POS/VADER + 500 TF-IDF features
│   ├── models.py                      # 5 classifiers, nested tuning, Nadeau-Bengio corrected t-test
│   ├── explainers.py                  # SHAP (Tree/Linear/Permutation/Kernel) & LIME wrappers
│   ├── evaluation.py                  # Deletion faithfulness & rank stability (rbo_ext, Jaccard, tau, rho)
│   └── adversarial.py                 # Slack et al. OOD scaffolding shortcut wrapper
├── scripts/
│   ├── download_assets.py             # Downloads NLTK corpora & Zenodo curated CSVs (Record 8339691)
│   ├── verify_environment.py          # Verifies installed packages and pipeline imports
│   ├── generate_rewrites_ollama.py    # Local Ornith 1.5 9B paired rewrite generator (Atomic Chat/Ollama)
│   ├── run_experiments.py             # Runs full CV (Tasks A-F), LOGO transfer, XAI audits, shortcut test
│   ├── generate_figures_and_tables.py # Generates 300-DPI figures & LaTeX/CSV metric tables
│   ├── train_and_save_models.py       # Trains & exports all `.joblib`/native checkpoints + manifest
│   └── predict_email.py               # CLI single-email inference + local SHAP attribution
├── models/
│   ├── checkpoints/                   # Pre-trained `.joblib` & native XGBoost/LightGBM bundles + manifest
│   └── prompts/                       # Generation prompt configuration
├── data/
│   ├── processed/                     # Cleaned 8,000-email corpus CSV, 25-feature `.npy`, & Ornith rewrites
│   └── splits/                        # Fixed 5-fold grouped cross-validation split files (`split_fold_0..4.json`)
├── outputs/
│   ├── figures/                       # Publication 300-DPI figures (`figure1..5_*.png`)
│   └── reports/                       # Experiment JSON/CSV/LaTeX results & cleaning logs
├── requirements.txt
└── .gitignore
```

---

## 6. Reproducing Full Research Experiments

Because the cleaned corpus (`data/processed/balanced_corpus.csv`) and precomputed stylometric matrix (`data/processed/stylo_features.npy`) are already included in this repository, you can re-run experiments and training directly without rebuilding from `data/raw/` (only needed if reconstructing from scratch, where raw files like `TREC_05.csv` exceed GitHub's `100 MB` limit):

1. **Verify Environment & Fetch Optional Raw Assets:**
   ```powershell
   .\.venv\Scripts\python.exe scripts/download_assets.py   # NLTK corpora + Zenodo CSVs (optional if using data/processed/)
   .\.venv\Scripts\python.exe scripts/verify_environment.py
   ```
   *(Optional)* Clone [PhishFuzzer](https://github.com/tothrichard/PhishFuzzer) data files into `data/raw/phishfuzzer/` only if rebuilding `balanced_corpus.csv` from raw sources.

2. **(Optional) Regenerate Local LLM Rewrites with Ornith 1.5 9B:**
   Start your local OpenAI-compatible server (Atomic Chat / Ollama on port `3240`) with `Ornith-1.5-9B`, then run:
   ```powershell
   .\.venv\Scripts\python.exe scripts/generate_rewrites_ollama.py
   ```

3. **Run All Quantitative Experiments (~15 min on CPU):**
   ```powershell
   .\.venv\Scripts\python.exe scripts/run_experiments.py
   ```
   Writes [`outputs/reports/experiment_results.json`](outputs/reports/experiment_results.json) and [`outputs/reports/cleaning_statistics.json`](outputs/reports/cleaning_statistics.json).

4. **Regenerate Figures, Tables & Trained Model Checkpoints:**
   ```powershell
   .\.venv\Scripts\python.exe scripts/generate_figures_and_tables.py
   .\.venv\Scripts\python.exe scripts/train_and_save_models.py
   ```

---

## 7. Data Privacy, Licensing & Ethics

- **Excluded Raw Corpora (`data/raw/`)**: Uncleaned third-party corpora (`TREC_05.csv` at `123 MB`, `TREC_07.csv` at `100 MB`, unmasked Enron/PhishFuzzer dumps) are excluded via `.gitignore` due to GitHub file-size limits and upstream repository separation.
- **Included Research Artifacts & Academic Containment**: This repository publishes our cleaned, redacted benchmark (`data/processed/balanced_corpus.csv` with URLs/emails/years masked to `[URL]`, `[EMAIL]`, `[YEAR]`), 5-fold group splits (`data/splits/`), precomputed features (`data/processed/stylo_features.npy`), Ornith rewrites (`data/processed/llm_rewrites_ornith_paired.json`), aggregated reports (`outputs/reports/`), figures (`outputs/figures/`), and trained checkpoints (`models/checkpoints/`) strictly for defensive security research, benchmarking, and educational reproducibility.
