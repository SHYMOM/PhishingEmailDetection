"""
Configuration module for the Explainable Phishing Email Detection Research Framework.
All paths are strictly anchored inside the local repository directory.
"""

import os
from pathlib import Path

# Base Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
SPLITS_DIR = DATA_DIR / "splits"

MODELS_DIR = PROJECT_ROOT / "models"
NLTK_DATA_DIR = MODELS_DIR / "nltk_data"
CHECKPOINTS_DIR = MODELS_DIR / "checkpoints"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
REPORTS_DIR = OUTPUTS_DIR / "reports"
FIGURES_DIR = OUTPUTS_DIR / "figures"

# Ensure all subdirectories exist locally
for d in [
    RAW_DATA_DIR, PROCESSED_DATA_DIR, SPLITS_DIR,
    MODELS_DIR, NLTK_DATA_DIR, CHECKPOINTS_DIR,
    OUTPUTS_DIR, REPORTS_DIR, FIGURES_DIR
]:
    d.mkdir(parents=True, exist_ok=True)

# Point NLTK to our local directory
os.environ["NLTK_DATA"] = str(NLTK_DATA_DIR)

# Research Matrix Configuration
CELLS = {
    "human_benign": 0,
    "human_phishing": 1,
    "llm_benign": 2,
    "llm_phishing": 3
}

GENERATORS = ["Gemini_2.5_Flash", "Ornith_1.5_9B"]
PAIRED_GENERATORS = ["Gemini_2.5_Flash", "Ornith_1.5_9B"]
EXTERNAL_STRESS_GENERATORS = []

# Atomic Chat / Local LLM Configuration (auto-detects active port if restarted)
ATOMIC_CHAT_CONFIG = {
    "host": "127.0.0.1",
    "port": 3054,
    "model_id": "AtomicChat/Ornith-1.5-9B-AD-Q5_K-Q4_K",
    "quantization": "Q5_K_M / Q4_K (AD-Q5_K-Q4_K GGUF)",
    "secret": "JustAskNow",
    "temperature": 0.7,
    "max_tokens": 384,
    "enable_thinking": False
}

SCENARIOS = [
    "credential_harvesting",
    "urgent_wire_transfer",
    "fake_mfa_reset",
    "ceo_fraud"
]

# Random Seed for Reproducibility
RANDOM_SEED = 42

# Target samples per cell (downsampled for balance)
TARGET_SAMPLES_PER_CELL = 2000

# Model configurations
CLASSIFIERS = ["naive_bayes", "logistic_regression", "random_forest", "xgboost", "lightgbm"]
CV_FOLDS = 5
NESTED_INNER_FOLDS = 3
