"""
Reliability Evaluation Module for Explainable AI (XAI):
1. Faithfulness Curves across k = 1..10 (Top-k neutralization vs. Random-k neutralization probability drop)
2. Stability Metrics (RBO, Jaccard, Kendall's Tau, Spearman's Rho) under:
   - Real NLP Text Perturbations (WordNet synonyms, casing toggle, punctuation normalization)
   - LIME Rerun Stochasticity (varying random seeds & perturbation sample sizes)
3. SHAP-LIME Inter-Explainer Disagreement
"""

import re
import random
import numpy as np
from scipy.stats import kendalltau, spearmanr
import nltk
from nltk.corpus import wordnet
import rbo
import src.config as config

if str(config.NLTK_DATA_DIR) not in nltk.data.path:
    nltk.data.path.insert(0, str(config.NLTK_DATA_DIR))


def compute_faithfulness_curve(
    model,
    x_instance: np.ndarray,
    feature_importances: np.ndarray,
    background_baseline: np.ndarray = None,
    k_values=None,
    n_random_trials: int = 10,
    seed: int = 42
) -> dict:
    """
    Measure explanation faithfulness across multiple k values (default 1..10):
    Replaces top-k attributed features with background mean (or 0.0 if absent) and measures
    the absolute drop in positive-class probability vs. neutralizing k randomly selected features.
    """
    if k_values is None:
        k_values = list(range(1, 11))

    rng = random.Random(seed)
    orig_prob = float(model.predict_proba(x_instance.reshape(1, -1))[0, 1])
    baseline_vec = background_baseline if background_baseline is not None else np.zeros_like(x_instance)
    ordered_indices = np.argsort(np.abs(feature_importances))[::-1]
    n_features = len(x_instance)

    curve = {}
    for k in k_values:
        topk_idx = ordered_indices[:k]
        x_topk = x_instance.copy()
        x_topk[topk_idx] = baseline_vec[topk_idx]
        topk_prob = float(model.predict_proba(x_topk.reshape(1, -1))[0, 1])
        dp_topk = abs(orig_prob - topk_prob)

        rand_drops = []
        for _ in range(n_random_trials):
            rand_idx = rng.sample(range(n_features), k)
            x_rand = x_instance.copy()
            x_rand[rand_idx] = baseline_vec[rand_idx]
            rand_prob = float(model.predict_proba(x_rand.reshape(1, -1))[0, 1])
            rand_drops.append(abs(orig_prob - rand_prob))

        dp_rand = float(np.mean(rand_drops))
        curve[int(k)] = {
            "delta_p_topk": float(dp_topk),
            "delta_p_random": float(dp_rand),
            "faithfulness_gap": float(dp_topk - dp_rand),
        }

    return curve


def compute_rank_metrics(ranked_list_a: list, ranked_list_b: list, k: int = 5, p: float = 0.9) -> dict:
    """
    Compute four complementary rank/set similarity metrics between two ranked feature lists:
    - RBO (Rank-Biased Overlap, p=0.9)
    - Jaccard similarity on top-k sets
    - Kendall's Tau (computed on union rank ordering or shared top items)
    - Spearman's Rho (computed on union rank ordering)
    """
    list_a = ranked_list_a[:k]
    list_b = ranked_list_b[:k]
    set_a = set(list_a)
    set_b = set(list_b)
    union = list(dict.fromkeys(list_a + list_b))
    jaccard = len(set_a.intersection(set_b)) / len(set_a.union(set_b)) if set_a.union(set_b) else 1.0

    try:
        rbo_score = float(rbo.RankingSimilarity(list_a, list_b).rbo_ext(p=p))
    except Exception:
        rbo_score = jaccard

    # Full union rank correlation (unranked items assigned rank k+1 so non-overlap penalizes properly)
    if len(union) >= 2:
        rank_map_a = {item: idx + 1 for idx, item in enumerate(list_a)}
        rank_map_b = {item: idx + 1 for idx, item in enumerate(list_b)}
        vec_a = [rank_map_a.get(item, k + 1) for item in union]
        vec_b = [rank_map_b.get(item, k + 1) for item in union]
        kt, _ = kendalltau(vec_a, vec_b)
        sp, _ = spearmanr(vec_a, vec_b)
        kendall = float(kt) if not np.isnan(kt) else 0.0
        spearman = float(sp) if not np.isnan(sp) else 0.0
    else:
        kendall, spearman = 1.0, 1.0

    return {
        "jaccard": float(jaccard),
        "rbo": float(rbo_score),
        "kendall_tau": float(kendall),
        "spearman_rho": float(spearman),
    }


def perturb_text_synonyms(text: str, swap_prob: float = 0.15, seed: int = 42) -> str:
    """Perturb email body by substituting content words with single-word WordNet synonyms."""
    rng = random.Random(seed)
    words = text.split(" ")
    new_words = []

    for word in words:
        clean_w = re.sub(r"[^a-zA-Z]", "", word)
        if rng.random() < swap_prob and len(clean_w) > 3 and clean_w.isalpha():
            synonyms = []
            for syn in wordnet.synsets(clean_w):
                for lemma in syn.lemmas():
                    name = lemma.name().replace("_", " ")
                    if name.lower() != clean_w.lower() and " " not in name and name.isalpha():
                        synonyms.append(name)
            if synonyms:
                replacement = rng.choice(synonyms)
                if clean_w[0].isupper():
                    replacement = replacement.capitalize()
                new_words.append(word.replace(clean_w, replacement, 1))
                continue
        new_words.append(word)

    return " ".join(new_words)


def perturb_text_surface(text: str, edit_type: str = "case_toggle") -> str:
    """Perform semantic-preserving surface edits (casing normalization or punctuation edits)."""
    if edit_type == "case_toggle":
        # Convert first sentence / greeting or shouty uppercase words subtly
        lines = text.splitlines()
        out = []
        for idx, line in enumerate(lines):
            if idx == 0 and len(line) > 5:
                out.append(line.lower() if sum(1 for c in line if c.isupper()) > 3 else line.title())
            else:
                out.append(line)
        return "\n".join(out)
    elif edit_type == "punct_normalize":
        text = re.sub(r"!+", ".", text)
        text = re.sub(r"\?+", "?", text)
        text = re.sub(r"\s+([.,;:])", r"\1", text)
        return text
    return text
