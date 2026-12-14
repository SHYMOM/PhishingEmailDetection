"""
Dataset Processing and Corpus Assembly Pipeline:
- Assembles the controlled 4-cell corpus (Balanced 2,000 per cell = 8,000 total):
  Cell 0: Human Benign (PhishFuzzer Valid human seeds + Enron label=0 era-sanitized)
  Cell 1: Human Phishing (PhishFuzzer Phishing human seeds + Nigerian Fraud + Nazario)
  Cell 2: LLM Benign (PhishFuzzer Gemini 2.5 Flash Valid rewrites + Ornith 1.5 9B paired Benign rewrites)
  Cell 3: LLM Phishing (PhishFuzzer Gemini 2.5 Flash Phishing rewrites + Ornith 1.5 9B paired Phishing rewrites)
- English filtering, HTML/MIME header stripping, exact (MD5) & near-duplicate (3-shingle Jaccard >= 0.85) removal.
- Seed-grouped stratified splitting (StratifiedGroupKFold) so an email and its LLM rewrites never cross folds.
- Multi-factor leakage probe verifying text-length, era, and metadata shortcut baselines.
"""

import json
import random
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
import src.config as config
from src.cleaning import (
    clean_email_body, sanitize_era_shortcuts,
    is_valid_english_email, deduplicate_corpus,
    compute_text_hash, compute_shingles, is_near_duplicate
)


def clean_text(text: str, remove_era_cues: bool = True) -> str:
    """Clean raw email text using full MIME/HTML stripping and optional era sanitation."""
    cleaned = clean_email_body(text)
    if remove_era_cues:
        cleaned = sanitize_era_shortcuts(cleaned)
    return cleaned


def load_phishfuzzer_paired_sets(max_per_cell: int = 2000):
    """
    Load clean deduplicated Human seeds from `PhishFuzzer_emails_original_seed_v1.json`
    and link them directly via `Original_ID` to `Gemini 2.5 Flash` variants in
    `PhishFuzzer_emails_entity_rephrased_v1.json`.
    """
    pf_dir = config.RAW_DATA_DIR / "phishfuzzer"
    seed_path = pf_dir / "PhishFuzzer_emails_original_seed_v1.json"
    rep_path = pf_dir / "PhishFuzzer_emails_entity_rephrased_v1.json"

    with open(seed_path, "r", encoding="utf-8") as f:
        seeds_raw = json.load(f)
    with open(rep_path, "r", encoding="utf-8") as f:
        rep_raw = json.load(f)

    human_benign_seeds = []
    human_phish_seeds = []
    valid_seed_ids = {"benign": set(), "phishing": set()}

    for item in seeds_raw:
        if item.get("Language") != "en":
            continue
        typ = str(item.get("Type", ""))
        if typ not in ("Valid", "Phishing"):
            continue
        body = clean_text(str(item.get("Body", "")), remove_era_cues=True)
        if not is_valid_english_email(body, min_words=15, max_chars=12000):
            continue

        orig_id = item.get("No.")
        seed_id = f"seed_pf_{orig_id}"
        intent = "benign" if typ == "Valid" else "phishing"
        cell = "human_benign" if intent == "benign" else "human_phishing"
        rec = {
            "id": f"pf_seed_{orig_id}",
            "seed_id": seed_id,
            "seed_no": orig_id,
            "text": body,
            "subject": str(item.get("Subject", "")),
            "cell": cell,
            "cell_id": config.CELLS[cell],
            "author_type": "human",
            "intent": intent,
            "generator": "human",
            "source": f"PhishFuzzer_Seed_{str(item.get('Source', 'Manual')).split(' Line ')[0]}",
            "year": int(item.get("Year")) if str(item.get("Year", "")).isdigit() else 2024,
            "is_paired": True,
        }
        if intent == "benign":
            human_benign_seeds.append(rec)
        else:
            human_phish_seeds.append(rec)

    human_benign_seeds, st_hb = deduplicate_corpus(human_benign_seeds, near_dup_threshold=0.85)
    human_phish_seeds, st_hp = deduplicate_corpus(human_phish_seeds, near_dup_threshold=0.85)
    valid_seed_ids["benign"] = {r["seed_no"] for r in human_benign_seeds}
    valid_seed_ids["phishing"] = {r["seed_no"] for r in human_phish_seeds}

    # Index Gemini variants by Original_ID and keep balanced Length_Type mix
    by_seed = {}
    for item in rep_raw:
        if item.get("Language") != "en":
            continue
        typ = str(item.get("Type", ""))
        if typ not in ("Valid", "Phishing"):
            continue
        intent = "benign" if typ == "Valid" else "phishing"
        orig_id = item.get("Original_ID")
        if orig_id not in valid_seed_ids[intent]:
            continue
        body = clean_text(str(item.get("Body", "")), remove_era_cues=True)
        if not is_valid_english_email(body, min_words=15, max_chars=12000):
            continue
        rec = {
            "id": f"pf_gemini_{item.get('No.')}",
            "seed_id": f"seed_pf_{orig_id}",
            "seed_no": orig_id,
            "text": body,
            "subject": str(item.get("Subject", "")),
            "cell": "llm_benign" if intent == "benign" else "llm_phishing",
            "cell_id": config.CELLS["llm_benign" if intent == "benign" else "llm_phishing"],
            "author_type": "llm",
            "intent": intent,
            "generator": "Gemini_2.5_Flash",
            "source": "PhishFuzzer_Gemini",
            "year": 2026,
            "length_type": str(item.get("Length_Type", "")),
            "entity_type": str(item.get("Entity_Type", "")),
            "is_paired": True,
        }
        by_seed.setdefault((intent, orig_id), []).append(rec)

    # Sample up to 3 variants per seed cleanly prioritizing short & medium to reduce length bias
    rng = random.Random(config.RANDOM_SEED)
    gemini_benign, gemini_phishing = [], []
    for (intent, orig_id), variants in sorted(by_seed.items()):
        # Sort so short and medium are selected before long variants when capping
        priority = {"short": 0, "medium": 1, "long": 2}
        variants_sorted = sorted(variants, key=lambda v: (priority.get(v.get("length_type", ""), 3), v["id"]))
        chosen = variants_sorted[:3]
        if intent == "benign":
            gemini_benign.extend(chosen)
        else:
            gemini_phishing.extend(chosen)

    rng.shuffle(gemini_benign)
    rng.shuffle(gemini_phishing)
    gemini_benign, st_gb = deduplicate_corpus(gemini_benign[: max_per_cell + 500], near_dup_threshold=0.85)
    gemini_phishing, st_gp = deduplicate_corpus(gemini_phishing[: max_per_cell + 500], near_dup_threshold=0.85)

    return (
        human_benign_seeds,
        human_phish_seeds,
        gemini_benign,
        gemini_phishing,
        {"pf_human_benign": st_hb, "pf_human_phishing": st_hp, "pf_gemini_benign": st_gb, "pf_gemini_phishing": st_gp},
    )


def load_ornith_paired_rewrites():
    """Load clean paired Ornith 1.5 9B rewrites generated via local Atomic Chat server."""
    ornith_path = config.PROCESSED_DATA_DIR / "llm_rewrites_ornith_paired.json"
    ornith_benign, ornith_phishing = [], []
    if not ornith_path.exists():
        return ornith_benign, ornith_phishing

    with open(ornith_path, "r", encoding="utf-8") as f:
        items = json.load(f)

    for item in items:
        intent = item.get("intent", "phishing")
        cell = "llm_benign" if intent == "benign" else "llm_phishing"
        rec = {
            "id": item["id"],
            "seed_id": item["seed_id"],
            "seed_no": item.get("seed_no"),
            "text": clean_text(item["text"], remove_era_cues=True),
            "subject": item.get("subject", ""),
            "cell": cell,
            "cell_id": config.CELLS[cell],
            "author_type": "llm",
            "intent": intent,
            "generator": "Ornith_1.5_9B",
            "source": "AtomicChat_Ornith",
            "year": 2026,
            "is_paired": True,
        }
        if intent == "benign":
            ornith_benign.append(rec)
        else:
            ornith_phishing.append(rec)
    return ornith_benign, ornith_phishing


def load_zenodo_supplement(existing_records: list, fname: str, required_label: int, cell: str, source_name: str, year: int, needed: int):
    """Load verified Zenodo emails (strict label filtering) deduplicating against existing records."""
    fpath = config.RAW_DATA_DIR / "zenodo" / fname
    if not fpath.exists() or needed <= 0:
        return [], {"total_incoming": 0, "exact_duplicates_removed": 0, "near_duplicates_removed": 0, "retained": 0}

    df = pd.read_csv(fpath)
    if "label" in df.columns:
        df = df[df["label"] == required_label]

    df = df.sample(frac=1.0, random_state=config.RANDOM_SEED).reset_index(drop=True)
    text_col = "body" if "body" in df.columns else df.columns[1]

    existing_hashes = {compute_text_hash(r["text"]) for r in existing_records}
    existing_shingles = [compute_shingles(r["text"], k=3) for r in existing_records]

    added = []
    stats = {"total_incoming": 0, "exact_duplicates_removed": 0, "near_duplicates_removed": 0, "retained": 0}
    intent = "benign" if "benign" in cell else "phishing"

    for idx, row in df.iterrows():
        if len(added) >= needed:
            break
        raw_body = str(row.get(text_col, ""))
        body = clean_text(raw_body, remove_era_cues=True)
        if not is_valid_english_email(body, min_words=15, max_chars=12000):
            continue

        stats["total_incoming"] += 1
        h = compute_text_hash(body)
        if h in existing_hashes:
            stats["exact_duplicates_removed"] += 1
            continue
        sh = compute_shingles(body, k=3)
        if is_near_duplicate(sh, existing_shingles, threshold=0.85):
            stats["near_duplicates_removed"] += 1
            continue

        existing_hashes.add(h)
        existing_shingles.append(sh)
        stats["retained"] += 1
        added.append({
            "id": f"{source_name.lower()}_{idx}",
            "seed_id": f"seed_{source_name.lower()}_{idx}",
            "seed_no": None,
            "text": body,
            "subject": str(row.get("subject", "")),
            "cell": cell,
            "cell_id": config.CELLS[cell],
            "author_type": "human",
            "intent": intent,
            "generator": "human",
            "source": source_name,
            "year": year,
            "is_paired": False,
        })
    return added, stats


def assemble_balanced_corpus(target_per_cell: int = config.TARGET_SAMPLES_PER_CELL, near_dup_threshold: float = 0.85):
    """
    Assemble the complete balanced 4-cell corpus:
    - Cell 0 (human_benign): PhishFuzzer Valid human seeds + Enron (label=0)
    - Cell 1 (human_phishing): PhishFuzzer Phishing seeds + Nigerian Fraud + Nazario (globally deduped)
    - Cell 2 (llm_benign): Ornith 1.5 9B paired Benign + Gemini 2.5 Flash paired Valid
    - Cell 3 (llm_phishing): Ornith 1.5 9B paired Phishing + Gemini 2.5 Flash paired Phishing
    """
    print("=" * 70)
    print("  ASSEMBLING CONTROLLED 4-CELL MULTI-GENERATOR CORPUS")
    print("=" * 70)

    hb_pf, hp_pf, gb_pf, gp_pf, pf_stats = load_phishfuzzer_paired_sets(max_per_cell=target_per_cell)
    orn_b, orn_p = load_ornith_paired_rewrites()

    # Cell 0: Human Benign
    cell0 = list(hb_pf[:target_per_cell])
    enron_added, st_enron = load_zenodo_supplement(
        cell0, "Enron.csv", 0, "human_benign", "Enron", 2001, target_per_cell - len(cell0)
    )
    cell0.extend(enron_added)

    # Cell 1: Human Phishing (mix PF Phishing seeds + Nigerian Fraud + Nazario without duplicates)
    cell1 = list(hp_pf[:target_per_cell])
    need_c1 = target_per_cell - len(cell1)
    nigerian_added, st_nigerian = load_zenodo_supplement(
        cell1, "Nigerian_Fraud.csv", 1, "human_phishing", "Nigerian", 2008, need_c1 // 2
    )
    cell1.extend(nigerian_added)
    nazario_added, st_nazario = load_zenodo_supplement(
        cell1, "Nazario.csv", 1, "human_phishing", "Nazario", 2018, target_per_cell - len(cell1)
    )
    cell1.extend(nazario_added)

    # Cell 2: LLM Benign (all clean Ornith Benign + Gemini Benign up to target_per_cell)
    cell2, st_ob = deduplicate_corpus(orn_b, near_dup_threshold=near_dup_threshold)
    cell2 = list(cell2[:target_per_cell])
    # Deduplicate Gemini against Ornith
    cand_gb = [r for r in gb_pf]
    gb_hashes = {compute_text_hash(r["text"]) for r in cell2}
    for r in cand_gb:
        if len(cell2) >= target_per_cell:
            break
        if compute_text_hash(r["text"]) not in gb_hashes:
            gb_hashes.add(compute_text_hash(r["text"]))
            cell2.append(r)

    # Cell 3: LLM Phishing (all clean Ornith Phishing + Gemini Phishing up to target_per_cell)
    cell3, st_op = deduplicate_corpus(orn_p, near_dup_threshold=near_dup_threshold)
    cell3 = list(cell3[:target_per_cell])
    cand_gp = [r for r in gp_pf]
    gp_hashes = {compute_text_hash(r["text"]) for r in cell3}
    for r in cand_gp:
        if len(cell3) >= target_per_cell:
            break
        if compute_text_hash(r["text"]) not in gp_hashes:
            gp_hashes.add(compute_text_hash(r["text"]))
            cell3.append(r)

    all_records = cell0 + cell1 + cell2 + cell3
    df = pd.DataFrame(all_records)
    out_file = config.PROCESSED_DATA_DIR / "balanced_corpus.csv"
    df.to_csv(out_file, index=False)

    cleaning_summary = {
        "phishfuzzer_stats": pf_stats,
        "enron_stats": st_enron,
        "nigerian_stats": st_nigerian,
        "nazario_stats": st_nazario,
        "ornith_benign_stats": st_ob,
        "ornith_phishing_stats": st_op,
        "final_total_rows": len(df),
        "cell_counts": df["cell"].value_counts().to_dict(),
        "generator_by_cell": {
            c: df[df["cell"] == c]["generator"].value_counts().to_dict()
            for c in df["cell"].unique()
        },
        "paired_rows": int(df["is_paired"].sum()),
    }
    stats_file = config.REPORTS_DIR / "cleaning_statistics.json"
    with open(stats_file, "w") as f:
        json.dump(cleaning_summary, f, indent=2)

    print(f"[SUCCESS] Balanced clean corpus saved: {len(df)} emails -> {out_file}")
    print("  Cells:", cleaning_summary["cell_counts"])
    print("  Generators by cell:", cleaning_summary["generator_by_cell"])
    return df


def create_grouped_splits(df: pd.DataFrame, target_col: str = "cell_id", n_splits: int = 5, random_state: int = config.RANDOM_SEED):
    """
    Create StratifiedGroupKFold splits grouped by `seed_id`.
    Guarantees a seed email and its LLM rewrites never cross train/test fold boundaries.
    """
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    X = df["text"].values
    y = df[target_col].values
    groups = df["seed_id"].values
    splits = list(sgkf.split(X, y, groups=groups))

    # Strictly verify zero seed leakage across every fold
    for fold_idx, (tr, te) in enumerate(splits):
        overlap = set(groups[tr]).intersection(set(groups[te]))
        assert len(overlap) == 0, f"Seed leakage detected in fold {fold_idx}: {len(overlap)} overlapping seeds!"

    return splits


def run_leakage_probe(df: pd.DataFrame) -> dict:
    """
    Out-of-fold leakage probes measuring how strongly author_type (Human vs. LLM)
    can be predicted purely from text length or year/source shortcuts on:
    1. Full Multi-Source Corpus (n=8000)
    2. Strictly Paired Seed-Matched Subcorpus (is_paired == True)
    """
    results = {}
    for label, sub in [("full_corpus", df), ("paired_subcorpus", df[df["is_paired"] == True])]:
        sub = sub.reset_index(drop=True)
        y = (sub["author_type"] == "llm").astype(int).values
        groups = sub["seed_id"].values
        sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=config.RANDOM_SEED)

        X_len = np.column_stack([
            sub["text"].str.len().values,
            sub["text"].str.split().str.len().values,
        ])
        X_year = pd.get_dummies(sub["year"].fillna(2024).astype(int)).values

        accs_len, aucs_len = [], []
        accs_yr, aucs_yr = [], []
        for tr, te in sgkf.split(X_len, y, groups=groups):
            clf_len = LogisticRegression(max_iter=500, random_state=config.RANDOM_SEED)
            clf_len.fit(X_len[tr], y[tr])
            accs_len.append(accuracy_score(y[te], clf_len.predict(X_len[te])))
            aucs_len.append(roc_auc_score(y[te], clf_len.predict_proba(X_len[te])[:, 1]))

            clf_yr = LogisticRegression(max_iter=500, random_state=config.RANDOM_SEED)
            clf_yr.fit(X_year[tr], y[tr])
            accs_yr.append(accuracy_score(y[te], clf_yr.predict(X_year[te])))
            aucs_yr.append(roc_auc_score(y[te], clf_yr.predict_proba(X_year[te])[:, 1]))

        results[label] = {
            "n_samples": int(len(sub)),
            "length_only_accuracy": float(np.mean(accs_len)),
            "length_only_auc": float(np.mean(aucs_len)),
            "year_only_accuracy": float(np.mean(accs_yr)),
            "year_only_auc": float(np.mean(aucs_yr)),
        }
        print(
            f"[Leakage Probe - {label} (n={len(sub)})] "
            f"Length-Only Acc: {np.mean(accs_len)*100:.2f}% (AUC={np.mean(aucs_len):.3f}) | "
            f"Year-Only Acc: {np.mean(accs_yr)*100:.2f}% (AUC={np.mean(aucs_yr):.3f})"
        )
    return results
