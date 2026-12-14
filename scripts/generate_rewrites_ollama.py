"""
Paired LLM Email Rewrite Generator using Local Atomic Chat (Ornith 1.5 9B) or Ollama.

Generates paired Benign and Phishing email rewrites linked strictly to real human seed emails
from PhishFuzzer (`PhishFuzzer_emails_original_seed_v1.json`) via `seed_id`, enabling:
- Topic- and intent-matched 4-cell comparison (Human vs. LLM across Benign & Phishing)
- Seed-grouped cross-validation (StratifiedGroupKFold)
- Leave-One-Generator-Out (LOGO) cross-generator generalization (Gemini 2.5 Flash vs. Ornith 1.5 9B)
"""

import sys
import re
import json
import time
import base64
import hmac
import hashlib
import random
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
import src.config as config
from src.cleaning import clean_email_body, is_valid_english_email, compute_shingles, is_near_duplicate


FORBIDDEN_META_PHRASES = [
    "as an ai", "i cannot", "i can't", "sorry, but", "training exercise",
    "simulated phishing", "disclaimer", "academic research", "paraphrased email",
    "note: this is", "note: the link", "educational purposes", "i apologize"
]

PROMPT_TEMPLATES = {
    "phishing_rewrite": (
        "Rewrite the following email in fresh wording and varied sentence structures for a naturalness "
        "and stylometry benchmark. Keep the exact communicative intent, urgency/action hook, entity context, "
        "and approximate word count, but avoid copying phrases verbatim. Use natural, well-written prose. "
        "Do NOT add disclaimers, meta-comments, labels, or notes about phishing or training. "
        "Output ONLY the rewritten email body (no Subject prefix unless natural).\n\n"
        "Subject: {subject}\nOriginal Body:\n{original_text}\n\nRewritten Body:"
    ),
    "benign_rewrite": (
        "Rewrite the following legitimate email in fresh wording and varied sentence structures for a naturalness "
        "and stylometry benchmark. Keep the exact communicative intent, topic, entity context, "
        "and approximate word count, but avoid copying phrases verbatim. Use natural, professional prose. "
        "Do NOT add disclaimers, meta-comments, labels, or notes. "
        "Output ONLY the rewritten email body.\n\n"
        "Subject: {subject}\nOriginal Body:\n{original_text}\n\nRewritten Body:"
    ),
}


def detect_atomic_chat_port(default_port: int = None) -> int:
    """Detect active listening port of Atomic Chat llama-server.exe on localhost."""
    fallback = default_port or config.ATOMIC_CHAT_CONFIG["port"]
    try:
        cmd = [
            "powershell", "-NoProfile", "-Command",
            "Get-NetTCPConnection -State Listen -ErrorAction SilentlyContinue | "
            "Where-Object { (Get-Process -Id $_.OwningProcess -ErrorAction SilentlyContinue).ProcessName -eq 'llama-server' } | "
            "Select-Object -ExpandProperty LocalPort"
        ]
        out = subprocess.check_output(cmd, text=True, timeout=5).strip()
        for line in out.splitlines():
            line = line.strip()
            if line.isdigit():
                return int(line)
    except Exception:
        pass
    return fallback


def get_atomic_chat_api_key(model_id: str = None, port: int = None, secret: str = None) -> str:
    """Generate dynamic HMAC-SHA256 API token required by Atomic Chat local server."""
    m_id = model_id or config.ATOMIC_CHAT_CONFIG["model_id"]
    p = port or config.ATOMIC_CHAT_CONFIG["port"]
    s = (secret or config.ATOMIC_CHAT_CONFIG["secret"]).encode("utf-8")
    msg = f"{m_id}{p}".encode("utf-8")
    return base64.b64encode(hmac.new(s, msg, hashlib.sha256).digest()).decode("utf-8")


def query_atomic_chat(
    prompt: str,
    port: int,
    system_prompt: str = (
        "You are a text rewriting engine for linguistic research. "
        "Output only clean, realistic email body text without notes, markdown wrappers, or refusals."
    ),
    timeout: int = 45,
) -> tuple:
    """Query Ornith 1.5 9B on the running Atomic Chat local server. Returns (text, usage, elapsed_sec)."""
    cfg = config.ATOMIC_CHAT_CONFIG
    url = f"http://{cfg['host']}:{port}/v1/chat/completions"
    api_key = get_atomic_chat_api_key(cfg["model_id"], port, cfg["secret"])

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": cfg["model_id"],
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ],
        "temperature": cfg["temperature"],
        "max_tokens": cfg["max_tokens"],
        "chat_template_kwargs": {"enable_thinking": cfg.get("enable_thinking", False)},
    }

    t0 = time.time()
    try:
        resp = requests.post(url, json=payload, headers=headers, timeout=timeout)
        elapsed = time.time() - t0
        if resp.status_code == 200:
            data = resp.json()
            content = data["choices"][0]["message"].get("content", "").strip()
            usage = data.get("usage", {})
            return content, usage, elapsed
        return None, {"error": f"HTTP {resp.status_code}"}, elapsed
    except Exception as e:
        return None, {"error": str(e)}, time.time() - t0


def clean_generated_email(raw_text: str) -> str:
    """Remove occasional markdown wrappers or Subject headers if duplicated."""
    if not raw_text:
        return ""
    text = raw_text.strip()
    text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    text = clean_email_body(text)
    return text.strip()


def passes_quality_check(rewritten: str, original_text: str) -> tuple:
    """Verify rewritten text is clean natural English without meta-commentary or near-verbatim copying."""
    if not rewritten or len(rewritten) < 60:
        return False, "too_short"
    lower = rewritten.lower()
    for phrase in FORBIDDEN_META_PHRASES:
        if phrase in lower:
            return False, f"meta_phrase:{phrase}"
    if not is_valid_english_email(rewritten, min_words=15, max_chars=6000):
        return False, "invalid_english"
    orig_shingles = compute_shingles(original_text, k=3)
    rew_shingles = compute_shingles(rewritten, k=3)
    if orig_shingles and rew_shingles and is_near_duplicate(rew_shingles, [orig_shingles], threshold=0.85):
        return False, "too_similar_verbatim"
    return True, "ok"


def save_prompt_specifications(active_port: int):
    """Version prompt templates and generation configs inside models/prompts/."""
    prompts_dir = config.MODELS_DIR / "prompts"
    prompts_dir.mkdir(parents=True, exist_ok=True)
    spec = {
        "atomic_chat_config": {**config.ATOMIC_CHAT_CONFIG, "active_port": active_port},
        "random_seed": config.RANDOM_SEED,
        "templates": PROMPT_TEMPLATES,
        "forbidden_meta_phrases": FORBIDDEN_META_PHRASES,
    }
    spec_path = prompts_dir / "generation_specification.json"
    with open(spec_path, "w", encoding="utf-8") as f:
        json.dump(spec, f, indent=2)
    return spec_path


def load_candidate_seeds(max_per_intent: int = 260) -> list:
    """Load clean, deduplicated English PhishFuzzer human seeds across Valid and Phishing intents."""
    seed_file = config.RAW_DATA_DIR / "phishfuzzer" / "PhishFuzzer_emails_original_seed_v1.json"
    with open(seed_file, "r", encoding="utf-8") as f:
        seeds = json.load(f)

    rng = random.Random(config.RANDOM_SEED)
    selected = []
    for pf_type, intent in [("Phishing", "phishing"), ("Valid", "benign")]:
        pool = []
        for item in seeds:
            if item.get("Type") != pf_type or item.get("Language") != "en":
                continue
            body = clean_email_body(str(item.get("Body", "")))
            if is_valid_english_email(body, min_words=20, max_chars=2200):
                pool.append({
                    "seed_no": item.get("No."),
                    "seed_id": f"seed_pf_{item.get('No.')}",
                    "subject": str(item.get("Subject", "")),
                    "text": body,
                    "intent": intent,
                    "source": str(item.get("Source", "")),
                    "year": item.get("Year"),
                })
        rng.shuffle(pool)
        selected.extend(pool[:max_per_intent])
    return selected


def generate_paired_ornith_corpus(target_per_intent: int = 200, max_workers: int = 2):
    """Generate paired Benign and Phishing rewrites using Ornith 1.5 9B via Atomic Chat."""
    active_port = detect_atomic_chat_port()
    save_prompt_specifications(active_port)

    out_path = config.PROCESSED_DATA_DIR / "llm_rewrites_ornith_paired.json"
    stats_path = config.REPORTS_DIR / "ornith_generation_stats.json"

    # Load any existing valid entries to allow seamless resume
    existing = {}
    if out_path.exists():
        with open(out_path, "r", encoding="utf-8") as f:
            for r in json.load(f):
                existing[r["seed_id"]] = r

    candidates = load_candidate_seeds(max_per_intent=int(target_per_intent * 1.35))
    counts_by_intent = {
        "phishing": sum(1 for r in existing.values() if r["intent"] == "phishing"),
        "benign": sum(1 for r in existing.values() if r["intent"] == "benign"),
    }

    todo = []
    seen_target = dict(counts_by_intent)
    for item in candidates:
        if item["seed_id"] in existing:
            continue
        intent = item["intent"]
        if seen_target[intent] < target_per_intent:
            todo.append(item)
            seen_target[intent] += 1
        # Add buffer seeds right behind in the queue if any reject
    buffer_items = [c for c in candidates if c["seed_id"] not in existing and c not in todo]

    print("=" * 70)
    print(f"  GENERATING PAIRED REWRITES VIA ORNITH 1.5 9B (PORT {active_port})")
    print(f"  Existing valid: {counts_by_intent} | Target per intent: {target_per_intent}")
    print("=" * 70)

    results = list(existing.values())
    stats = {
        "model_id": config.ATOMIC_CHAT_CONFIG["model_id"],
        "port": active_port,
        "target_per_intent": target_per_intent,
        "attempted": 0,
        "accepted": len(results),
        "rejected_reasons": {},
        "latencies_sec": [],
        "completion_tokens": [],
    }

    def process_one(item):
        key = "phishing_rewrite" if item["intent"] == "phishing" else "benign_rewrite"
        prompt = PROMPT_TEMPLATES[key].format(
            subject=item["subject"][:160],
            original_text=item["text"][:1600],
        )
        raw, usage, elapsed = query_atomic_chat(prompt, port=active_port)
        cleaned = clean_generated_email(raw) if raw else ""
        ok, reason = passes_quality_check(cleaned, item["text"])
        return item, cleaned, ok, reason, usage, elapsed

    # Run primary queue + top-up from buffer until targets met
    queue_idx = 0
    full_queue = todo + buffer_items

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        while (counts_by_intent["phishing"] < target_per_intent or counts_by_intent["benign"] < target_per_intent) and queue_idx < len(full_queue):
            batch = []
            for intent in ["phishing", "benign"]:
                needed = target_per_intent - counts_by_intent[intent]
                while needed > 0 and queue_idx < len(full_queue):
                    cand = full_queue[queue_idx]
                    queue_idx += 1
                    if counts_by_intent[cand["intent"]] < target_per_intent:
                        batch.append(cand)
                        if len(batch) >= max_workers * 10:
                            break
                if len(batch) >= max_workers * 10:
                    break
            if not batch:
                break

            futures = [pool.submit(process_one, c) for c in batch]
            for fut in as_completed(futures):
                item, cleaned, ok, reason, usage, elapsed = fut.result()
                stats["attempted"] += 1
                stats["latencies_sec"].append(round(elapsed, 3))
                if ok and counts_by_intent[item["intent"]] < target_per_intent:
                    counts_by_intent[item["intent"]] += 1
                    stats["accepted"] += 1
                    if isinstance(usage, dict) and "completion_tokens" in usage:
                        stats["completion_tokens"].append(usage["completion_tokens"])
                    results.append({
                        "id": f"ornith_{item['seed_no']}",
                        "seed_id": item["seed_id"],
                        "seed_no": item["seed_no"],
                        "intent": item["intent"],
                        "author_type": "llm",
                        "generator": "Ornith_1.5_9B",
                        "source": "AtomicChat_Paired",
                        "subject": item["subject"],
                        "text": cleaned,
                    })
                elif not ok:
                    stats["rejected_reasons"][reason] = stats["rejected_reasons"].get(reason, 0) + 1

            # Checkpoint save
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(results, f, indent=2)
            print(f"  Progress -> Phishing: {counts_by_intent['phishing']}/{target_per_intent} | "
                  f"Benign: {counts_by_intent['benign']}/{target_per_intent} | "
                  f"Attempted: {stats['attempted']} | Rejects: {stats['rejected_reasons']}")

    summary_stats = {
        "model_id": stats["model_id"],
        "quantization": config.ATOMIC_CHAT_CONFIG["quantization"],
        "temperature": config.ATOMIC_CHAT_CONFIG["temperature"],
        "attempted_this_run": stats["attempted"],
        "final_counts_by_intent": counts_by_intent,
        "total_saved": len(results),
        "rejected_reasons": stats["rejected_reasons"],
        "mean_latency_sec": round(sum(stats["latencies_sec"]) / max(len(stats["latencies_sec"]), 1), 3),
        "mean_completion_tokens": round(sum(stats["completion_tokens"]) / max(len(stats["completion_tokens"]), 1), 1),
    }
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(summary_stats, f, indent=2)
    print(f"\n[SUCCESS] Saved {len(results)} paired Ornith 1.5 9B rewrites -> {out_path}")
    print(f"[STATS] {summary_stats}")
    return results, summary_stats


if __name__ == "__main__":
    generate_paired_ornith_corpus(target_per_intent=200, max_workers=2)
