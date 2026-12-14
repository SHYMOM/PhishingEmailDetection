"""
Comprehensive Data Cleaning & Filtering Pipeline for Phishing Email Detection.

Implements all specifications from the Research Proposal:
1. English-only filtering & charset validation.
2. Removal of mbox folder artifacts, system garbage, and base64 attachment dumps.
3. MIME multipart, quoted-printable, and HTML tag/entity stripping.
4. Forwarding/Routing header removal to isolate natural message text.
5. Exact Deduplication (MD5 hash).
6. Near-Duplicate Deduplication (Word-shingle Jaccard overlap threshold >= 0.85).
7. Temporal/Era shortcut sanitation (preventing Enron era leakage).
"""

import re
import html
import hashlib
from typing import List, Dict, Set, Tuple


COMMON_ENGLISH_WORDS = {
    "the", "be", "to", "of", "and", "a", "in", "that", "have", "i",
    "it", "for", "not", "on", "with", "he", "as", "you", "do", "at",
    "this", "but", "his", "by", "from", "they", "we", "say", "her",
    "she", "or", "an", "will", "my", "one", "all", "would", "there",
    "their", "what", "so", "up", "out", "if", "about", "who", "get",
    "which", "go", "me", "when", "make", "can", "like", "time", "no",
    "just", "him", "know", "take", "people", "into", "year", "your",
    "good", "some", "could", "them", "see", "other", "than", "then",
    "now", "look", "only", "come", "its", "over", "think", "also",
    "back", "after", "use", "two", "how", "our", "work", "first",
    "well", "way", "even", "new", "want", "because", "any", "these",
    "give", "day", "most", "us", "is", "are", "was", "were", "been"
}


def clean_email_body(text: str) -> str:
    """
    Clean raw email bodies, stripping MIME boundaries, HTML, and header traces.
    Returns cleaned message text.
    """
    if not isinstance(text, str):
        return ""

    # 1. Reject mbox folder metadata messages
    if "This text is part of the internal format of your mail folder" in text:
        return ""

    # 2. Strip HTML tags, embedded scripts, and CSS
    text = re.sub(r'(?i)<style.*?</style>', ' ', text, flags=re.DOTALL)
    text = re.sub(r'(?i)<script.*?</script>', ' ', text, flags=re.DOTALL)
    text = re.sub(r'<[^>]+>', ' ', text)
    text = html.unescape(text)

    # 3. Strip MIME boundaries and quoted-printable encoding
    text = re.sub(r'--[a-zA-Z0-9_\-\.\=\:]{10,}', ' ', text)
    text = re.sub(r'(?i)content-type:[^\n]+', ' ', text)
    text = re.sub(r'(?i)content-transfer-encoding:[^\n]+', ' ', text)
    text = re.sub(r'=[0-9A-Fa-f]{2}', ' ', text)
    text = re.sub(r'=\r?\n', ' ', text)

    # 4. Strip forwarding, reply and routing headers
    text = re.sub(r'(?i)(-\s*){4,}\s*(forwarded by|original message|message from)[^\n]*', ' ', text)
    text = re.sub(r'(?i)(-\s*){4,}', ' ', text)
    text = re.sub(r'(?i)\b(from|to|cc|bcc|sent|date|received|message-id|reply-to):\s*[^\n]+', ' ', text)
    text = re.sub(r'(?i)\bon\s+.*?\s+wrote:\s*', ' ', text)

    # 5. Strip base64 raw attachment dumps (long unbroken alphanumeric strings)
    text = re.sub(r'\b[A-Za-z0-9+/=]{60,}\b', ' ', text)

    # 6. Normalize whitespace
    text = re.sub(r'[\r\t]+', ' ', text)
    text = re.sub(r'[ ]{2,}', ' ', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()


def sanitize_era_shortcuts(text: str) -> str:
    """
    Removes overt temporal cues (e.g. 1999-2002 dates) and corporate domain codes
    so detectors rely on intrinsic stylometry rather than era shortcuts.
    """
    # Remove historical 4-digit years (1995-2005)
    text = re.sub(r'\b(199[5-9]|200[0-5])\b', '[YEAR]', text)
    # Remove internal Enron routing paths
    text = re.sub(r'/(hou|ect|corp|enron|lon)/[a-zA-Z0-9_\-]+', ' ', text, flags=re.IGNORECASE)
    text = re.sub(r'@enron\.com', '@organization.com', text, flags=re.IGNORECASE)
    return text


def is_valid_english_email(
    text: str,
    min_words: int = 15,
    max_chars: int = 12000,
    min_ascii_ratio: float = 0.85
) -> bool:
    """
    Validates that the email is meaningful English text and fits size constraints.
    Filters out empty lines, single attachment notes, non-English text, and log dumps.
    """
    if not text:
        return False

    char_len = len(text)
    if char_len < 50 or char_len > max_chars:
        return False

    # Check ASCII printable character ratio
    ascii_chars = sum(1 for c in text if ord(c) < 128)
    if (ascii_chars / char_len) < min_ascii_ratio:
        return False

    # Check word count and English stopword presence
    words = [w.lower() for w in re.findall(r'\b[a-zA-Z]{2,}\b', text)]
    if len(words) < min_words:
        return False

    english_hits = sum(1 for w in words if w in COMMON_ENGLISH_WORDS)
    english_ratio = english_hits / len(words)
    # Natural English text typically has >= 25% common stopwords
    if english_ratio < 0.20:
        return False

    return True


def compute_text_hash(text: str) -> str:
    """Compute MD5 hash of lowercase alphanumeric text for exact deduplication."""
    clean = re.sub(r'\W+', '', text.lower())
    return hashlib.md5(clean.encode('utf-8')).hexdigest()


def compute_shingles(text: str, k: int = 3) -> Set[str]:
    """Compute word k-shingles for near-duplicate Jaccard similarity."""
    words = re.findall(r'\b\w+\b', text.lower())
    if len(words) < k:
        return set(words)
    return set(" ".join(words[i:i+k]) for i in range(len(words) - k + 1))


def is_near_duplicate(shingles: Set[str], existing_shingle_sets: List[Set[str]], threshold: float = 0.85) -> bool:
    """
    Check if email shingles have Jaccard overlap >= threshold with any existing email.
    Jaccard(A, B) = |A ∩ B| / |A ∪ B|
    """
    if not shingles:
        return False

    len_shingles = len(shingles)
    for existing in existing_shingle_sets:
        # Quick length bounds check (Jaccard cannot exceed min/max)
        len_ex = len(existing)
        if min(len_shingles, len_ex) / max(len_shingles, len_ex) < threshold:
            continue

        intersection = len(shingles.intersection(existing))
        union = len_shingles + len_ex - intersection
        if union > 0 and (intersection / union) >= threshold:
            return True

    return False


def deduplicate_corpus(records: List[Dict], near_dup_threshold: float = 0.85) -> Tuple[List[Dict], Dict]:
    """
    Applies exact and near-duplicate deduplication across the dataset.
    Returns:
    - deduplicated records list
    - statistics dictionary
    """
    unique_records = []
    seen_hashes: Set[str] = set()
    cell_shingle_cache: Dict[str, List[Set[str]]] = {}

    stats = {
        "total_incoming": len(records),
        "exact_duplicates_removed": 0,
        "near_duplicates_removed": 0,
        "retained": 0
    }

    for r in records:
        text = r.get("text", "")
        cell = r.get("cell", "default")
        if cell not in cell_shingle_cache:
            cell_shingle_cache[cell] = []

        # 1. Exact Duplicate Check
        h = compute_text_hash(text)
        if h in seen_hashes:
            stats["exact_duplicates_removed"] += 1
            continue

        # 2. Near Duplicate Check
        shingles = compute_shingles(text, k=3)
        if is_near_duplicate(shingles, cell_shingle_cache[cell], threshold=near_dup_threshold):
            stats["near_duplicates_removed"] += 1
            continue

        # Valid unique email
        seen_hashes.add(h)
        cell_shingle_cache[cell].append(shingles)
        unique_records.append(r)

    stats["retained"] = len(unique_records)
    return unique_records, stats
