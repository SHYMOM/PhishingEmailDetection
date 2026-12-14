"""
Feature Extraction Pipeline for Phishing Email Detection.
Extracts:
1. TF-IDF (word and character n-grams)
2. Readability Scores (Flesch-Kincaid, Gunning Fog)
3. Stylometric & Surface Metrics (sentence length, punctuation & upper-case ratios)
4. Part-of-Speech (POS) Shares (modal verbs, passive voice, imperatives)
5. Sentiment & Urgency (VADER lexicon + urgency keywords)
6. Metadata & Shortcut Features (sender domain, URL features - held out for shortcut tests)
"""

import re
import string
import numpy as np
import pandas as pd
import nltk
from nltk.tokenize import sent_tokenize, word_tokenize
from nltk import pos_tag
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import textstat
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.base import BaseEstimator, TransformerMixin
import src.config as config

# Ensure local NLTK path is active
if str(config.NLTK_DATA_DIR) not in nltk.data.path:
    nltk.data.path.insert(0, str(config.NLTK_DATA_DIR))

# Standard urgency indicator keywords commonly found in phishing lures
URGENCY_KEYWORDS = {
    "immediately", "urgent", "urgently", "action required", "suspended",
    "suspension", "expire", "expires", "expiring", "terminate", "verify",
    "verification", "within 24 hours", "warning", "unauthorized",
    "compromised", "deactivation", "security alert", "critical",
    "promptly", "attention", "restricted", "locked"
}

# Modal auxiliaries POS tags
MODAL_WORDS = {"can", "could", "may", "might", "must", "shall", "should", "will", "would"}
BE_FORMS = {"be", "is", "am", "are", "was", "were", "been", "being"}


class StylometricExtractor(BaseEstimator, TransformerMixin):
    """Extracts stylometric, readability, POS, and sentiment features from email text."""

    def __init__(self):
        self.sia = SentimentIntensityAnalyzer()
        self.feature_names_ = [
            # Stylometric & surface
            "char_count",
            "word_count",
            "sentence_count",
            "avg_word_length",
            "avg_sentence_length",
            "uppercase_ratio",
            "digit_ratio",
            "punct_ratio",
            "exclamation_ratio",
            "question_ratio",
            # Readability
            "flesch_kincaid_grade",
            "gunning_fog",
            "coleman_liau_index",
            # POS shares
            "modal_verb_ratio",
            "passive_construction_count",
            "imperative_sentence_ratio",
            "noun_ratio",
            "verb_ratio",
            "adj_ratio",
            "adv_ratio",
            # Sentiment & Urgency
            "vader_pos",
            "vader_neg",
            "vader_neu",
            "vader_compound",
            "urgency_score"
        ]

    def fit(self, X, y=None):
        return self

    def _extract_single(self, text: str) -> np.ndarray:
        if not isinstance(text, str) or not text.strip():
            return np.zeros(len(self.feature_names_), dtype=float)

        raw_len = len(text)
        sentences = sent_tokenize(text)
        sentence_count = max(len(sentences), 1)

        words = word_tokenize(text)
        word_count = max(len(words), 1)
        clean_words = [w.lower() for w in words if w.isalnum()]
        clean_word_count = max(len(clean_words), 1)

        # 1. Stylometric & Surface
        char_count = float(raw_len)
        avg_word_length = sum(len(w) for w in clean_words) / clean_word_count
        avg_sentence_length = word_count / sentence_count
        uppercase_count = sum(1 for c in text if c.isupper())
        uppercase_ratio = uppercase_count / char_count if char_count > 0 else 0.0
        digit_count = sum(1 for c in text if c.isdigit())
        digit_ratio = digit_count / char_count if char_count > 0 else 0.0
        punct_count = sum(1 for c in text if c in string.punctuation)
        punct_ratio = punct_count / char_count if char_count > 0 else 0.0
        exclamation_ratio = text.count("!") / sentence_count
        question_ratio = text.count("?") / sentence_count

        # 2. Readability Scores
        try:
            fk_grade = float(textstat.flesch_kincaid_grade(text))
        except Exception:
            fk_grade = 0.0
        try:
            gunning_fog = float(textstat.gunning_fog(text))
        except Exception:
            gunning_fog = 0.0
        try:
            coleman = float(textstat.coleman_liau_index(text))
        except Exception:
            coleman = 0.0

        # 3. POS Shares
        try:
            pos_tags = pos_tag(words)
        except Exception:
            pos_tags = []

        modal_count = 0
        noun_count = 0
        verb_count = 0
        adj_count = 0
        adv_count = 0
        for word, tag in pos_tags:
            w_lower = word.lower()
            if tag == "MD" or w_lower in MODAL_WORDS:
                modal_count += 1
            if tag.startswith("NN"):
                noun_count += 1
            elif tag.startswith("VB"):
                verb_count += 1
            elif tag.startswith("JJ"):
                adj_count += 1
            elif tag.startswith("RB"):
                adv_count += 1

        modal_verb_ratio = modal_count / clean_word_count
        noun_ratio = noun_count / clean_word_count
        verb_ratio = verb_count / clean_word_count
        adj_ratio = adj_count / clean_word_count
        adv_ratio = adv_count / clean_word_count

        # Passive voice count heuristic (form of 'to be' followed by VBN past participle)
        passive_count = 0
        for i in range(len(pos_tags) - 1):
            w1, t1 = pos_tags[i]
            w2, t2 = pos_tags[i + 1]
            if w1.lower() in BE_FORMS and t2 == "VBN":
                passive_count += 1

        # Imperatives (sentences beginning with VB base form)
        imperative_count = 0
        for s in sentences:
            s_words = word_tokenize(s)
            if s_words:
                s_tags = pos_tag([s_words[0]])
                if s_tags and s_tags[0][1] == "VB":
                    imperative_count += 1
        imperative_sentence_ratio = imperative_count / sentence_count

        # 4. Sentiment & Urgency
        sent_scores = self.sia.polarity_scores(text)
        vader_pos = sent_scores.get("pos", 0.0)
        vader_neg = sent_scores.get("neg", 0.0)
        vader_neu = sent_scores.get("neu", 0.0)
        vader_compound = sent_scores.get("compound", 0.0)

        lower_text = text.lower()
        urgency_hits = sum(1 for kw in URGENCY_KEYWORDS if kw in lower_text)
        urgency_score = float(urgency_hits)

        return np.array([
            char_count,
            float(word_count),
            float(sentence_count),
            avg_word_length,
            avg_sentence_length,
            uppercase_ratio,
            digit_ratio,
            punct_ratio,
            exclamation_ratio,
            question_ratio,
            fk_grade,
            gunning_fog,
            coleman,
            modal_verb_ratio,
            float(passive_count),
            imperative_sentence_ratio,
            noun_ratio,
            verb_ratio,
            adj_ratio,
            adv_ratio,
            vader_pos,
            vader_neg,
            vader_neu,
            vader_compound,
            urgency_score
        ], dtype=float)

    def transform(self, X):
        features = [self._extract_single(text) for text in X]
        return np.array(features)

    def get_feature_names_out(self, input_features=None):
        return np.array(self.feature_names_)


class MetadataShortcutExtractor(BaseEstimator, TransformerMixin):
    """
    Extracts metadata shortcut features (sender domain, URL features, header presence).
    Held out from main classification and reserved exclusively for shortcut exposure analysis.
    """

    def __init__(self):
        self.feature_names_ = [
            "has_url",
            "url_count",
            "has_ip_in_url",
            "has_https_url",
            "max_url_length",
            "domain_entropy",
            "has_free_webmail_sender",
            "text_length"
        ]

    def fit(self, X, y=None):
        return self

    def _calc_entropy(self, s: str) -> float:
        if not s:
            return 0.0
        prob = [float(s.count(c)) / len(s) for c in dict.fromkeys(s)]
        return -sum(p * np.log2(p) for p in prob)

    def _extract_single(self, text: str) -> np.ndarray:
        if not isinstance(text, str):
            return np.zeros(len(self.feature_names_), dtype=float)

        urls = re.findall(r'https?://[^\s<>"]+|www\.[^\s<>"]+', text)
        url_count = len(urls)
        has_url = 1.0 if url_count > 0 else 0.0

        ip_regex = re.compile(r'https?://\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}')
        has_ip = 1.0 if any(ip_regex.search(u) for u in urls) else 0.0
        has_https = 1.0 if any(u.startswith("https://") for u in urls) else 0.0
        max_url_len = float(max((len(u) for u in urls), default=0))

        free_mail = 1.0 if any(domain in text.lower() for domain in ["gmail.com", "yahoo.com", "hotmail.com", "outlook.com"]) else 0.0
        domain_entropy = self._calc_entropy(urls[0]) if urls else 0.0
        text_length = float(len(text))

        return np.array([
            has_url,
            float(url_count),
            has_ip,
            has_https,
            max_url_len,
            domain_entropy,
            free_mail,
            text_length
        ], dtype=float)

    def transform(self, X):
        features = [self._extract_single(text) for text in X]
        return np.array(features)

    def get_feature_names_out(self, input_features=None):
        return np.array(self.feature_names_)
