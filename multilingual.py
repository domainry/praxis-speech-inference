"""Multilingual (ZH / EN / JA) ASR text cleaning, language tag parsing, and mixed-script tokenization."""

import re
import unicodedata


SUPPORTED_ASR_LANGUAGES = ("auto", "zh", "en", "ja", "yue", "ko")
_LANGUAGE_TAGS = frozenset({"zh", "en", "ja", "yue", "ko", "nospeech"})
_CONTROL_TAG_RE = re.compile(r"<\|([^|>]+)\|>")
# Split CJK ideographs, Hiragana, Katakana, Hangul per character; keep Latin/digit words intact.
_TOKEN_RE = re.compile(
    r"[\u3040-\u309f\u30a0-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uac00-\ud7af\uff66-\uff9f]"
    r"|[a-z0-9]+(?:['-][a-z0-9]+)*"
)


def clean_asr_text(text):
    """Strip SenseVoice/FunASR rich-text control tags and extract detected language code.

    Returns (cleaned_text, language_code_or_none).
    """
    if not isinstance(text, str):
        return "", None
    detected = None
    nospeech = False
    for match in _CONTROL_TAG_RE.finditer(text):
        tag = match.group(1).strip().casefold()
        if tag == "nospeech":
            nospeech = True
        elif tag in _LANGUAGE_TAGS and detected is None:
            detected = tag
    cleaned = _CONTROL_TAG_RE.sub("", text).strip()
    if nospeech and not cleaned:
        return "", "nospeech"
    return cleaned, detected


def tokenize_multilingual(text):
    """Tokenize mixed ZH/EN/JA text for Mixed Error Rate (MER): char-level CJK/Kana, word-level Latin."""
    if not isinstance(text, str) or not text:
        return []
    cleaned, _ = clean_asr_text(text)
    normalized = unicodedata.normalize("NFKC", cleaned).casefold()
    return _TOKEN_RE.findall(normalized)


def token_edit_distance(reference_tokens, hypothesis_tokens):
    """Compute Levenshtein edit distance over token sequences (strings or words)."""
    ref = list(reference_tokens)
    hyp = list(hypothesis_tokens)
    if len(ref) < len(hyp):
        ref, hyp = hyp, ref
    if not hyp:
        return len(ref)
    prev = list(range(len(hyp) + 1))
    for i, r_tok in enumerate(ref, 1):
        curr = [i] + [0] * len(hyp)
        for j, h_tok in enumerate(hyp, 1):
            cost = 0 if r_tok == h_tok else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[-1]


def mixed_error_rate(reference_text, hypothesis_text):
    """Compute Mixed Error Rate (MER) for ZH/EN/JA text."""
    ref_tokens = tokenize_multilingual(reference_text)
    hyp_tokens = tokenize_multilingual(hypothesis_text)
    edits = token_edit_distance(ref_tokens, hyp_tokens)
    rate = (edits / len(ref_tokens)) if ref_tokens else (0.0 if not hyp_tokens else 1.0)
    return {
        "edits": edits,
        "reference_tokens": len(ref_tokens),
        "hypothesis_tokens": len(hyp_tokens),
        "mer": round(rate, 6),
    }
