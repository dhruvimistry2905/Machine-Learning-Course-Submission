"""Clean, deterministic lexical URL feature extractor shared between training and live web inference."""

from __future__ import annotations

import ipaddress
import re
from collections import Counter
from typing import Dict
from urllib.parse import unquote, urlparse

import numpy as np

FEATURE_ORDER = [
    "URLLength",
    "DomainLength",
    "IsDomainIP",
    "TLDLegitimateProb",
    "URLCharProb",
    "TLDLength",
    "NoOfSubDomain",
    "HasObfuscation",
    "NoOfObfuscatedChar",
    "ObfuscationRatio",
    "NoOfLettersInURL",
    "LetterRatioInURL",
    "NoOfDegitsInURL",
    "DegitRatioInURL",
    "NoOfEqualsInURL",
    "NoOfQMarkInURL",
    "NoOfAmpersandInURL",
    "NoOfOtherSpecialCharsInURL",
    "SpacialCharRatioInURL",
    "CharContinuationRate",
    "IsHTTPS",
]

SCHEME_AGNOSTIC_FEATURES = [f for f in FEATURE_ORDER if f != "IsHTTPS"]

PERCENT_ENC_RE = re.compile(r"%[0-9a-fA-F]{2}")


def normalize_url(raw_url: str) -> str:
    """Normalize whitespace and default bare domains to https://."""
    u = raw_url.strip()
    if not u:
        raise ValueError("URL cannot be empty.")
    if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", u):
        u = "https://" + u
    return u


def _is_ip_host(host: str) -> int:
    clean = host.split(":")[0].strip("[]")
    try:
        ipaddress.ip_address(clean)
        return 1
    except ValueError:
        return 0


def _char_continuation_rate(text: str) -> float:
    """Compute max consecutive run lengths of letters, digits, and special chars / len(text)."""
    if not text:
        return 0.0
    max_alpha = max((len(m.group(0)) for m in re.finditer(r"[A-Za-z]+", text)), default=0)
    max_digit = max((len(m.group(0)) for m in re.finditer(r"[0-9]+", text)), default=0)
    max_spec = max((len(m.group(0)) for m in re.finditer(r"[^A-Za-z0-9]+", text)), default=0)
    return float((max_alpha + max_digit + max_spec) / len(text))


def build_training_priors(urls: list[str], tlds: list[str], y_phish: np.ndarray) -> dict:
    """Build TLD legitimate priors and character unigram probabilities strictly from df_train."""
    legit_mask = y_phish == 0

    # Smoothed TLD legitimate frequency prior from training data
    tld_counts = Counter(t.lower() for t in tlds if isinstance(t, str))
    tld_legit_counts = Counter(t.lower() for t, is_leg in zip(tlds, legit_mask) if is_leg and isinstance(t, str))
    total_legit = max(int(legit_mask.sum()), 1)
    tld_legit_prob: Dict[str, float] = {}
    for tld, cnt in tld_counts.items():
        # Blend empirical legitimate share within TLD and global frequency
        p_legit_given_tld = (tld_legit_counts[tld] + 1.0) / (cnt + 2.0)
        p_tld_in_legit = (tld_legit_counts[tld] + 0.5) / total_legit
        tld_legit_prob[tld] = round(float(0.7 * p_legit_given_tld + 0.3 * min(1.0, p_tld_in_legit * 10.0)), 6)

    # Character distribution over alphanumeric domain/URL characters (prevents '/' path penalty)
    char_counter: Counter = Counter()
    for u, is_leg in zip(urls, legit_mask):
        if is_leg and isinstance(u, str):
            body = re.sub(r"^https?://(?:www\.)?", "", u.strip().lower())
            char_counter.update(c for c in body if c.isalnum())
    total_chars = max(sum(char_counter.values()), 1)
    char_probs = {ch: round(cnt / total_chars, 6) for ch, cnt in char_counter.items()}

    return {
        "tld_legit_prob": tld_legit_prob,
        "default_tld_prob": 0.05,
        "char_probs": char_probs,
        "default_char_prob": 1e-4,
    }


def extract_url_features(raw_url: str, priors: dict) -> tuple[dict, dict]:
    """Extract the 21 lexical features and parsed metadata from a raw URL string."""
    url = normalize_url(raw_url)
    parsed = urlparse(url)
    is_https = 1 if parsed.scheme.lower() == "https" else 0

    host = (parsed.hostname or "").lower()
    if not host:
        raise ValueError("Could not parse a valid hostname from URL.")

    # Strip optional leading 'www.' so the model does not rely on PhiUSIIL's www. formatting shortcut
    canon_host = re.sub(r"^www\.", "", host)
    is_ip = _is_ip_host(canon_host)
    parts = [p for p in canon_host.split(".") if p]
    tld = "" if is_ip or len(parts) < 2 else parts[-1]
    tld_len = len(tld)

    # Number of subdomains beyond apex domain (e.g. google.com & www.google.com -> 0)
    no_of_subdomains = 0 if is_ip else max(0, len(parts) - 2)

    # Strip scheme and optional 'www.' for character-level lexical analysis
    body = re.sub(r"^[a-zA-Z][a-zA-Z0-9+.-]*://(?:www\.)?", "", url)
    url_len = max(len(body), 1)
    domain_len = len(canon_host)

    obf_matches = PERCENT_ENC_RE.findall(url)
    no_of_obf = len(obf_matches) + url.count("@")
    has_obf = 1 if no_of_obf > 0 else 0
    obf_ratio = no_of_obf / url_len

    no_letters = sum(c.isalpha() for c in body)
    no_digits = sum(c.isdigit() for c in body)
    no_equals = body.count("=")
    no_qmark = body.count("?")
    no_amp = body.count("&")
    no_other_spec = sum(
        1 for c in body if not c.isalnum() and c not in {"=", "?", "&"}
    )

    letter_ratio = no_letters / url_len
    digit_ratio = no_digits / url_len
    special_ratio = no_other_spec / url_len
    cont_rate = _char_continuation_rate(canon_host)

    tld_prob = priors["tld_legit_prob"].get(tld, priors["default_tld_prob"])
    char_probs = priors["char_probs"]
    default_cp = priors["default_char_prob"]
    alnum_chars = [c for c in body.lower() if c.isalnum()]
    url_char_prob = float(np.mean([char_probs.get(c, default_cp) for c in alnum_chars])) if alnum_chars else 0.0

    features = {
        "URLLength": url_len,
        "DomainLength": domain_len,
        "IsDomainIP": is_ip,
        "TLDLegitimateProb": round(float(tld_prob), 6),
        "URLCharProb": round(float(url_char_prob), 6),
        "TLDLength": tld_len,
        "NoOfSubDomain": no_of_subdomains,
        "HasObfuscation": has_obf,
        "NoOfObfuscatedChar": no_of_obf,
        "ObfuscationRatio": round(float(obf_ratio), 6),
        "NoOfLettersInURL": no_letters,
        "LetterRatioInURL": round(float(letter_ratio), 6),
        "NoOfDegitsInURL": no_digits,
        "DegitRatioInURL": round(float(digit_ratio), 6),
        "NoOfEqualsInURL": no_equals,
        "NoOfQMarkInURL": no_qmark,
        "NoOfAmpersandInURL": no_amp,
        "NoOfOtherSpecialCharsInURL": no_other_spec,
        "SpacialCharRatioInURL": round(float(special_ratio), 6),
        "CharContinuationRate": round(float(cont_rate), 6),
        "IsHTTPS": is_https,
    }
    meta = {
        "normalized_url": url,
        "hostname": host,
        "tld": tld or "(IP/none)",
        "path": unquote(parsed.path or "/"),
    }
    return features, meta
