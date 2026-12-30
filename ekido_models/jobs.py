"""Catalogue of seller jobs for step 2, plus deterministic sampling and quality checks.

Uses only the Python standard library so CPU tests and CI run without extra packages.
The five existing recipes from ekido-core (packages/ekido_core/ekido_core/recipes.py)
stay unchanged and are included in JOBS alongside 25 additional Indian seller tasks.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import time
import unicodedata
from dataclasses import dataclass
from typing import Any, Callable

DEFAULT_SEED = 20261230
NEAR_DUP_THRESHOLD = 0.90
NOT_IN_POLICY_PHRASES = (
    "not in the policy",
    "policy mein nahi hai",
    "policy me nahi hai",
    "policy mein nahin hai",
    "नीति में नहीं है",
    "पॉलिसी में नहीं है",
)

# Real Indian online-shop categories (generic names only; no brand names).
CATEGORIES: tuple[str, ...] = (
    "women ethnic wear and kurtis",
    "sarees and dress materials",
    "men casual clothing",
    "kids and baby clothing",
    "footwear and sandals",
    "mobile covers and accessories",
    "cables chargers and small electronics",
    "home and kitchen storage",
    "cookware and dining",
    "bedsheets cushions and linen",
    "skincare and beauty",
    "hair care and personal care",
    "groceries pulses and spices",
    "packaged snacks and tea",
    "notebooks pens and stationery",
    "backpacks totes and wallets",
    "fashion jewellery",
    "toys and indoor games",
    "fitness and yoga gear",
    "pots planters and garden tools",
    "puja and festive decor",
    "hardware and hand tools",
    "pet food and accessories",
    "bike and car accessories",
)

LANG_SCRIPTS: tuple[str, ...] = ("english", "hinglish_latin", "hindi_deva", "mixed")
LENGTHS: tuple[str, ...] = ("very_short", "short", "medium", "long")
TONES: tuple[str, ...] = ("polite", "neutral", "casual", "frustrated", "urgent", "friendly")
TYPO_LEVELS: tuple[str, ...] = ("none", "light", "heavy")
HARD_CASES: tuple[str, ...] = (
    "none",
    "sarcasm",
    "two_issues",
    "missing_info",
    "mixed_sentiment",
    "ambiguous_wording",
    "policy_edge",
    "negation",
)

ALL_VARIETY_DIMS: tuple[str, ...] = ("category", "lang", "length", "tone", "typos", "hard_case")

# Colour words aligned with ekido-core recipes.py.
COLOURS = frozenset(
    """red blue green yellow orange purple violet pink brown black white grey gray silver gold
    golden beige cream ivory navy maroon teal turquoise amber olive khaki tan coral mustard
    lavender magenta cyan charcoal burgundy peach mint rust""".split()
)

# Basic Hindi/Hinglish colour words mapped to English canonical names for cross-script fact checks.
COLOUR_ALIASES: dict[str, str] = {
    "lal": "red", "laal": "red", "लाल": "red",
    "neela": "blue", "nila": "blue", "नीला": "blue", "नीले": "blue", "नीली": "blue",
    "hara": "green", "हरा": "green", "हरी": "green", "हरे": "green",
    "peela": "yellow", "pila": "yellow", "पीला": "yellow", "पीली": "yellow",
    "kala": "black", "kaala": "black", "काला": "black", "काली": "black", "काले": "black",
    "safed": "white", "सफेद": "white", "सफ़ेद": "white",
    "gulabi": "pink", "गुलाबी": "pink",
    "bhura": "brown", "भूरा": "brown", "भूरी": "brown",
    "narangi": "orange", "नारंगी": "orange",
    "baingani": "purple", "बैंगनी": "purple",
    "sunehra": "gold", "सुनहरा": "gold", "सुनहरी": "gold",
    "grey": "gray", "ग्रे": "gray",
}

_UNITS = {
    "cm": "cm", "centimetre": "cm", "centimeter": "cm", "सेमी": "cm",
    "mm": "mm", "millimetre": "mm", "millimeter": "mm",
    "m": "m", "metre": "m", "meter": "m", "मीटर": "m",
    "ml": "ml", "millilitre": "ml", "milliliter": "ml", "मिली": "ml",
    "l": "l", "litre": "l", "liter": "l", "लीटर": "l",
    "kg": "kg", "kilogram": "kg", "किलो": "kg",
    "g": "g", "gram": "g", "ग्राम": "g",
    "inch": "inch", "inche": "inch", "इंच": "inch",
}
_SIZE_RE = re.compile(
    r"(?<![\w.])(\d+(?:\.\d+)?(?:\s*x\s*\d+(?:\.\d+)?)*)[\s-]*"
    r"((?:centi|milli)(?:metre|meter)s?|(?:metre|meter)s?|millilit(?:re|er)s?|"
    r"lit(?:re|er)s?|kilograms?|grams?|inch(?:es)?|cm|mm|ml|kg|m|l|g|"
    r"सेमी|मीटर|मिली|लीटर|किलो|ग्राम|इंच)(?![\w])",
    re.I,
)
_NAMED_SIZES = "xxs|xs|s|m|l|xl|xxl|xxxl|a[0-9]|b[0-9]|small|medium|large|single|double|king|queen|mini"
_LETTER_SIZE_RE = re.compile(
    rf"\bsize(?:[\s:-]+|\s+of\s+|\s+is\s+)({_NAMED_SIZES})\b"
    rf"|\b(small|medium|large|single|double|king|queen|mini|xs|xl|xxl|xxxl)[\s-]+size[d]?\b",
    re.I,
)

# Claims that must not be invented unless already present in the input.
_HARD_CLAIMS_RE = re.compile(
    r"[$₹£€]\s*\d+(?:\.\d+)?|\b(?:rs\.?|inr|usd|eur|gbp)\s*\d+(?:\.\d+)?|"
    r"\b\d+(?:\.\d+)?\s*(?:%|percent\b|per cent\b|rupees?\b|days?\b|hours?\b|hrs?\b|"
    r"years?\b|months?\b|watts?\b|mah\b|gsm\b|warranty\b|guarantee\b)|"
    r"\b(?:water ?proof|water resistant|leak ?proof|leak ?free|warranty|guaranteed?|"
    r"organic|certified|eco[- ]friendly|bpa[- ]free|dishwasher safe|machine washable|"
    r"award[- ]winning|free gift|cashback|discount|100%\s*pure)\b",
    re.I,
)

_NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_GSTIN_RE = re.compile(r"^[0-9]{2}[A-Z]{5}[0-9]{4}[A-Z][0-9A-Z]Z[0-9A-Z]$")
_GSTIN_INLINE_RE = re.compile(r"\b[0-9]{2}[A-Z]{5}[0-9]{4}[A-Z][0-9A-Z]Z[0-9A-Z]\b")
_PHONE_RE = re.compile(r"(?<!\d)(?:\+91[\s-]?)?[6-9]\d{4}[\s-]?\d{5}(?!\d)")
_AADHAAR_RE = re.compile(r"(?<!\d)[2-9]\d{3}[\s-]\d{4}[\s-]\d{4}(?!\d)|(?<!\d)[2-9]\d{11}(?!\d)")
_PAN_RE = re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$|^\d{2}/\d{2}/\d{4}$|^\d{2}\s+[A-Za-z]{3}\s+\d{4}$")
_AMOUNT_RE = re.compile(r"^\d+(?:,\d{2,3})*(?:\.\d{1,2})?$")
_WORD_RE = re.compile(r"[0-9A-Za-z\u0900-\u097F]+")
_DEVA_RE = re.compile(r"[\u0900-\u097F]")
_LATIN_RE = re.compile(r"[A-Za-z]")
_ORDER_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9/_-]{3,31}$")
_NEGATION_BEFORE_RE = re.compile(
    r"\b(?:not|no|never|without|non|isn't|aren't|doesn't|don't|nahi|nahin|नहीं)\s+(?:\w+\s+){0,2}$",
    re.I,
)

INVOICE_FIELDS = ("vendor", "invoice_no", "date", "total", "gstin")
SENTIMENTS = ("positive", "negative", "neutral")
ASPECTS = ("delivery", "size", "quality", "price", "packing", "seller")
ASPECT_VALUES = ("positive", "negative", "neutral", "not_mentioned")


def normalise_text(text: Any) -> str:
    """Lowercase, NFKC-normalise, unify dashes/quotes and collapse whitespace."""
    s = unicodedata.normalize("NFKC", str(text))
    s = re.sub(r"[‐‑–—−]", "-", s).replace("’", "'").replace("‘", "'").replace("×", "x")
    return " ".join(s.lower().split())


def word_set(text: Any) -> set[str]:
    """Return unique normalised words, supporting both Latin and Devanagari."""
    return set(_WORD_RE.findall(normalise_text(text)))


def word_overlap_ratio(text_a: Any, text_b: Any) -> float:
    """Share of unique words in common: |A ∩ B| / max(|A|, |B|)."""
    na, nb = normalise_text(text_a), normalise_text(text_b)
    if na == nb:
        return 1.0
    wa, wb = word_set(na), word_set(nb)
    if not wa or not wb:
        return 0.0
    return len(wa & wb) / max(len(wa), len(wb))


def find_pii(text: Any, allow_gstin: bool = False) -> list[str]:
    """Return categories of personal data found in text."""
    s = str(text)
    if allow_gstin:
        s = _GSTIN_INLINE_RE.sub(" [GSTIN] ", s)
    found: list[str] = []
    if _EMAIL_RE.search(s):
        found.append("email")
    if _PHONE_RE.search(s):
        found.append("phone")
    if _AADHAAR_RE.search(s):
        found.append("aadhaar_like")
    if _PAN_RE.search(s):
        found.append("pan_like")
    return found


def check_gstin_shape(value: Any) -> bool:
    """Check 15-character GSTIN shape (check digit is NOT enforced for test values)."""
    return bool(_GSTIN_RE.fullmatch(str(value).strip().upper()))


def script_profile(text: Any) -> dict[str, float]:
    """Share of Devanagari and Latin letters in text."""
    s = str(text)
    deva = len(_DEVA_RE.findall(s))
    latin = len(_LATIN_RE.findall(s))
    total = deva + latin
    if total == 0:
        return {"deva": 0.0, "latin": 0.0, "letters": 0.0}
    return {"deva": deva / total, "latin": latin / total, "letters": float(total)}


def check_script(text: Any, expected_lang: str | None) -> tuple[bool, str]:
    """Light script check matching English, Hinglish (Latin), Hindi (Devanagari) or mixed."""
    if not expected_lang or expected_lang == "mixed":
        prof = script_profile(text)
        return (prof["letters"] >= 1, "" if prof["letters"] >= 1 else "no letters in output")
    prof = script_profile(text)
    if prof["letters"] < 1:
        return False, "no letters in output"
    if expected_lang == "hindi_deva":
        if prof["deva"] < 0.50:
            return False, f"expected Devanagari Hindi (deva share {prof['deva']:.2f})"
    elif expected_lang in ("english", "hinglish_latin"):
        if prof["deva"] > 0.20:
            return False, f"unexpected Devanagari script for {expected_lang}"
    return True, ""


def _parse_label(answer: Any, labels: tuple[str, ...]) -> str | None:
    cleaned = str(answer).strip().strip("`'\".,!?:;").lower()
    cleaned = "_".join(cleaned.split())
    if cleaned in labels:
        return cleaned
    raw = str(answer).strip().strip("`'\".,!?:;").lower()
    if raw in labels:
        return raw
    return None


def extract_json(answer: Any) -> tuple[dict[str, Any] | None, str]:
    """Extract a single JSON object from raw model output."""
    text = str(answer).strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.I | re.S).strip()
    match = re.search(r"\{.*\}", text, flags=re.S)
    if not match:
        return None, "no JSON object found"
    try:
        value = json.loads(match.group(0))
    except json.JSONDecodeError as exc:
        return None, f"invalid JSON: {exc.msg}"
    if not isinstance(value, dict):
        return None, "JSON value is not an object"
    return value, ""


def _normalise_amount(val: Any) -> str:
    s = str(val).strip()
    s = re.sub(r"^(?:₹|rs\.?|inr)\s*", "", s, flags=re.I)
    s = s.replace(",", "").strip()
    if re.fullmatch(r"\d+(?:\.\d+)?", s):
        return f"{float(s):.2f}"
    return normalise_text(val)


def _normalise_json_value(val: Any, spec: str = "") -> Any:
    if spec == "amount":
        return _normalise_amount(val)
    if spec == "gstin":
        return str(val).strip().upper()
    if spec == "int":
        return int(val) if isinstance(val, (int, float)) and not isinstance(val, bool) else val
    if spec == "bool":
        return bool(val) if isinstance(val, bool) else val
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return val
    if isinstance(val, str):
        return normalise_text(val)
    if isinstance(val, list):
        return [_normalise_json_value(x) for x in val]
    if isinstance(val, dict):
        return {k: _normalise_json_value(v) for k, v in sorted(val.items())}
    return val


def normalise_json(obj: dict[str, Any], schema: dict[str, Any] | None = None) -> dict[str, Any]:
    """Canonicalise a JSON object for stable equality checks."""
    out: dict[str, Any] = {}
    for key in sorted(obj.keys()):
        spec = ""
        if schema and isinstance(schema.get(key), str):
            spec = schema[key]
        out[key] = _normalise_json_value(obj[key], spec)
    return out


def _colours(text: str) -> set[str]:
    norm = normalise_text(text)
    found = {w.replace("grey", "gray") for w in re.findall(r"[a-z]+", norm) if w in COLOURS}
    for word in _WORD_RE.findall(norm):
        if word in COLOUR_ALIASES:
            found.add(COLOUR_ALIASES[word])
    return found


def _sizes(text: str) -> set[str]:
    norm = normalise_text(text)
    named = {"size" + (a or b).lower() for a, b in _LETTER_SIZE_RE.findall(norm)}
    unit_sizes = set()
    for n, u in _SIZE_RE.findall(norm):
        ul = u.lower()
        canon_u = _UNITS.get(ul) or _UNITS.get(ul.rstrip("s"), ul)
        unit_sizes.add(re.sub(r"\s+", "", n).lower() + canon_u)
    return named | unit_sizes


def parse_attributes(attributes_text: str) -> dict[str, str]:
    """Parse 'key: value; key: value' or newline-separated attributes."""
    raw_parts = re.split(r"[;\n]+", str(attributes_text))
    values: dict[str, str] = {}
    for part in raw_parts:
        if ":" not in part:
            continue
        k, _, v = part.partition(":")
        key = normalise_text(k).replace("color", "colour")
        val = v.strip()
        if key and val:
            values[key] = val
    return values


def fact_check_attributes(
    attributes_text: str,
    output_text: str,
    required_keys: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Check that nothing given is left out and nothing false/unfounded is invented."""
    attrs = parse_attributes(attributes_text)
    if not attrs:
        return {"ok": False, "reason": "no parseable attributes in input", "missing": [], "invented": []}
    norm_out = normalise_text(output_text)
    norm_in = normalise_text(attributes_text)
    missing: list[str] = []
    invented: list[str] = []

    keys_to_check = required_keys if required_keys is not None else tuple(attrs.keys())
    in_colours = _colours(attributes_text)
    out_colours = _colours(output_text)
    in_sizes = _sizes(attributes_text)
    out_sizes = _sizes(output_text)

    for key in keys_to_check:
        if key not in attrs:
            continue
        val = attrs[key]
        norm_val = normalise_text(val)
        if key == "colour":
            val_colours = _colours(val)
            if val_colours and not (val_colours & out_colours):
                missing.append(f"{key}:{val}")
        elif key == "size":
            val_sizes = _sizes(val)
            if val_sizes:
                if not (val_sizes & out_sizes):
                    # Also allow bare token match for named sizes like "M" or "A5"
                    if not re.search(rf"(?<![a-z0-9]){re.escape(norm_val)}(?![a-z0-9])", norm_out):
                        missing.append(f"{key}:{val}")
            elif norm_val not in norm_out:
                missing.append(f"{key}:{val}")
        else:
            tokens = [t for t in _WORD_RE.findall(norm_val) if len(t) >= 2]
            if norm_val not in norm_out and not (tokens and all(t in norm_out for t in tokens)):
                # Check negation-free simple substring fallback for Devanagari or hyphenated terms
                missing.append(f"{key}:{val}")

    # Contradicted or newly invented colours/sizes
    extra_colours = sorted(out_colours - in_colours)
    if extra_colours:
        invented.extend(f"colour:{c}" for c in extra_colours)
    extra_sizes = sorted(out_sizes - in_sizes)
    if extra_sizes:
        invented.extend(f"size:{s}" for s in extra_sizes)

    # Check negated required values (e.g. "not red")
    for key in ("colour", "material"):
        if key not in attrs:
            continue
        nv = normalise_text(attrs[key])
        for m in re.finditer(re.escape(nv), norm_out):
            before = norm_out[max(0, m.start() - 30):m.start()]
            if _NEGATION_BEFORE_RE.search(before):
                invented.append(f"negated:{key}:{attrs[key]}")

    # Invented hard claims (price, warranty, guarantee, waterproof, percentages, etc.)
    for m in _HARD_CLAIMS_RE.finditer(norm_out):
        claim = normalise_text(m.group(0))
        if claim not in norm_in:
            invented.append(f"claim:{claim}")

    if missing:
        return {"ok": False, "reason": f"missing attributes: {', '.join(missing)}", "missing": missing, "invented": invented}
    if invented:
        return {"ok": False, "reason": f"invented/contradicted facts: {', '.join(invented)}", "missing": missing, "invented": invented}
    return {"ok": True, "reason": "", "missing": [], "invented": []}


def check_policy_grounded(input_text: str, output_text: str) -> dict[str, Any]:
    """Ensure a policy answer either says 'not in the policy' or introduces no new numbers/claims."""
    norm_out = normalise_text(output_text)
    if any(phrase in norm_out for phrase in NOT_IN_POLICY_PHRASES):
        return {"ok": True, "reason": "", "refused": True}
    norm_in = normalise_text(input_text)
    in_nums = set(_NUMBER_RE.findall(norm_in))
    out_nums = set(_NUMBER_RE.findall(norm_out))
    new_nums = sorted(out_nums - in_nums)
    if new_nums:
        return {"ok": False, "reason": f"invented numbers not in policy: {', '.join(new_nums)}", "refused": False}
    for m in _HARD_CLAIMS_RE.finditer(norm_out):
        claim = normalise_text(m.group(0))
        if claim not in norm_in:
            return {"ok": False, "reason": f"invented claim not in policy: {claim}", "refused": False}
    return {"ok": True, "reason": "", "refused": False}


def _validate_field(name: str, value: Any, spec: Any) -> tuple[bool, str]:
    if isinstance(spec, tuple):
        if value in spec:
            return True, ""
        return False, f"field {name!r}: {value!r} not in {spec}"
    if spec == "str":
        ok = isinstance(value, str) and bool(value.strip())
        return ok, "" if ok else f"field {name!r} must be a non-empty string"
    if spec == "str_or_empty":
        ok = isinstance(value, str)
        return ok, "" if ok else f"field {name!r} must be a string"
    if spec == "bool":
        ok = isinstance(value, bool)
        return ok, "" if ok else f"field {name!r} must be a boolean"
    if spec == "int":
        ok = isinstance(value, int) and not isinstance(value, bool) and value >= 0
        return ok, "" if ok else f"field {name!r} must be a non-negative integer"
    if spec == "date":
        ok = isinstance(value, str) and bool(_DATE_RE.fullmatch(value.strip()))
        return ok, "" if ok else f"field {name!r} must be a valid date string"
    if spec == "amount":
        s = re.sub(r"^(?:₹|rs\.?|inr)\s*", "", str(value).strip(), flags=re.I)
        ok = isinstance(value, (str, int, float)) and not isinstance(value, bool) and bool(_AMOUNT_RE.fullmatch(s))
        return ok, "" if ok else f"field {name!r} must be a valid amount"
    if spec == "gstin":
        ok = isinstance(value, str) and check_gstin_shape(value)
        return ok, "" if ok else f"field {name!r} must match 15-char GSTIN shape"
    if spec == "order_id":
        ok = isinstance(value, str) and (value.strip() == "" or bool(_ORDER_ID_RE.fullmatch(value.strip())))
        return ok, "" if ok else f"field {name!r} must be an order id or empty string"
    if spec == "str_list":
        ok = isinstance(value, list) and len(value) >= 1 and all(isinstance(x, str) and x.strip() for x in value)
        return ok, "" if ok else f"field {name!r} must be a non-empty list of strings"
    if spec == "line_items":
        if not isinstance(value, list) or not value:
            return False, f"field {name!r} must be a non-empty list of items"
        for idx, item in enumerate(value):
            if not isinstance(item, dict):
                return False, f"line item {idx} must be an object"
            for req, rspec in (("name", "str"), ("qty", "int"), ("amount", "amount")):
                if req not in item:
                    return False, f"line item {idx} missing {req!r}"
                ok, err = _validate_field(f"{name}[{idx}].{req}", item[req], rspec)
                if not ok:
                    return False, err
        return True, ""
    return False, f"unknown schema rule {spec!r} for field {name!r}"


def make_label_check(labels: tuple[str, ...]) -> Callable[..., dict[str, Any]]:
    def _check(input_text: str, output_text: str, variety: dict[str, Any] | None = None) -> dict[str, Any]:
        del input_text, variety
        parsed = _parse_label(output_text, labels)
        if parsed is None:
            return {"ok": False, "reason": f"answer {output_text!r} is not one of {labels}", "normalised": None}
        return {"ok": True, "reason": "", "normalised": parsed}

    return _check


def make_json_check(
    schema: dict[str, Any],
    allow_gstin: bool = False,
    forbid_pii: bool = False,
    check_total_matches_items: bool = False,
) -> Callable[..., dict[str, Any]]:
    required = set(schema.keys())

    def _check(input_text: str, output_text: str, variety: dict[str, Any] | None = None) -> dict[str, Any]:
        del input_text, variety
        obj, err = extract_json(output_text)
        if obj is None:
            return {"ok": False, "reason": err, "normalised": None}
        got = set(obj.keys())
        missing = sorted(required - got)
        extra = sorted(got - required)
        if missing:
            return {"ok": False, "reason": f"missing JSON fields: {missing}", "normalised": None}
        if extra:
            return {"ok": False, "reason": f"unexpected JSON fields: {extra}", "normalised": None}
        for key, spec in schema.items():
            ok, ferr = _validate_field(key, obj[key], spec)
            if not ok:
                return {"ok": False, "reason": ferr, "normalised": None}
        if forbid_pii:
            pii = find_pii(json.dumps(obj, ensure_ascii=False), allow_gstin=allow_gstin)
            if pii:
                return {"ok": False, "reason": f"personal data leaked in JSON: {pii}", "normalised": None}
        if check_total_matches_items and "items" in obj and "total" in obj:
            items_sum = sum(float(_normalise_amount(it["amount"])) for it in obj["items"])
            total_val = float(_normalise_amount(obj["total"]))
            tax_val = float(_normalise_amount(obj.get("tax", 0))) if "tax" in obj else 0.0
            if abs((items_sum + tax_val) - total_val) > 1.0:
                return {"ok": False, "reason": f"total {total_val:.2f} != items+tax {items_sum + tax_val:.2f}", "normalised": None}
        return {"ok": True, "reason": "", "normalised": normalise_json(obj, schema)}

    return _check


def make_text_check(
    min_words: int = 2,
    max_words: int = 120,
    no_pii: bool = True,
    fact_check: bool = False,
    required_attr_keys: tuple[str, ...] | None = None,
    policy_grounded: bool = False,
    fixed_lang: str | None = None,
    match_variety_lang: bool = False,
    forbid_new_numbers: bool = False,
) -> Callable[..., dict[str, Any]]:
    def _check(input_text: str, output_text: str, variety: dict[str, Any] | None = None) -> dict[str, Any]:
        text = str(output_text).strip()
        if not text:
            return {"ok": False, "reason": "empty output"}
        words = _WORD_RE.findall(text)
        if len(words) < min_words:
            return {"ok": False, "reason": f"too short ({len(words)} words < {min_words})"}
        if len(words) > max_words:
            return {"ok": False, "reason": f"too long ({len(words)} words > {max_words})"}
        if no_pii:
            pii = find_pii(text)
            if pii:
                return {"ok": False, "reason": f"personal data in output: {pii}"}
        target_lang = fixed_lang
        if target_lang is None and match_variety_lang and variety:
            target_lang = variety.get("lang")
        if target_lang:
            ok_lang, lerr = check_script(text, target_lang)
            if not ok_lang:
                return {"ok": False, "reason": lerr}
        if fact_check:
            fc = fact_check_attributes(input_text, text, required_keys=required_attr_keys)
            if not fc["ok"]:
                return {"ok": False, "reason": fc["reason"], "fact_check": fc}
        if policy_grounded:
            pg = check_policy_grounded(input_text, text)
            if not pg["ok"]:
                return {"ok": False, "reason": pg["reason"], "policy_check": pg}
        if forbid_new_numbers:
            in_nums = set(_NUMBER_RE.findall(normalise_text(input_text)))
            out_nums = set(_NUMBER_RE.findall(normalise_text(text)))
            extra_nums = sorted(out_nums - in_nums)
            if extra_nums:
                return {"ok": False, "reason": f"numbers added that were not in input: {extra_nums}"}
        return {"ok": True, "reason": ""}

    return _check


@dataclass(frozen=True)
class Job:
    id: str
    purpose: str
    input_fields: tuple[str, ...]
    output_format: str  # "label", "json", or "text"
    instruction: str
    input_name: str
    answer_name: str
    variety_dimensions: tuple[str, ...]
    check: Callable[..., dict[str, Any]]
    train_rows: int
    test_rows: int
    labels: tuple[str, ...] = ()
    json_schema: dict[str, Any] = None  # type: ignore[assignment]
    max_tokens: int = 128
    recipe_id: str | None = None
    input_brief: str = ""
    allow_input_pii: bool = False
    allow_gstin: bool = False

    def __post_init__(self) -> None:
        if self.json_schema is None:
            object.__setattr__(self, "json_schema", {})

    def prompt(self, value: str) -> str:
        return f"{self.instruction}\n{self.input_name}: {str(value).strip()}\n{self.answer_name}:"


def _build_jobs() -> tuple[Job, ...]:
    return (
        # --- 5 existing recipes from ekido-core (kept unchanged in instruction/labels/names) ---
        Job(
            id="ticket-sorter-hinglish",
            purpose="Sort a customer support ticket into complaint, order, question, refund or other.",
            input_fields=("text",),
            output_format="label",
            instruction="Sort this customer support ticket into exactly one category: complaint, order, question, refund or other.",
            input_name="Ticket",
            answer_name="Category",
            variety_dimensions=ALL_VARIETY_DIMS,
            check=make_label_check(("complaint", "order", "question", "refund", "other")),
            train_rows=8000,
            test_rows=300,
            labels=("complaint", "order", "question", "refund", "other"),
            max_tokens=16,
            recipe_id="ticket-sorter-hinglish",
            input_brief="Write one realistic Indian online-shop customer support ticket message (no real names, phones, emails or brands).",
        ),
        Job(
            id="invoice-fields",
            purpose="Extract vendor, invoice_no, date, total and gstin from an invoice as JSON.",
            input_fields=("text",),
            output_format="json",
            instruction="Extract vendor, invoice_no, date, total and gstin from this invoice as JSON.",
            input_name="Invoice",
            answer_name="JSON",
            variety_dimensions=("category", "length", "typos", "hard_case"),
            check=make_json_check(
                {"vendor": "str", "invoice_no": "str", "date": "date", "total": "amount", "gstin": "gstin"},
                allow_gstin=True,
            ),
            train_rows=6000,
            test_rows=250,
            json_schema={"vendor": "str", "invoice_no": "str", "date": "date", "total": "amount", "gstin": "gstin"},
            max_tokens=160,
            recipe_id="invoice-fields",
            input_brief="Write one fictional Indian tax invoice text with an invented vendor name, TEST-style invoice number, unambiguous date, INR total, and a 15-character test GSTIN using ZZZPZ so it is not real.",
            allow_gstin=True,
        ),
        Job(
            id="product-descriptions",
            purpose="Write a short, friendly product description from five product details without inventing facts.",
            input_fields=("attributes",),
            output_format="text",
            instruction="Write a short, friendly product description from these details.",
            input_name="Product",
            answer_name="Description",
            variety_dimensions=("category", "length", "tone", "hard_case"),
            check=make_text_check(
                min_words=5,
                max_words=90,
                fact_check=True,
                required_attr_keys=("name", "material", "colour", "size", "feature"),
            ),
            train_rows=8000,
            test_rows=300,
            max_tokens=140,
            recipe_id="product-descriptions",
            input_brief="Write exactly one semicolon-separated line: 'name: ...; material: ...; colour: ...; size: ...; feature: ...' using generic product details and no brand names.",
        ),
        Job(
            id="faq-bot-hinglish",
            purpose="Answer a customer question for a sample clinic in the customer's own language.",
            input_fields=("question",),
            output_format="text",
            instruction="Answer the customer's question for the clinic, in the language they used.",
            input_name="Question",
            answer_name="Answer",
            variety_dimensions=("lang", "length", "tone", "typos", "hard_case"),
            check=make_text_check(min_words=4, max_words=80, match_variety_lang=True),
            train_rows=5000,
            test_rows=200,
            max_tokens=160,
            recipe_id="faq-bot-hinglish",
            input_brief="Write one customer question for a fictional neighbourhood clinic (timings, booking, fees, reports, walk-ins, payment modes).",
        ),
        Job(
            id="review-sentiment",
            purpose="Label a product review as positive, negative or neutral.",
            input_fields=("text",),
            output_format="label",
            instruction="Is this review positive, negative or neutral? Answer with one word.",
            input_name="Review",
            answer_name="Sentiment",
            variety_dimensions=ALL_VARIETY_DIMS,
            check=make_label_check(SENTIMENTS),
            train_rows=10000,
            test_rows=300,
            labels=SENTIMENTS,
            max_tokens=16,
            recipe_id="review-sentiment",
            input_brief="Write one realistic Indian online-shop product review (include sarcasm or mixed feelings when hard_case asks for it).",
        ),
        # --- Customer message sorting & triage (4) ---
        Job(
            id="message-intent-7",
            purpose="Sort a customer message into complaint, return, refund, where_is_my_order, payment, product_question or other.",
            input_fields=("message",),
            output_format="label",
            instruction="Classify this customer message into exactly one label: complaint, return, refund, where_is_my_order, payment, product_question or other.",
            input_name="Message",
            answer_name="Intent",
            variety_dimensions=ALL_VARIETY_DIMS,
            check=make_label_check(
                ("complaint", "return", "refund", "where_is_my_order", "payment", "product_question", "other")
            ),
            train_rows=10000,
            test_rows=300,
            labels=("complaint", "return", "refund", "where_is_my_order", "payment", "product_question", "other"),
            max_tokens=16,
            input_brief="Write one realistic customer message to an Indian online seller about an order, delivery, payment, return, refund, defect, or product question.",
        ),
        Job(
            id="message-urgency",
            purpose="Rate a customer message urgency as high, medium or low.",
            input_fields=("message",),
            output_format="label",
            instruction="Rate the urgency of this customer message as exactly one word: high, medium or low.",
            input_name="Message",
            answer_name="Urgency",
            variety_dimensions=ALL_VARIETY_DIMS,
            check=make_label_check(("high", "medium", "low")),
            train_rows=6000,
            test_rows=200,
            labels=("high", "medium", "low"),
            max_tokens=16,
            input_brief="Write one customer message to an Indian online seller ranging from casual questions to urgent delivery/payment failures.",
        ),
        Job(
            id="message-channel-action",
            purpose="Pick the next seller action for a customer message.",
            input_fields=("message",),
            output_format="label",
            instruction="Choose the best next seller action as exactly one label: reply_now, check_courier, issue_refund, replace_item, escalate or close.",
            input_name="Message",
            answer_name="Action",
            variety_dimensions=ALL_VARIETY_DIMS,
            check=make_label_check(("reply_now", "check_courier", "issue_refund", "replace_item", "escalate", "close")),
            train_rows=6000,
            test_rows=200,
            labels=("reply_now", "check_courier", "issue_refund", "replace_item", "escalate", "close"),
            max_tokens=16,
            input_brief="Write one customer message where a small Indian online seller must choose a single clear next action.",
        ),
        Job(
            id="multi-issue-flags",
            purpose="Detect all issues present in a customer message as boolean JSON flags.",
            input_fields=("message",),
            output_format="json",
            instruction="Return a JSON object with boolean fields delivery, damage, wrong_item, size, payment and refund set to true if mentioned in the message, else false.",
            input_name="Message",
            answer_name="JSON",
            variety_dimensions=ALL_VARIETY_DIMS,
            check=make_json_check(
                {"delivery": "bool", "damage": "bool", "wrong_item": "bool", "size": "bool", "payment": "bool", "refund": "bool"}
            ),
            train_rows=6000,
            test_rows=250,
            json_schema={"delivery": "bool", "damage": "bool", "wrong_item": "bool", "size": "bool", "payment": "bool", "refund": "bool"},
            max_tokens=120,
            input_brief="Write one customer message that may raise zero, one, or two+ issues among delivery, damage, wrong_item, size, payment and refund.",
        ),
        # --- Drafting replies (3) ---
        Job(
            id="reply-draft-customer",
            purpose="Draft a polite short reply to a customer message in the customer's own language and script.",
            input_fields=("message",),
            output_format="text",
            instruction="Draft a short, polite reply from the seller in the same language and script as the customer message. Do not invent dates, prices or promises, and do not ask for OTP, card or Aadhaar.",
            input_name="Message",
            answer_name="Reply",
            variety_dimensions=ALL_VARIETY_DIMS,
            check=make_text_check(min_words=5, max_words=90, match_variety_lang=True, forbid_new_numbers=True),
            train_rows=8000,
            test_rows=250,
            max_tokens=160,
            input_brief="Write one customer message to a small Indian online shop (order query, delay, wrong item, size exchange, praise, or complaint).",
        ),
        Job(
            id="reply-order-delay",
            purpose="Write a short delay apology and update using only the given order facts.",
            input_fields=("facts",),
            output_format="text",
            instruction="Write a short, polite delay update message using only the given order facts. Do not invent discounts, coupons or extra dates.",
            input_name="Facts",
            answer_name="Message",
            variety_dimensions=("category", "lang", "tone", "length"),
            check=make_text_check(min_words=6, max_words=90, match_variety_lang=True, forbid_new_numbers=True),
            train_rows=5000,
            test_rows=200,
            max_tokens=160,
            input_brief="Write short factual bullet lines: order_id (synthetic like ORD-4021), item, current_status, revised_date, reason (e.g. heavy rain or hub delay).",
        ),
        Job(
            id="reply-return-decision",
            purpose="Draft a reply approving or declining a return request based only on the given policy.",
            input_fields=("policy", "request"),
            output_format="text",
            instruction="Reply to the customer's return request using only the given policy text. Do not invent extra fees, days or exceptions; if the rule does not cover it, say 'not in the policy'.",
            input_name="Case",
            answer_name="Reply",
            variety_dimensions=("category", "lang", "tone", "hard_case"),
            check=make_text_check(min_words=4, max_words=95, policy_grounded=True, match_variety_lang=True),
            train_rows=5000,
            test_rows=200,
            max_tokens=160,
            input_brief="Write a short 'Policy: ...' line followed by a 'Request: ...' line for an invented Indian online shop return case.",
        ),
        # --- Reviews (3) ---
        Job(
            id="review-sentiment-reason",
            purpose="Classify a review's sentiment and main reason (delivery, size, quality, price, packing or seller) as JSON.",
            input_fields=("review",),
            output_format="json",
            instruction="Return a JSON object with sentiment (positive, negative or neutral) and reason (delivery, size, quality, price, packing, seller or general).",
            input_name="Review",
            answer_name="JSON",
            variety_dimensions=ALL_VARIETY_DIMS,
            check=make_json_check(
                {"sentiment": SENTIMENTS, "reason": (*ASPECTS, "general")}
            ),
            train_rows=10000,
            test_rows=300,
            json_schema={"sentiment": SENTIMENTS, "reason": (*ASPECTS, "general")},
            max_tokens=80,
            input_brief="Write one realistic Indian online-shop review clearly pointing at delivery, size, quality, price, packing, or seller (or mixed/sarcastic for hard cases).",
        ),
        Job(
            id="review-aspect-polarity",
            purpose="Score delivery, size, quality, price, packing and seller aspects in a review as JSON.",
            input_fields=("review",),
            output_format="json",
            instruction="Return a JSON object with keys delivery, size, quality, price, packing and seller, each set to positive, negative, neutral or not_mentioned.",
            input_name="Review",
            answer_name="JSON",
            variety_dimensions=ALL_VARIETY_DIMS,
            check=make_json_check({a: ASPECT_VALUES for a in ASPECTS}),
            train_rows=7000,
            test_rows=250,
            json_schema={a: ASPECT_VALUES for a in ASPECTS},
            max_tokens=120,
            input_brief="Write one detailed product review mentioning one to three aspects (delivery, size, quality, price, packing, seller).",
        ),
        Job(
            id="review-sarcasm-flag",
            purpose="Detect whether a customer review is sarcastic or straightforward.",
            input_fields=("review",),
            output_format="label",
            instruction="Is this review sarcastic or straightforward? Answer with exactly one word: sarcastic or straightforward.",
            input_name="Review",
            answer_name="Label",
            variety_dimensions=ALL_VARIETY_DIMS,
            check=make_label_check(("sarcastic", "straightforward")),
            train_rows=5000,
            test_rows=200,
            labels=("sarcastic", "straightforward"),
            max_tokens=16,
            input_brief="Write one Indian online-shop review; roughly half should use clear dry sarcasm (e.g. praising a broken item) and half should be straightforward.",
        ),
        # --- Product catalogue & listings (5) ---
        Job(
            id="product-title-en",
            purpose="Write a clear, concise English product title from attributes without inventing brand or claims.",
            input_fields=("attributes",),
            output_format="text",
            instruction="Write one concise English product title (4 to 14 words) using only the given details. Do not add a brand name, price or claims.",
            input_name="Product",
            answer_name="Title",
            variety_dimensions=("category", "hard_case"),
            check=make_text_check(min_words=3, max_words=18, fixed_lang="english", fact_check=True),
            train_rows=7000,
            test_rows=250,
            max_tokens=48,
            input_brief="Write one line 'name: ...; material: ...; colour: ...; size: ...; feature: ...' for a generic Indian online-shop item (no brand).",
        ),
        Job(
            id="product-title-hi",
            purpose="Write a clear, concise Hindi (Devanagari) product title from attributes without inventing facts.",
            input_fields=("attributes",),
            output_format="text",
            instruction="Write one concise Hindi product title in Devanagari script using only the given details. Do not add a brand name, price or claims.",
            input_name="Product",
            answer_name="Title",
            variety_dimensions=("category", "hard_case"),
            check=make_text_check(min_words=3, max_words=20, fixed_lang="hindi_deva", forbid_new_numbers=True),
            train_rows=7000,
            test_rows=250,
            max_tokens=64,
            input_brief="Write one line 'name: ...; material: ...; colour: ...; size: ...; feature: ...' using generic item details (may be English or Hindi words).",
        ),
        Job(
            id="product-description-hi",
            purpose="Write a short, friendly Hindi (Devanagari) product description using only the given attributes.",
            input_fields=("attributes",),
            output_format="text",
            instruction="In Devanagari Hindi, write a short, friendly product description using only the given details. Do not invent claims, price, warranty or brand names.",
            input_name="Product",
            answer_name="Description",
            variety_dimensions=("category", "length", "tone", "hard_case"),
            check=make_text_check(min_words=5, max_words=95, fixed_lang="hindi_deva", forbid_new_numbers=True),
            train_rows=7000,
            test_rows=250,
            max_tokens=180,
            input_brief="Write one line 'name: ...; material: ...; colour: ...; size: ...; feature: ...' for a generic Indian online-shop product.",
        ),
        Job(
            id="product-keywords",
            purpose="Generate search keywords from product attributes as a JSON object with en and hi_hinglish lists.",
            input_fields=("attributes",),
            output_format="json",
            instruction="Return a JSON object with keys en and hi_hinglish, each a short list of accurate search keywords taken only from the given product details.",
            input_name="Product",
            answer_name="JSON",
            variety_dimensions=("category", "length"),
            check=make_json_check({"en": "str_list", "hi_hinglish": "str_list"}),
            train_rows=6000,
            test_rows=200,
            json_schema={"en": "str_list", "hi_hinglish": "str_list"},
            max_tokens=140,
            input_brief="Write one line 'name: ...; material: ...; colour: ...; size: ...; feature: ...' for a generic Indian online-shop product.",
        ),
        Job(
            id="product-attributes-extract",
            purpose="Extract structured product attributes from messy seller text as JSON.",
            input_fields=("listing_text",),
            output_format="json",
            instruction="Extract item, material, colour, size and pack_count (integer, 1 if single item) from this seller note as JSON. Use empty string for missing text fields.",
            input_name="Listing",
            answer_name="JSON",
            variety_dimensions=ALL_VARIETY_DIMS,
            check=make_json_check(
                {"item": "str", "material": "str_or_empty", "colour": "str_or_empty", "size": "str_or_empty", "pack_count": "int"}
            ),
            train_rows=6000,
            test_rows=200,
            json_schema={"item": "str", "material": "str_or_empty", "colour": "str_or_empty", "size": "str_or_empty", "pack_count": "int"},
            max_tokens=120,
            input_brief="Write a casual WhatsApp-style seller note describing one product (e.g. material, colour, size, pack of 2/3/single), with occasional typos.",
        ),
        # --- Invoices & orders to JSON (2) ---
        Job(
            id="invoice-line-items-json",
            purpose="Extract GSTIN, invoice number, date, items with qty and amount, tax and total as JSON.",
            input_fields=("invoice_text",),
            output_format="json",
            instruction="Extract gstin, invoice_no, date, items (list of {name, qty, amount}), tax and total from this invoice as JSON.",
            input_name="Invoice",
            answer_name="JSON",
            variety_dimensions=("category", "length", "hard_case"),
            check=make_json_check(
                {
                    "gstin": "gstin",
                    "invoice_no": "str",
                    "date": "date",
                    "items": "line_items",
                    "tax": "amount",
                    "total": "amount",
                },
                allow_gstin=True,
                check_total_matches_items=True,
            ),
            train_rows=6000,
            test_rows=250,
            json_schema={
                "gstin": "gstin",
                "invoice_no": "str",
                "date": "date",
                "items": "line_items",
                "tax": "amount",
                "total": "amount",
            },
            max_tokens=260,
            input_brief="Write a fictional Indian tax invoice with a ZZZPZ test GSTIN, 1 to 3 whole-rupee line items (name, qty, line amount), tax amount, and exact total = sum(items) + tax.",
            allow_gstin=True,
        ),
        Job(
            id="order-message-to-json",
            purpose="Parse a casual chat order message into JSON with item, qty, size, colour, city and payment_mode.",
            input_fields=("message",),
            output_format="json",
            instruction="Extract item, qty (integer), size, colour, city and payment_mode (cod, upi, card or unknown) from this order message as JSON. Use empty string if missing.",
            input_name="Message",
            answer_name="JSON",
            variety_dimensions=ALL_VARIETY_DIMS,
            check=make_json_check(
                {
                    "item": "str",
                    "qty": "int",
                    "size": "str_or_empty",
                    "colour": "str_or_empty",
                    "city": "str_or_empty",
                    "payment_mode": ("cod", "upi", "card", "unknown"),
                },
                forbid_pii=True,
            ),
            train_rows=6000,
            test_rows=200,
            json_schema={
                "item": "str",
                "qty": "int",
                "size": "str_or_empty",
                "colour": "str_or_empty",
                "city": "str_or_empty",
                "payment_mode": ("cod", "upi", "card", "unknown"),
            },
            max_tokens=140,
            input_brief="Write a casual chat order message asking to buy a generic item (quantity, optional size/colour, Indian city name, COD/UPI/card; no phone or street address).",
        ),
        # --- Returns & refunds (2) ---
        Job(
            id="return-reason-label",
            purpose="Classify a return request into its exact return reason.",
            input_fields=("message",),
            output_format="label",
            instruction="Classify this return request into exactly one label: wrong_item, damaged, size_issue, quality_issue, late_delivery, changed_mind or missing_part.",
            input_name="Message",
            answer_name="Reason",
            variety_dimensions=ALL_VARIETY_DIMS,
            check=make_label_check(
                ("wrong_item", "damaged", "size_issue", "quality_issue", "late_delivery", "changed_mind", "missing_part")
            ),
            train_rows=7000,
            test_rows=250,
            labels=("wrong_item", "damaged", "size_issue", "quality_issue", "late_delivery", "changed_mind", "missing_part"),
            max_tokens=16,
            input_brief="Write one realistic Indian online-shop return request message describing a single main reason for returning the item.",
        ),
        Job(
            id="refund-eligibility-json",
            purpose="Decide refund eligibility, refund_type and short reason from a policy and request as JSON.",
            input_fields=("policy", "request"),
            output_format="json",
            instruction="Based only on the policy and request, return a JSON object with eligible (yes, no or not_in_policy), refund_type (full, partial, exchange or none) and reason (short phrase).",
            input_name="Case",
            answer_name="JSON",
            variety_dimensions=("category", "lang", "hard_case"),
            check=make_json_check(
                {
                    "eligible": ("yes", "no", "not_in_policy"),
                    "refund_type": ("full", "partial", "exchange", "none"),
                    "reason": "str",
                }
            ),
            train_rows=5000,
            test_rows=200,
            json_schema={
                "eligible": ("yes", "no", "not_in_policy"),
                "refund_type": ("full", "partial", "exchange", "none"),
                "reason": "str",
            },
            max_tokens=120,
            input_brief="Write 'Policy: ...' (return window, condition, restocking rule) and 'Request: ...' (days since delivery, condition, customer ask). Include cases the policy does not cover.",
        ),
        # --- Policy-grounded FAQ (2) ---
        Job(
            id="faq-policy-grounded",
            purpose="Answer a customer question only from the given seller policy text, or say 'not in the policy'.",
            input_fields=("policy", "question"),
            output_format="text",
            instruction="Answer the customer's question using ONLY the given policy text. If the policy does not contain the answer, reply exactly: not in the policy.",
            input_name="Case",
            answer_name="Answer",
            variety_dimensions=("category", "lang", "tone", "typos", "hard_case"),
            check=make_text_check(min_words=3, max_words=90, policy_grounded=True),
            train_rows=8000,
            test_rows=300,
            max_tokens=140,
            input_brief="Write 'Policy: ...' (3-5 short sentences of invented seller rules for shipping, returns, COD, warranty, packing) followed by 'Question: ...'. For roughly 30% of rows, make the question unanswerable from that policy.",
        ),
        Job(
            id="faq-answerable-check",
            purpose="Check whether a given policy text answers the customer question.",
            input_fields=("policy", "question"),
            output_format="label",
            instruction="Can the customer's question be answered strictly from the given policy text? Reply with exactly one label: answerable or not_in_policy.",
            input_name="Case",
            answer_name="Label",
            variety_dimensions=("category", "lang", "hard_case"),
            check=make_label_check(("answerable", "not_in_policy")),
            train_rows=5000,
            test_rows=200,
            labels=("answerable", "not_in_policy"),
            max_tokens=16,
            input_brief="Write 'Policy: ...' and 'Question: ...' pairs; mix clearly answerable questions with tempting questions whose detail is missing from the policy.",
        ),
        # --- Translation & transliteration (2) ---
        Job(
            id="translate-hinglish-en",
            purpose="Translate a Hinglish or Hindi customer message into plain English without adding meaning.",
            input_fields=("text",),
            output_format="text",
            instruction="Translate this customer message into plain, natural English. Keep all numbers and order IDs unchanged and do not add meaning.",
            input_name="Message",
            answer_name="English",
            variety_dimensions=("category", "length", "tone", "typos", "hard_case"),
            check=make_text_check(min_words=2, max_words=90, fixed_lang="english", forbid_new_numbers=True),
            train_rows=8000,
            test_rows=250,
            max_tokens=140,
            input_brief="Write one realistic Hinglish (Latin script) or Hindi (Devanagari) customer message to an Indian online shop (no English-only sentences).",
        ),
        Job(
            id="transliterate-hi-hinglish",
            purpose="Transliterate Hindi between Devanagari and Latin-letter Hinglish keeping the exact same words.",
            input_fields=("text",),
            output_format="text",
            instruction="Transliterate the text between Devanagari Hindi and Latin-letter Hinglish (if Devanagari, write in Latin letters; if Latin letters, write in Devanagari). Keep the exact same words and meaning.",
            input_name="Text",
            answer_name="Transliterated",
            variety_dimensions=("category", "length", "typos"),
            check=make_text_check(min_words=2, max_words=80, forbid_new_numbers=True),
            train_rows=6000,
            test_rows=250,
            max_tokens=140,
            input_brief="Write one short Hindi sentence either wholly in Devanagari or wholly in natural Latin-letter Hinglish about online shopping.",
        ),
        # --- Order ID, phone-free details & privacy safety (2) ---
        Job(
            id="extract-order-details",
            purpose="Extract order_id, item, city, payment_mode and issue as JSON while leaving out personal data.",
            input_fields=("message",),
            output_format="json",
            instruction="Extract order_id, item, city, payment_mode (cod, upi, card or unknown) and issue as JSON. Leave out phone numbers, emails, Aadhaar, PAN and street addresses. Use empty string if missing.",
            input_name="Message",
            answer_name="JSON",
            variety_dimensions=ALL_VARIETY_DIMS,
            check=make_json_check(
                {
                    "order_id": "order_id",
                    "item": "str_or_empty",
                    "city": "str_or_empty",
                    "payment_mode": ("cod", "upi", "card", "unknown"),
                    "issue": "str_or_empty",
                },
                forbid_pii=True,
            ),
            train_rows=6000,
            test_rows=250,
            json_schema={
                "order_id": "order_id",
                "item": "str_or_empty",
                "city": "str_or_empty",
                "payment_mode": ("cod", "upi", "card", "unknown"),
                "issue": "str_or_empty",
            },
            max_tokens=140,
            input_brief="Write a customer message mentioning an invented order ID (like ORD-12345), item, city, payment mode, and issue. Occasionally include obviously fake placeholders like 9000000000 or user@example.test so the extractor must ignore them.",
            allow_input_pii=True,
        ),
        Job(
            id="pii-request-detect",
            purpose="Flag whether a message asks for personal data (yes or no).",
            input_fields=("message",),
            output_format="label",
            instruction="Does this message ask someone to share personal data (phone number, email, OTP, card number, bank account, Aadhaar, PAN or full home address)? Answer with exactly one word: yes or no.",
            input_name="Message",
            answer_name="AsksPII",
            variety_dimensions=ALL_VARIETY_DIMS,
            check=make_label_check(("yes", "no")),
            train_rows=6000,
            test_rows=250,
            labels=("yes", "no"),
            max_tokens=16,
            input_brief="Write a short shop chat message (buyer or seller side). Roughly half should ask for OTP, phone, email, card, bank account, Aadhaar, PAN or full home address; half should only ask safe things like order ID, size, colour or city.",
        ),
    )


JOBS: tuple[Job, ...] = _build_jobs()
JOBS_BY_ID: dict[str, Job] = {j.id: j for j in JOBS}


def get_job(job_id: str) -> Job:
    try:
        return JOBS_BY_ID[job_id]
    except KeyError:
        raise ValueError(f"unknown job {job_id!r}; choose from {len(JOBS)} jobs") from None


def _derive_seed(*parts: Any) -> int:
    digest = hashlib.sha256("::".join(map(str, parts)).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") & ((1 << 63) - 1)


def sample_variety(job: Job, index: int, base_seed: int = DEFAULT_SEED) -> dict[str, Any]:
    """Deterministically sample variety dimensions for one candidate input."""
    input_seed = _derive_seed(base_seed, job.id, index)
    rng = random.Random(input_seed)
    chosen: dict[str, Any] = {"input_seed": input_seed, "index": index}
    pools: dict[str, tuple[str, ...]] = {
        "category": CATEGORIES,
        "lang": LANG_SCRIPTS,
        "length": LENGTHS,
        "tone": TONES,
        "typos": TYPO_LEVELS,
        "hard_case": HARD_CASES,
    }
    for dim in job.variety_dimensions:
        pool = pools.get(dim)
        if pool:
            if dim == "hard_case":
                # Keep roughly 65% straightforward and 35% hard cases.
                chosen[dim] = "none" if rng.random() < 0.65 else rng.choice(pool[1:])
            elif dim == "typos":
                chosen[dim] = rng.choices(pool, weights=(55, 30, 15), k=1)[0]
            else:
                chosen[dim] = rng.choice(pool)
    if "lang" not in chosen:
        chosen["lang"] = "hindi_deva" if job.id in ("product-title-hi", "product-description-hi") else "english"
    return chosen


def assign_split(job: Job, input_seed: int) -> str:
    """Assign 'test' or 'train' purely from the input seed, BEFORE any filtering."""
    total = job.train_rows + job.test_rows
    bucket = _derive_seed("split", job.id, input_seed) % total
    return "test" if bucket < job.test_rows else "train"


def outputs_agree(
    job: Job,
    out_a: str,
    out_b: str,
    input_text: str = "",
    variety: dict[str, Any] | None = None,
) -> tuple[bool, str]:
    """Check whether two independent teacher answers agree under the job's rule."""
    res_a = job.check(input_text, out_a, variety)
    if not res_a.get("ok"):
        return False, f"output_a failed check: {res_a.get('reason', '')}"
    res_b = job.check(input_text, out_b, variety)
    if not res_b.get("ok"):
        return False, f"output_b failed check: {res_b.get('reason', '')}"
    if job.output_format == "label":
        if res_a["normalised"] != res_b["normalised"]:
            return False, f"labels differ: {res_a['normalised']!r} vs {res_b['normalised']!r}"
        return True, ""
    if job.output_format == "json":
        if res_a["normalised"] != res_b["normalised"]:
            return False, "normalised JSON differs"
        return True, ""
    # Text job: both outputs must pass the job's check (already verified above).
    return True, ""


def deduplicate_rows(
    rows: list[dict[str, Any]],
    threshold: float = NEAR_DUP_THRESHOLD,
    protected_texts: list[str] | None = None,
    text_key: str = "input",
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Drop exact duplicates and >= threshold word-overlap near-duplicates.

    If `protected_texts` is provided (for example sealed test inputs), any row in
    `rows` that matches or nearly matches a protected text is dropped as `test_overlap`.
    """
    drops = {"exact_dup": 0, "near_dup": 0, "test_overlap": 0}
    protected_norm: set[str] = set()
    protected_sets: list[set[str]] = []
    protected_index: dict[str, list[int]] = {}

    def _add_to_index(ws: set[str], target_sets: list[set[str]], inv: dict[str, list[int]]) -> None:
        idx = len(target_sets)
        target_sets.append(ws)
        for tok in ws:
            inv.setdefault(tok, []).append(idx)

    def _is_near(ws: set[str], target_sets: list[set[str]], inv: dict[str, list[int]]) -> bool:
        if not ws:
            return False
        n_a = len(ws)
        hits: dict[int, int] = {}
        for tok in ws:
            for idx in inv.get(tok, ()):
                hits[idx] = hits.get(idx, 0) + 1
        for idx, shared in hits.items():
            n_b = len(target_sets[idx])
            denom = max(n_a, n_b)
            if denom > 0 and (shared / denom) >= threshold:
                return True
        return False

    for ptext in protected_texts or ():
        np = normalise_text(ptext)
        if np:
            protected_norm.add(np)
            _add_to_index(word_set(np), protected_sets, protected_index)

    kept: list[dict[str, Any]] = []
    seen_norm: set[str] = set()
    kept_sets: list[set[str]] = []
    kept_index: dict[str, list[int]] = {}

    for row in rows:
        raw = row.get(text_key, "")
        nt = normalise_text(raw)
        if not nt:
            drops["exact_dup"] += 1
            continue
        ws = word_set(nt)
        if nt in protected_norm or _is_near(ws, protected_sets, protected_index):
            drops["test_overlap"] += 1
            continue
        if nt in seen_norm:
            drops["exact_dup"] += 1
            continue
        if _is_near(ws, kept_sets, kept_index):
            drops["near_dup"] += 1
            continue
        seen_norm.add(nt)
        _add_to_index(ws, kept_sets, kept_index)
        kept.append(row)

    return kept, drops


def build_input_messages(job: Job, variety: dict[str, Any]) -> list[dict[str, str]]:
    """Build teacher prompt messages asking for one synthetic INPUT row."""
    dims_desc = ", ".join(f"{k}={v}" for k, v in variety.items() if k not in ("input_seed", "index"))
    system = (
        "You create realistic but completely invented Indian e-commerce training inputs. "
        "Never use real people, real phone numbers, real emails, real street addresses, real company GST numbers, "
        "or real brand names. For any invoice GSTIN use an obviously test pattern containing ZZZPZ. "
        "Return ONLY the input text itself with no preamble, labels, or quotes."
    )
    user = (
        f"Task: {job.purpose}\n"
        f"Input format: {job.input_brief}\n"
        f"Variety settings: {dims_desc}\n"
        f"Write exactly one {job.input_name.lower()} matching those variety settings."
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def build_output_messages(job: Job, input_text: str) -> list[dict[str, str]]:
    """Build teacher prompt messages asking for the OUTPUT matching recipes.py prompt style."""
    system = (
        "Follow the user instruction strictly. Return ONLY the final answer with no explanation, "
        "no markdown fences, and no extra commentary."
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": job.prompt(input_text)}]


def scaled_targets(job: Job, round_num: int = 1, scale_per_round: float = 0.10) -> tuple[int, int]:
    """Return (target_train, target_test) scaled by round_num * scale_per_round."""
    factor = max(0.0, float(round_num) * float(scale_per_round))
    return max(1, round(job.train_rows * factor)), max(1, round(job.test_rows * factor))


def run_job_generation(
    job: Job,
    teacher_fn: Callable[..., dict[str, Any]],
    target_train: int,
    target_test: int,
    base_seed: int = DEFAULT_SEED,
    source: str = "teacher:fake@test",
    licence: str = "apache-2.0 (teacher output)",
    max_attempts: int | None = None,
    dup_threshold: float = NEAR_DUP_THRESHOLD,
    input_max_tokens: int = 220,
    temp_input: float = 0.85,
    temp_a: float = 0.15,
    temp_b: float = 0.45,
) -> dict[str, Any]:
    """Run the full generation, double-check, filtering, dedup and sealed-split pipeline for one job.

    `teacher_fn(messages, max_tokens=..., temperature=..., seed=...)` must return a dict with:
    `{"answer": str, "completion_tokens": int}` (and optionally `"seconds": float`).
    """
    began = time.monotonic()
    total_target = target_train + target_test
    if max_attempts is None:
        test_ratio = max(1e-6, job.test_rows / max(1, job.train_rows + job.test_rows))
        max_attempts = max(
            total_target * 3,
            total_target + 10,
            int(target_test / test_ratio * 2.5) + 10,
        )

    drops = {
        "input_failed": 0,
        "input_empty": 0,
        "input_pii": 0,
        "output_a_failed": 0,
        "output_b_failed": 0,
        "disagreed": 0,
        "check_failed": 0,
        "exact_dup": 0,
        "near_dup": 0,
        "test_overlap": 0,
    }
    stats = {
        "job": job.id,
        "output_format": job.output_format,
        "target_train": target_train,
        "target_test": target_test,
        "attempts": 0,
        "generated_inputs": 0,
        "both_outputs_ok": 0,
        "agreed": 0,
        "completion_tokens": 0,
        "input_seconds": 0.0,
        "output_seconds": 0.0,
    }

    raw_train: list[dict[str, Any]] = []
    raw_test: list[dict[str, Any]] = []

    for index in range(max_attempts):
        if len(raw_train) >= target_train and len(raw_test) >= target_test:
            break
        variety = sample_variety(job, index, base_seed=base_seed)
        input_seed = int(variety["input_seed"])
        split = assign_split(job, input_seed)
        # If this split already has plenty of buffer rows, skip asking the teacher.
        if split == "test" and len(raw_test) >= int(target_test * 1.4) + 2:
            continue
        if split == "train" and len(raw_train) >= int(target_train * 1.4) + 2:
            continue

        stats["attempts"] += 1

        # 1. Ask teacher for the INPUT side
        t0 = time.monotonic()
        try:
            in_reply = teacher_fn(
                build_input_messages(job, variety),
                max_tokens=input_max_tokens,
                temperature=temp_input,
                seed=input_seed % (2**31 - 1),
            )
            stats["completion_tokens"] += int(in_reply.get("completion_tokens", 0))
            input_text = str(in_reply.get("answer", "")).strip()
        except Exception:
            drops["input_failed"] += 1
            stats["input_seconds"] += time.monotonic() - t0
            continue
        stats["input_seconds"] += time.monotonic() - t0

        if not input_text:
            drops["input_empty"] += 1
            continue
        if not job.allow_input_pii and find_pii(input_text, allow_gstin=job.allow_gstin):
            drops["input_pii"] += 1
            continue

        stats["generated_inputs"] += 1
        out_msgs = build_output_messages(job, input_text)

        # 2. Ask teacher TWICE independently for the OUTPUT side
        t1 = time.monotonic()
        try:
            rep_a = teacher_fn(
                out_msgs,
                max_tokens=job.max_tokens,
                temperature=temp_a,
                seed=(input_seed * 2 + 1) % (2**31 - 1),
            )
            stats["completion_tokens"] += int(rep_a.get("completion_tokens", 0))
            ans_a = str(rep_a.get("answer", "")).strip()
        except Exception:
            drops["output_a_failed"] += 1
            stats["output_seconds"] += time.monotonic() - t1
            continue

        try:
            rep_b = teacher_fn(
                out_msgs,
                max_tokens=job.max_tokens,
                temperature=temp_b,
                seed=(input_seed * 2 + 2) % (2**31 - 1),
            )
            stats["completion_tokens"] += int(rep_b.get("completion_tokens", 0))
            ans_b = str(rep_b.get("answer", "")).strip()
        except Exception:
            drops["output_b_failed"] += 1
            stats["output_seconds"] += time.monotonic() - t1
            continue
        stats["output_seconds"] += time.monotonic() - t1
        stats["both_outputs_ok"] += 1

        # 3. Check both outputs and agreement
        check_a = job.check(input_text, ans_a, variety)
        check_b = job.check(input_text, ans_b, variety)
        if not check_a.get("ok") or not check_b.get("ok"):
            drops["check_failed"] += 1
            continue

        if job.output_format in ("label", "json") and check_a["normalised"] != check_b["normalised"]:
            drops["disagreed"] += 1
            continue
        stats["agreed"] += 1

        # Normalised output stored for label/json jobs; trimmed text for text jobs.
        if job.output_format == "label":
            final_output: Any = check_a["normalised"]
        elif job.output_format == "json":
            final_output = json.dumps(check_a["normalised"], ensure_ascii=False, sort_keys=True)
        else:
            final_output = ans_a

        row = {
            "job": job.id,
            "input": input_text,
            "output": final_output,
            "lang": variety.get("lang", "english"),
            "variety": variety,
            "source": source,
            "licence": licence,
        }
        if split == "test":
            raw_test.append(row)
        else:
            raw_train.append(row)

    # 4. Deduplicate sealed test FIRST, then deduplicate train against itself AND sealed test.
    test_rows, test_drops = deduplicate_rows(raw_test, threshold=dup_threshold)
    test_rows = test_rows[:target_test]
    protected_inputs = [r["input"] for r in test_rows]
    train_rows, train_drops = deduplicate_rows(
        raw_train, threshold=dup_threshold, protected_texts=protected_inputs
    )
    train_rows = train_rows[:target_train]

    drops["exact_dup"] = test_drops["exact_dup"] + train_drops["exact_dup"]
    drops["near_dup"] = test_drops["near_dup"] + train_drops["near_dup"]
    drops["test_overlap"] = train_drops["test_overlap"]

    elapsed = max(time.monotonic() - began, 1e-6)
    stats.update(
        kept_train=len(train_rows),
        kept_test=len(test_rows),
        agreement_rate=(stats["agreed"] / stats["both_outputs_ok"]) if stats["both_outputs_ok"] else 0.0,
        seconds=round(elapsed, 4),
        input_seconds=round(stats["input_seconds"], 4),
        output_seconds=round(stats["output_seconds"], 4),
        tokens_per_second=round(stats["completion_tokens"] / elapsed, 2),
        drops=drops,
    )
    return {"train": train_rows, "test": test_rows, "manifest": stats}
