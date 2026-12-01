"""Shared helpers for the LLM familiarity check (fam01-fam03).

Only the standard library is used, so the scoring runs on any machine that runs the other scripts.
- norm / norm_title: make two spellings of the same name or title compare equal
- match_any: does any string the LLM gave match a true string (exact after normalising, or very close)?
- parse_type / parse_year / parse_countries: turn the LLM's free text into comparable values
"""
import re
import unicodedata
from difflib import SequenceMatcher

_PUNCT = re.compile(r"[^\w\s]", re.UNICODE)
_SPACE = re.compile(r"\s+")
_PAREN = re.compile(r"\s*[\(\[][^\)\]]*[\)\]]\s*")
_TITLE_TAIL = re.compile(r"\s+(ep|lp|single|deluxe|deluxe edition|remastered|remaster|bonus track version)$")
_YEAR = re.compile(r"(1\d{3}|20[0-3]\d)")

# Titles almost any artist could have; a match on these says nothing about the artist.
GENERIC_TITLES = {
    "greatest hits", "best of", "live", "demo", "demos", "untitled", "remixes", "the remixes", "singles",
    "collection", "anthology", "ep", "lp", "self titled", "debut", "unreleased", "intro", "outro", "home",
    "love", "christmas", "acoustic", "instrumentals", "b sides", "rarities", "hits", "essentials", "s t",
}

# Abbreviations and common English forms that MusicBrainz area names and aliases do not cover.
COUNTRY_ALIASES = {
    "usa": "US", "us": "US", "u s": "US", "u s a": "US", "united states of america": "US", "america": "US",
    "uk": "GB", "u k": "GB", "britain": "GB", "great britain": "GB", "united kingdom": "GB",
    "england": "GB", "scotland": "GB", "wales": "GB", "northern ireland": "GB",
    "south korea": "KR", "korea": "KR", "republic of korea": "KR", "north korea": "KP",
    "russia": "RU", "russian federation": "RU", "czech republic": "CZ", "czechia": "CZ",
    "holland": "NL", "netherlands": "NL", "uae": "AE", "ussr": "SU", "soviet union": "SU",
    "taiwan": "TW", "hong kong": "HK", "vietnam": "VN", "iran": "IR", "syria": "SY", "bolivia": "BO",
    "venezuela": "VE", "tanzania": "TZ", "moldova": "MD", "laos": "LA", "ivory coast": "CI",
}


def norm(s):
    """Lower-case, strip Latin accents and punctuation, '&' -> 'and', drop a leading 'the'.
    Only the Latin/Greek/Cyrillic accent block is stripped, so Japanese and Korean text survives intact."""
    if s is None:
        return ""
    s = unicodedata.normalize("NFKD", str(s))
    s = "".join(ch for ch in s if not ("̀" <= ch <= "ͯ"))
    s = unicodedata.normalize("NFC", s).casefold().replace("&", " and ")
    s = _SPACE.sub(" ", _PUNCT.sub(" ", s)).strip()
    return s[4:] if s.startswith("the ") else s


def norm_name(s):
    """Like norm, but drops bracketed notes first: 'Alex Christensen (alias)' -> 'alex christensen'."""
    return norm(_PAREN.sub(" ", str(s or "")))


def norm_title(s):
    """Like norm, but also drops '(Deluxe Edition)', '[Remastered]', ' - EP' and similar tails."""
    s = norm(_PAREN.sub(" ", str(s or "")))
    for _ in range(2):
        s = _TITLE_TAIL.sub("", s).strip()
    return s


def unswap_sort_name(sort_name):
    """MusicBrainz sort names look like 'Christensen, Alex'; turn that into 'Alex Christensen'."""
    if sort_name and sort_name.count(", ") == 1:
        last, first = sort_name.split(", ")
        return f"{first} {last}"
    return sort_name


def similar(a, b, thr=0.9, min_len=6):
    if not a or not b:
        return False
    if a == b:
        return True
    if min(len(a), len(b)) < min_len or abs(len(a) - len(b)) > max(2, len(a) // 5):
        return False
    return SequenceMatcher(None, a, b).ratio() >= thr


def match_any(given, truth, thr=0.9):
    """given: normalised strings from the LLM; truth: set of normalised true strings.
    Returns the first given string that equals a true string, or is at least 90% similar to one
    (only for strings of 6+ characters, so short words cannot match by accident). None if nothing matches."""
    given = [g for g in given if g and len(g) >= 2]
    for g in given:
        if g in truth:
            return g
    for g in given:
        if len(g) >= 6 and any(similar(g, t, thr) for t in truth):
            return g
    return None


def as_list(x, limit=5):
    if x is None:
        return []
    if isinstance(x, str):
        x = [p for p in re.split(r"[;,/]| and ", x) if p.strip()]
    if not isinstance(x, list):
        return []
    out = []
    for v in x:
        if isinstance(v, dict):  # some models answer [{"title": ...}]
            v = next((w for w in v.values() if isinstance(w, str)), None)
        if isinstance(v, (str, int, float)) and str(v).strip():
            out.append(str(v).strip())
    return out[:limit]


def as_bool(x):
    if isinstance(x, bool):
        return x
    if isinstance(x, str):
        return x.strip().lower() in ("true", "yes", "1")
    return bool(x) if isinstance(x, (int, float)) else False


def parse_type(s):
    s = norm(s)
    if not s:
        return None
    if any(w in s.split() for w in ("group", "band", "duo", "trio", "quartet", "orchestra", "choir", "ensemble", "collective")):
        return "group"
    if any(w in s.split() for w in ("person", "solo", "singer", "rapper", "producer", "dj", "composer", "musician", "songwriter", "individual")):
        return "person"
    return None


MB_TYPE = {"Person": "person", "Character": "person", "Group": "group", "Orchestra": "group", "Choir": "group"}


def parse_year(x):
    if isinstance(x, (int, float)) and 1000 <= int(x) <= 2039:
        return int(x)
    m = _YEAR.search(str(x or ""))
    return int(m.group(1)) if m else None


def parse_countries(s, lookup):
    """'Berlin, Germany' -> {'DE'}. Tries the whole string, then each comma/slash-separated part."""
    if not s:
        return set()
    parts = [str(s)] + re.split(r"[,/;()]| and ", str(s))
    codes = set()
    for p in parts:
        k = norm(p)
        if k in COUNTRY_ALIASES:
            codes.add(COUNTRY_ALIASES[k])
        elif k in lookup:
            codes.add(lookup[k])
    return codes


def genre_tokens(items):
    """'synth-pop', 'Electronic' -> {'synth', 'pop', 'electronic'}; overlap of these words is a loose genre match."""
    toks = set()
    for g in items:
        toks |= set(norm(g).replace("-", " ").split())
    return toks - {"music", "and", "of", "the", "new"}


def extract_json(text):
    """The answer should be pure JSON; tolerate ```json fences or extra words around it."""
    import json
    if not text:
        return None
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.I)
    cands = [t]
    m = re.search(r"\{.*\}", t, re.S)
    if m:
        cands.append(m.group(0))
    for c in cands:
        try:
            v = json.loads(c)
            if isinstance(v, dict):
                return v
        except Exception:
            pass
    return None
