import math
import re
from typing import Iterable, Optional


STRIP_SUFFIX_RE = re.compile(
    r"(:? Season \d+|:? Part \d+|:? Volume \d+|:? Limited Series|:? Extended Version|:? Extended Cut).*",
    flags=re.IGNORECASE,
)
NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")
MULTISPACE_RE = re.compile(r"\s+")
STOPWORDS = {
    "a",
    "an",
    "and",
    "at",
    "for",
    "in",
    "of",
    "the",
    "to",
    "version",
}


def clean_title(title: str) -> str:
    return STRIP_SUFFIX_RE.sub("", str(title)).strip()


def title_variations(title: str) -> list[str]:
    base = clean_title(title)
    variations = [base]
    head = base.split(":")[0].strip()
    if head and head not in variations:
        variations.append(head)
    return variations


def normalize_title(title: str) -> str:
    title = NON_ALNUM_RE.sub(" ", str(title).lower())
    title = MULTISPACE_RE.sub(" ", title).strip()
    return title


def title_tokens(title: str) -> list[str]:
    return [tok for tok in normalize_title(title).split() if tok and tok not in STOPWORDS]


def token_jaccard(left: Iterable[str], right: Iterable[str]) -> float:
    left_set = set(left)
    right_set = set(right)
    if not left_set or not right_set:
        return 0.0
    return len(left_set & right_set) / len(left_set | right_set)


def extract_year(date_str: Optional[str]) -> Optional[int]:
    if not date_str:
        return None
    try:
        return int(str(date_str)[:4])
    except (TypeError, ValueError):
        return None


def score_candidate(
    query_title: str,
    candidate_title: str,
    query_year: Optional[int],
    candidate_year: Optional[int],
    same_media_type: bool,
) -> float:
    query_norm = normalize_title(query_title)
    cand_norm = normalize_title(candidate_title)
    query_tokens = title_tokens(query_title)
    cand_tokens = title_tokens(candidate_title)

    score = 0.0

    if query_norm == cand_norm:
        score += 120.0
    elif query_norm and cand_norm and (query_norm in cand_norm or cand_norm in query_norm):
        score += 70.0

    jaccard = token_jaccard(query_tokens, cand_tokens)
    score += 60.0 * jaccard

    if query_tokens and cand_tokens:
        shared_prefix = 0
        for left, right in zip(query_tokens, cand_tokens):
            if left != right:
                break
            shared_prefix += 1
        score += 8.0 * shared_prefix

    score += 10.0 if same_media_type else -15.0

    if query_year is not None and candidate_year is not None:
        diff = abs(query_year - candidate_year)
        if diff == 0:
            score += 18.0
        elif diff == 1:
            score += 10.0
        elif diff == 2:
            score += 2.0
        elif diff <= 5:
            score -= 12.0 * (diff - 2)
        else:
            score -= 50.0 + 8.0 * min(diff - 5, 5)

    return score


def is_plausible_match(
    query_title: str,
    candidate_title: str,
    query_year: Optional[int],
    candidate_year: Optional[int],
    score: float,
) -> bool:
    query_norm = normalize_title(query_title)
    cand_norm = normalize_title(candidate_title)
    jaccard = token_jaccard(title_tokens(query_title), title_tokens(candidate_title))

    if query_norm == cand_norm:
        title_ok = True
    elif query_norm and cand_norm and (query_norm in cand_norm or cand_norm in query_norm):
        title_ok = jaccard >= 0.45
    else:
        title_ok = jaccard >= 0.60

    if not title_ok:
        return False

    if query_year is not None and candidate_year is not None and abs(query_year - candidate_year) > 5:
        return False

    return score >= 55.0
