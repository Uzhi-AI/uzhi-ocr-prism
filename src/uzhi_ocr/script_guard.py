"""Cross-lingual script consistency, degenerate-loop, and output hygiene guard for Uzhi-OCR.

Zero-dependency, linear-time O(N) two-pass page-level verification that preserves
Chinese, Japanese, Korean, and bilingual documents untouched while guarding
predominantly non-CJK pages against unexpected cross-script insertions,
separated/contiguous character repetition loops, and residual control/OTSL tags.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence
from typing import Any

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_HTML_TABLE_TAG_RE = re.compile(r"</?(?:table|thead|tbody|tfoot|tr|td|th|br|p|div|span)\b[^>]*>", re.IGNORECASE)
_HTML_CELL_SPLIT_RE = re.compile(r"</?(?:td|th|tr)\b[^>]*>", re.IGNORECASE)
_LATEX_CMD_RE = re.compile(r"\\[A-Za-z]+")
_LATEX_ARRAY_SPEC_RE = re.compile(r"\\begin\s*\{(?:array|tabular)\*?\}\s*\{[^}]*\}")
_LATEX_SPACE_RE = re.compile(r"\\(?:text\s*\{\s*\}|quad|qquad|hspace\s*\{[^}]*\}|[,;:!])")

# Hanzi + Hiragana/Katakana (CJK/Kana script group)
_CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
# Broad non-(Hanzi/Kana) script coverage: Latin (incl. accented/Vietnamese), Greek,
# Cyrillic, Armenian, Hebrew, Arabic/Persian, Indic, Thai/Lao, Georgian, and Hangul
# (Syllables + Jamo + Compatibility Jamo).
_NON_CJK_SCRIPT_RE = re.compile(
    r"[A-Za-z"
    r"\u00C0-\u024F"  # Latin Extended
    r"\u0370-\u03FF"  # Greek & Coptic
    r"\u0400-\u052F"  # Cyrillic
    r"\u0530-\u05FF"  # Armenian & Hebrew
    r"\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF"  # Arabic / Persian
    r"\u0900-\u0EFF"  # Indic, Thai & Lao
    r"\u10A0-\u10FF"  # Georgian
    r"\u1100-\u11FF"  # Hangul Jamo
    r"\u1E00-\u1FFF"  # Latin Extended Additional & Greek Extended
    r"\u3130-\u318F"  # Hangul Compatibility Jamo
    r"\uAC00-\uD7AF"  # Hangul Syllables
    r"\uFB50-\uFDFF\uFE70-\uFEFF]"  # Arabic Presentation Forms
)

_RESIDUAL_CONTROL_TAG_RE = re.compile(r"(?:\[IMAGE\]|<\|[A-Za-z_][A-Za-z0-9_.:/-]{1,39}\|>|<box:\s*-?\d+)")
_HANGUL_RE = re.compile(r"[\u1100-\u11FF\u3130-\u318F\uAC00-\uD7AF]")
_NON_HANGUL_NON_CJK_RE = re.compile(
    r"[A-Za-z\u00C0-\u024F\u0370-\u03FF\u0400-\u052F\u0530-\u05FF"
    r"\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF\u0900-\u0EFF\u10A0-\u10FF"
    r"\u1E00-\u1FFF\uFB50-\uFDFF\uFE70-\uFEFF]"
)
_RESIDUAL_OTSL_TAG_RE = re.compile(r"(?:<(?:fcel|ecel|lcel|ucel|xcel|ched)>|(?<!\[)<nl>)", re.IGNORECASE)
_NUMERIC_TOKEN_LOOP_RE = re.compile(r"\b(\d{2,6}(?:[-:/]\d{1,6})+)(?:\s+\1){7,}\b")
_UNREADABLE_SENTINEL_RE = re.compile(
    r"^\s*(?:[`*\"']\s*)?\[\s*UNREADABLE(?:[_\s-]*BLOCK|[_\s-]*REGION)?\s*\](?:\s*[`*\"'])?\s*$",
    re.IGNORECASE,
)
_UNREADABLE_PREFIX_RE = re.compile(
    r"^\s*(?:[`*\"']\s*)?\[\s*UNREADABLE(?:[_\s-]*BLOCK|[_\s-]*REGION)?\s*\](?:\s*[`*\"'])?",
    re.IGNORECASE,
)

# Degenerate repetition detectors (content-agnostic, HTML-table & LaTeX-safe)
_REPEAT_UNIT_RE = re.compile(r"(.{4,60}?)\1{5,}")
_REPEAT_TEMPLATE_RE = re.compile(r"(.{6,60}?)\1{14,}")
_SINGLE_LETTER_REPEAT_RE = re.compile(r"([^\W\d_])\1{9,}")
_SHORT_CJK_REPEAT_RE = re.compile(r"([\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]{2,3})\1{5,}")
# Repeated single Hanzi/Kana runs (contiguous or punctuation/space-separated);
# excludes Kana prolonged sound mark 'ー' (\u30fc) and middle dot '・' (\u30fb).
_SEPARATED_CJK_CHAR_REPEAT_RE = re.compile(
    r"([\u3041-\u3096\u30a1-\u30fa\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff])(?:[\s.,、，·。/|_-]{0,3}\1){5,}"
)
_DIGITS_NORM_RE = re.compile(r"[0-9\uff10-\uff19]+")

_TABLE_TYPES = frozenset({"table", "table_body", "table_otsl"})
_FORMULA_TYPES = frozenset({"formula", "equation", "interline_equation"})
_NON_CJK_MIN_SCRIPT_CHARS = 60
_NON_CJK_MAX_CJK_RATIO = 0.025
_COHERENT_HANZI_RUN_RE = re.compile(r"[\u4e00-\u9fff]{3,}")
_CJK_PUNCT_RE = re.compile(r"[\u3001\u3002\uff0c\uff1a\uff1b\uff08\uff09\u3010\u3011\u300a\u300b\uff01\uff1f]")


def has_coherent_bilingual_cjk(text: str) -> bool:
    """Return True when ``text`` contains a genuine coherent Chinese phrase/gloss (not isolated 1-2 char leakage or a loop)."""
    s = (text or "").strip()
    if not s:
        return False
    if detect_degenerate_loop(s) is not None:
        return False
    if _COHERENT_HANZI_RUN_RE.search(s):
        return True
    if _CJK_PUNCT_RE.search(s) and len(_CJK_RE.findall(s)) >= 2:
        return True
    return False

SCRIPT_FAITHFUL_RETRY_PROMPT = (
    "\nTranscribe ONLY the exact visible text in the image in its original "
    "script and language. Do not translate, do not invent characters from "
    "other languages, and output [UNREADABLE] if no legible text is present."
)


def build_script_faithful_retry_prompt(block_type: str = "text") -> str:
    """Build a concise script-faithful retry prompt for a Stage-2 crop."""
    btype = (block_type or "text").strip().lower()
    if btype in {"formula", "equation", "interline_equation"}:
        return (
            f"{SCRIPT_FAITHFUL_RETRY_PROMPT} "
            "Use standard LaTeX for mathematical expressions only."
        )
    if btype in {"code", "code_block"}:
        return (
            f"{SCRIPT_FAITHFUL_RETRY_PROMPT} "
            "Preserve indentation and code syntax verbatim."
        )
    if btype in _TABLE_TYPES:
        return (
            f"{SCRIPT_FAITHFUL_RETRY_PROMPT} "
            "Format the visible table faithfully as clean HTML."
        )
    return SCRIPT_FAITHFUL_RETRY_PROMPT


def is_unreadable_sentinel(text: str) -> bool:
    """Return True when ``text`` is empty, matches ``[UNREADABLE]``, or starts with ``[UNREADABLE]`` followed only by punctuation/numbers."""
    s = (text or "").strip()
    if not s:
        return True
    if _UNREADABLE_SENTINEL_RE.match(s):
        return True
    m_pref = _UNREADABLE_PREFIX_RE.match(s)
    if m_pref is not None:
        tail = s[m_pref.end() :].strip()
        if not tail or not any(ch.isalpha() for ch in tail):
            return True
    return False


def count_script_chars(text: str) -> tuple[int, int]:
    """Return ``(non_cjk_script_chars, cjk_kana_chars)`` after stripping HTML & LaTeX commands."""
    plain = _HTML_TAG_RE.sub(" ", text or "")
    plain = _LATEX_CMD_RE.sub(" ", plain)
    return len(_NON_CJK_SCRIPT_RE.findall(plain)), len(_CJK_RE.findall(plain))


def _count_hangul_vs_other_chars(text: str) -> tuple[int, int]:
    """Return ``(non_hangul_non_cjk_chars, hangul_chars)`` after stripping HTML tags and LaTeX macros."""
    s = (text or "").strip()
    if not s:
        return 0, 0
    plain = _LATEX_CMD_RE.sub(" ", _HTML_TAG_RE.sub(" ", s))
    return len(_NON_HANGUL_NON_CJK_RE.findall(plain)), len(_HANGUL_RE.findall(plain))


def detect_spurious_hangul_leakage(text: str, *, page_is_non_hangul: bool) -> str | None:
    """Detect localized spurious Korean Hangul hallucinated onto an overwhelmingly non-Korean page."""
    if not page_is_non_hangul:
        return None
    s = (text or "").strip()
    if not s:
        return None
    if len(_HANGUL_RE.findall(s)) >= 3:
        return "spurious_hangul_leakage"
    return None


def _infer_non_cjk_from_counts(
    counts: Sequence[tuple[int, int]],
    *,
    exclude_idx: int = -1,
    min_non_cjk_chars: int = _NON_CJK_MIN_SCRIPT_CHARS,
    max_cjk_ratio: float = _NON_CJK_MAX_CJK_RATIO,
) -> bool:
    """Infer whether a page is overwhelmingly non-(Hanzi/Kana) from per-block script counts.

    Prefers surrounding blocks (excluding ``exclude_idx``) so a single corrupted block
    cannot mask a non-CJK page, with whole-page fallback for single-block or
    dominant-block pages when surrounding blocks carry no meaningful CJK.
    """
    tot_nc = sum(c[0] for c in counts)
    tot_cj = sum(c[1] for c in counts)
    if 0 <= exclude_idx < len(counts):
        self_nc, self_cj = counts[exclude_idx]
    else:
        self_nc, self_cj = 0, 0

    other_nc = tot_nc - self_nc
    other_cj = tot_cj - self_cj
    other_tot = other_nc + other_cj
    # Bilingual page guard: when evaluating a specific block (exclude_idx >= 0), if ANY other
    # clean block on the page already carries >= 4 clean CJK chars (or >= 2 blocks on a whole-page
    # query), treat the page as genuinely bilingual.
    if exclude_idx >= 0:
        if any(c[1] >= 4 for i, c in enumerate(counts) if i != exclude_idx):
            return False
    elif sum(1 for c in counts if c[1] >= 4) >= 2:
        return False
    if other_nc >= min_non_cjk_chars and other_tot > 0:
        return (other_cj / float(other_tot)) < max_cjk_ratio

    if other_cj > 0 and other_tot > 0 and (other_cj / float(other_tot)) >= max_cjk_ratio:
        return False

    tot = tot_nc + tot_cj
    if tot_nc < min_non_cjk_chars or tot == 0:
        return False
    return (tot_cj / float(tot)) < max_cjk_ratio


def infer_page_dominant_non_cjk(
    block_texts: Sequence[str],
    *,
    min_non_cjk_chars: int = _NON_CJK_MIN_SCRIPT_CHARS,
    max_cjk_ratio: float = _NON_CJK_MAX_CJK_RATIO,
    max_cjk_blocks: int = 2,
    exclude_idx: int = -1,
) -> bool:
    """Return True only when strong page-level evidence indicates a non-CJK page.

    Strictly returns False on Chinese, Japanese, bilingual, or short pages so legitimate
    CJK content is never falsely altered.
    """
    counts: list[tuple[int, int]] = []
    cjk_blocks = 0
    for idx, txt in enumerate(block_texts):
        if not txt or not txt.strip():
            counts.append((0, 0))
            continue
        nc, cj = count_script_chars(txt)
        counts.append((nc, cj))
        if idx != exclude_idx and cj >= 4:
            cjk_blocks += 1

    if not _infer_non_cjk_from_counts(
        counts,
        exclude_idx=exclude_idx,
        min_non_cjk_chars=min_non_cjk_chars,
        max_cjk_ratio=max_cjk_ratio,
    ):
        return False
    if max_cjk_blocks >= 0 and cjk_blocks > max_cjk_blocks:
        # Still allow overwhelmingly non-CJK pages where scattered short anomalies exist
        tot_nc = sum(c[0] for c in counts)
        tot_cj = sum(c[1] for c in counts)
        if (tot_cj / float(max(1, tot_nc + tot_cj))) >= max_cjk_ratio:
            return False
    return True


def has_residual_markup(text: str, block_type: str = "text") -> bool:
    """Detect residual internal control tokens (``<|...|>``, ``[IMAGE]``) or stray OTSL markup."""
    raw = text or ""
    if _RESIDUAL_CONTROL_TAG_RE.search(raw):
        return True
    btype = (block_type or "text").strip().lower()
    if btype not in _TABLE_TYPES and _RESIDUAL_OTSL_TAG_RE.search(raw):
        return True
    return False


def strip_residual_markup(text: str, block_type: str = "text") -> str:
    """Deterministically remove residual control or stray OTSL markup tokens."""
    cleaned = _RESIDUAL_CONTROL_TAG_RE.sub("", text or "")
    btype = (block_type or "text").strip().lower()
    if btype not in _TABLE_TYPES:
        cleaned = _RESIDUAL_OTSL_TAG_RE.sub(" ", cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    return cleaned.strip()


def _count_unicode_letters(segment: str) -> int:
    return sum(1 for ch in segment if ch.isalpha())


def _has_degenerate_text_loop(
    segment: str,
    *,
    min_repeats: int,
    min_letters: int,
    allow_short_unit: bool = True,
    allow_digit_norm: bool = True,
) -> bool:
    """Return True when ``segment`` contains a genuine lexical repetition loop (not markup/punctuation)."""
    if len(segment) < 10:
        return False
    if allow_short_unit:
        for m in _SINGLE_LETTER_REPEAT_RE.finditer(segment):
            ch = m.group(1)
            if ch.isalpha():
                run_len = len(m.group(0))
                if ord(ch) > 127 or run_len >= 25:
                    return True
        if _SHORT_CJK_REPEAT_RE.search(segment) or _SEPARATED_CJK_CHAR_REPEAT_RE.search(segment):
            return True
    if len(segment) >= 24:
        for m in _REPEAT_UNIT_RE.finditer(segment):
            unit = m.group(1)
            full = m.group(0)
            n_letters = _count_unicode_letters(unit)
            if n_letters == 0:
                continue
            repeats = len(full) // max(1, len(unit))
            has_cjk = bool(_CJK_RE.search(unit))
            if (
                (n_letters >= min_letters and repeats >= min_repeats)
                or (has_cjk and n_letters >= 2 and repeats >= max(min_repeats, 8))
                or (n_letters >= 2 and repeats >= max(min_repeats, 10))
            ):
                return True
    if allow_digit_norm and len(segment) >= 90:
        norm = _DIGITS_NORM_RE.sub("0", segment)
        for m in _REPEAT_TEMPLATE_RE.finditer(norm):
            unit = m.group(1)
            full = m.group(0)
            n_letters = _count_unicode_letters(unit)
            repeats = len(full) // max(1, len(unit))
            if n_letters >= max(min_letters, 4) and repeats >= max(min_repeats, 15):
                return True
    return False


def detect_degenerate_loop(text: str, block_type: str = "text") -> str | None:
    """Detect unrecovered repetition loops or encoding garble without false-positiving on clean tables/LaTeX."""
    s = (text or "").strip()
    if not s:
        return None
    low = s.lower()
    is_html_table = (block_type or "").strip().lower() in _TABLE_TYPES or (
        "<td" in low or "<tr" in low or "<table" in low
    )
    if is_html_table:
        for cell in _HTML_CELL_SPLIT_RE.split(s):
            cell_clean = _LATEX_SPACE_RE.sub(" ", _LATEX_ARRAY_SPEC_RE.sub(" ", cell))
            cell_clean = re.sub(r"\s+", " ", cell_clean).strip()
            if _has_degenerate_text_loop(
                cell_clean, min_repeats=6, min_letters=3, allow_short_unit=True, allow_digit_norm=True
            ):
                return "degenerate_loop"
        cleaned = _HTML_TABLE_TAG_RE.sub(" ", s)
        cleaned = _LATEX_SPACE_RE.sub(" ", _LATEX_ARRAY_SPEC_RE.sub(" ", cleaned))
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        if _has_degenerate_text_loop(
            cleaned, min_repeats=12, min_letters=4, allow_short_unit=False, allow_digit_norm=False
        ):
            return "degenerate_loop"
    else:
        from uzhi_ocr.protocol import find_numeric_repetition_or_counter_loop, find_short_period_loop_span

        if find_numeric_repetition_or_counter_loop(s) is not None:
            return "degenerate_loop"
        if find_short_period_loop_span(s) is not None:
            return "degenerate_loop"
        m_num_loop = _NUMERIC_TOKEN_LOOP_RE.search(s)
        if m_num_loop is not None and len(m_num_loop.group(0)) >= 40:
            return "degenerate_loop"
        cleaned = _LATEX_SPACE_RE.sub(" ", _LATEX_ARRAY_SPEC_RE.sub(" ", s))
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        if _has_degenerate_text_loop(
            cleaned, min_repeats=6, min_letters=3, allow_short_unit=True, allow_digit_norm=True
        ):
            return "degenerate_loop"

    repl_count = s.count("\ufffd")
    if repl_count >= 3 and (repl_count / max(1, len(s))) >= 0.05:
        return "garbled_encoding"
    return None


def needs_script_consistency_retry(
    text: str,
    block_type: str = "text",
    *,
    page_is_non_cjk: bool = False,
) -> str | None:
    """Return a reason code if a block should undergo script-faithful retry, else None."""
    raw = (text or "").strip()
    if not raw:
        return None
    if has_residual_markup(raw, block_type):
        return "residual_markup"
    if page_is_non_cjk and _CJK_RE.search(raw):
        return "cross_script_anomaly"
    loop_reason = detect_degenerate_loop(raw, block_type)
    if loop_reason is not None:
        return loop_reason
    return None


def evaluate_page_script_guard(
    block_texts: Sequence[str],
    block_types: Sequence[str] | None = None,
    *,
    logprob_stats: Sequence[Any] | None = None,
) -> tuple[dict[int, str], dict[int, bool]]:
    """Run O(N) two-pass + refinement script consistency & loop detection across all blocks on a page.

    Pass 1 identifies intrinsic block defects (residual control/OTSL tags, repetition loops,
    garbled encoding) and excludes them from the clean script census while preserving total
    non-CJK script mass when massive non-CJK loop blocks are condemned.

    Pass 2 detects cross-script CJK/Kana leakage on verified non-CJK pages (including
    Latin, Cyrillic, Greek, Arabic/Persian, Indic, and Hangul pages) and performs one
    O(N) refinement pass so one leaked block cannot mask another.

    Returns ``(suspect_reasons_by_idx, page_is_non_cjk_by_idx)``.
    """
    n = len(block_texts)
    if n == 0:
        return {}, {}
    types = list(block_types) if block_types is not None else ["text"] * n

    active_indices: list[int] = []
    raw_counts: list[tuple[int, int]] = [(0, 0)] * n
    intrinsic_reasons: dict[int, str] = {}
    has_null_placeholder = False

    for idx in range(n):
        txt = (block_texts[idx] or "").strip()
        if txt == "NULL":
            has_null_placeholder = True
        if not txt:
            continue
        btype = types[idx] if idx < len(types) else "text"
        if btype.strip().lower() in _FORMULA_TYPES or (txt.startswith("$$") and txt.endswith("$$")):
            raw_counts[idx] = (0, count_script_chars(txt)[1])
        else:
            raw_counts[idx] = count_script_chars(txt)
        active_indices.append(idx)
        if has_residual_markup(txt, btype):
            intrinsic_reasons[idx] = "residual_markup"
        else:
            loop_reason = detect_degenerate_loop(txt, btype)
            if loop_reason is not None:
                intrinsic_reasons[idx] = loop_reason

    clean_counts: list[tuple[int, int]] = [
        (0, 0) if idx in intrinsic_reasons else raw_counts[idx] for idx in range(n)
    ]
    condemned_nc = sum(raw_counts[idx][0] for idx in intrinsic_reasons)
    condemned_cj = sum(raw_counts[idx][1] for idx in intrinsic_reasons)
    surv_nc = sum(c[0] for c in clean_counts)
    surv_cj = sum(c[1] for c in clean_counts)
    total_cj = condemned_cj + surv_cj
    tot_nc = condemned_nc + surv_nc

    page_cjk_collapsed = False
    if condemned_cj >= 15 and total_cj > 0:
        condemned_cj_ratio = condemned_cj / float(total_cj)
        if condemned_cj_ratio >= 0.75 and (
            surv_nc > surv_cj
            or (surv_cj <= 80 and (condemned_cj_ratio >= 0.85 or len(intrinsic_reasons) >= 2 or has_null_placeholder))
        ):
            page_cjk_collapsed = True
    if not page_cjk_collapsed and condemned_nc >= 40 and total_cj > 0:
        if (
            tot_nc >= _NON_CJK_MIN_SCRIPT_CHARS
            and (total_cj / float(tot_nc + total_cj)) < _NON_CJK_MAX_CJK_RATIO
        ) or (
            surv_cj > 0
            and surv_cj <= 12
            and surv_nc >= surv_cj
            and condemned_nc >= 5 * total_cj
        ):
            page_cjk_collapsed = True

    suspect_reasons: dict[int, str] = {}
    page_non_cjk_map: dict[int, bool] = {}

    coherent_cjk_block_indices: set[int] = {
        idx
        for idx in active_indices
        if idx not in intrinsic_reasons and has_coherent_bilingual_cjk((block_texts[idx] or "").strip())
    }
    page_is_bilingual_cjk = (not page_cjk_collapsed) and (len(coherent_cjk_block_indices) >= 2)

    # Hangul page census for localized Hangul hallucination detection (strictly 0% FP on Korean/bilingual pages)
    hangul_counts: list[tuple[int, int]] = [(0, 0)] * n
    hangul_norm_freq: Counter[str] = Counter()
    for idx in active_indices:
        txt_h = (block_texts[idx] or "").strip()
        hc = _count_hangul_vs_other_chars(txt_h)
        hangul_counts[idx] = hc
        if hc[1] >= 3:
            hangul_norm_freq[re.sub(r"\s+", " ", txt_h)] += 1
    tot_other_script = sum(c[0] for c in hangul_counts)
    tot_hangul = sum(c[1] for c in hangul_counts)
    pure_non_hangul_blocks = sum(1 for c in hangul_counts if c[0] >= 10 and c[1] == 0)
    distinct_hangul_blocks = sum(1 for c in hangul_counts if c[1] >= 3)

    def _is_page_non_hangul_for_block(idx: int) -> bool:
        h_self = hangul_counts[idx][1]
        if h_self < 3:
            return False
        other_script = tot_other_script - hangul_counts[idx][0]
        other_hangul = tot_hangul - h_self
        if other_script >= 80 and other_hangul == 0:
            return True
        if (
            pure_non_hangul_blocks >= 8
            and distinct_hangul_blocks <= 3
            and tot_other_script >= 400
            and tot_hangul > 0
            and (tot_hangul / float(tot_other_script + tot_hangul)) < 0.25
        ):
            txt_i = re.sub(r"\s+", " ", (block_texts[idx] or "").strip())
            is_verbatim_dup = hangul_norm_freq.get(txt_i, 0) >= 2
            lp_i = logprob_stats[idx] if (logprob_stats is not None and idx < len(logprob_stats)) else None
            is_low_conf = bool(lp_i is not None and getattr(lp_i, "valid", False) and lp_i.mean_logprob <= -0.15)
            if is_verbatim_dup or is_low_conf or (hangul_counts[idx][0] <= 12 and h_self >= 10):
                return True
        return False

    def _run_context_pass(ctx_counts: Sequence[tuple[int, int]]) -> bool:
        added = False
        for idx in active_indices:
            if idx in suspect_reasons:
                continue
            txt = (block_texts[idx] or "").strip()
            page_non_cjk = (
                False
                if page_is_bilingual_cjk
                else (_infer_non_cjk_from_counts(ctx_counts, exclude_idx=idx) or page_cjk_collapsed)
            )
            page_non_cjk_map[idx] = page_non_cjk

            if idx in intrinsic_reasons:
                suspect_reasons[idx] = intrinsic_reasons[idx]
                added = True
                continue
            if page_non_cjk and _CJK_RE.search(txt):
                if not page_cjk_collapsed and idx in coherent_cjk_block_indices and raw_counts[idx][0] >= 40:
                    continue
                suspect_reasons[idx] = "cross_script_anomaly"
                added = True
                continue
            hangul_reason = detect_spurious_hangul_leakage(
                txt, page_is_non_hangul=_is_page_non_hangul_for_block(idx)
            )
            if hangul_reason is not None:
                suspect_reasons[idx] = hangul_reason
                added = True
                continue
        return added

    if _run_context_pass(clean_counts):
        refined_counts: list[tuple[int, int]] = [
            (0, 0) if idx in suspect_reasons else raw_counts[idx] for idx in range(n)
        ]
        _run_context_pass(refined_counts)

    return suspect_reasons, page_non_cjk_map
