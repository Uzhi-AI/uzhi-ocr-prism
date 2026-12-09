"""Native two-stage Uzhi-OCR protocol: layout parsing, OTSL/LaTeX/text formatting, TTS v3.1,
Multi-LoRA chart/diagram specialist parsing, and structured artifact assembly."""

from __future__ import annotations

import html as html_lib
import json
import math
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from html.parser import HTMLParser
from typing import Any

from PIL import Image, ImageEnhance

from uzhi_ocr.otsl import otsl_to_html, otsl_to_html_lenient, validate_otsl
from uzhi_ocr.table_semantics import extract_structured_tables_from_content_list

# Native two-stage prompts aligned with the Uzhi-OCR Prism 3.1 1.2B checkpoint & +78 MB Multi-LoRA specialists
NATIVE_PROMPTS: dict[str, str] = {
    "layout": "\nAnalyze the image layout.",
    "layout_seg": "\nMulti-point Layout Segmentation Analysis.",
    "text": "\nPlease output the text content from the image.",
    "table": "\nThis is the image of a table. Please output the table in OTSL format.",
    "formula": "\nPlease write out the expression of the formula in the image using LaTeX format.",
    "code": "\nThe image contains a code snippet, please output the parsing result.",
    "seal": "\nSeal Recognition:",
    "chart": (
        "\nThis is the image of a chart or diagram. Please output a JSON object with keys "
        "chart_type, title, axes, data_table_markdown, and summary."
    ),
    "diagram": (
        "\nThis is an enterprise architecture diagram or flowchart. Please output a JSON object with keys "
        "chart_type, title, mermaid, and summary. Put clean, valid Mermaid syntax (starting with "
        "flowchart TD/LR, graph TD/LR, or sequenceDiagram) in mermaid. If the image is NOT a diagram "
        'or flowchart (e.g. a photo or logo), output {"chart_type": "non_chart", "title": "", '
        '"mermaid": "", "summary": ""}.'
    ),
}

LAYOUT_LINE_RE = re.compile(r"^<box:([\d\s]+)><label:(\w+)><([^>]+)>$")
_ANGLE_MAP = {"up": 0, "right": 90, "down": 180, "left": 270}
FIGURE_BLOCK_TYPES = frozenset({"image", "figure", "image_block", "chart"})
FORMULA_BLOCK_TYPES = frozenset({"equation", "interline_equation", "formula", "display_formula"})
SKIP_RECOG_TYPES = frozenset({"image", "figure", "image_block", "list", "equation_block"})
DISCARD_TYPES = frozenset({"header", "footer", "page_number", "aside_text", "page_footnote"})

_SPAN_ATTR_RE = re.compile(r'\b(rowspan|colspan)\s*=\s*["\']?(\d+)["\']?', re.IGNORECASE)
_TABLE_LOOP_HTML_RE = re.compile(r"((?:<td>[^<]{0,8}</td>){2,6})\1{5,}")
_TABLE_LOOP_OTSL_RE = re.compile(r"((?:<fcel>[^<\n]{0,8}){2,6})\1{5,}")
_TABLE_LOOP_PHRASE_RE = re.compile(r"([^\s<>0-9.,:;()\[\]{}|/\\+-]{2,10})\1{9,}")
_TEXT_LOOP_RE = re.compile(r"([^\s].{10,78}[^\s])\1{3,}")
_SHORT_LOOP_RE = re.compile(r"([^\s]{1,12}(?:[\s,、，.。]{0,4}))\1{11,}")
_DECORATIVE_RULE_CHARS = frozenset("*=-_#~.+|/\\:")
# Bare numeric or dotted hierarchical counter token (e.g. "19.", "101", "1.2.3.", "24:")
_BARE_NUM_COUNTER_TOK_RE = re.compile(r"(?<![A-Za-z0-9])((?:\d{1,4}\.){0,3})(\d{1,5})([.,:;]?)(?![A-Za-z0-9])")
_BARE_NUM_SEP_RE = re.compile(r"^[\s.,:;/-]{0,4}$")
_FORMULA_SPACE_LOOP_RE = re.compile(r"(\\(?:quad|qquad|,|;|!|:|\s))\1{10,}")
_UNDERLINE_LOOP_RE = re.compile(r"(?:_{3,}\s*){7,}")
_TRAILING_EMPTY_OTSL_RE = re.compile(r"(?:<ecel>|<lcel>|<ucel>|\s){24,}$")
_TRAILING_EMPTY_TD_RE = re.compile(r"(?:<td>\s*</td>\s*){14,}")
_STRIP_TAGS_RE = re.compile(r"^[^<]*>|<[^>]*>|<[^>]*$")

_VERBATIM_BEGIN_RE = re.compile(r"\\begin\s*\{\s*verbatim\s*\}", re.IGNORECASE)
_VERBATIM_END_RE = re.compile(r"\\end\s*\{\s*verbatim\s*\}", re.IGNORECASE)
_GREEK_LATEX_RE = re.compile(
    r"\\(?:alpha|beta|gamma|delta|epsilon|varepsilon|zeta|eta|theta|vartheta|iota|kappa|"
    r"lambda|mu|nu|xi|pi|varpi|rho|varrho|sigma|varsigma|tau|upsilon|phi|varphi|chi|psi|omega|"
    r"Gamma|Delta|Theta|Lambda|Xi|Pi|Sigma|Upsilon|Phi|Psi|Omega)\b"
)
_GREEK_UNICODE_RE = re.compile(r"[\u0370-\u03ff]")
_SINGLE_LATIN_VAR_RE = re.compile(r"(?<![A-Za-z\\])[A-Za-z](?![A-Za-z])")
_NUM_TOKEN_RE = re.compile(r"\d+(?:\.\d+)?|[①-⑳]")
_CJK_ORDINAL_RE = re.compile(r"(?<=第)[一二三四五六七八九十百千万零两]+")
_LATEX_CMD_NAME_RE = re.compile(r"\\[A-Za-z]+")
_ASCII_WORD_RE = re.compile(r"[A-Za-z]{2,}")
_CJK_CHAR_RE = re.compile(r"[\u4e00-\u9fff]")
_PRIMARY_SEG_SPLIT_RE = re.compile(r"(\r?\n+|\\\\|[；;。])")
_SECONDARY_SEG_SPLIT_RE = re.compile(r"([，,])")
_MATRIX_ENV_RE = re.compile(
    r"\\begin\s*\{\s*(?:bmatrix|Bmatrix|pmatrix|vmatrix|Vmatrix|matrix|smallmatrix|"
    r"array|cases|dcases|rcases|aligned|align\*?)\s*\}"
)
_TEMPLATE_BULLET_RE = re.compile(r"^\s*(?:[-*•·]+|\(?<N>\)?[\.\)、:]?)\s*")

_ILLEGAL_HLINE_RE = re.compile(r"\{+\s*\\hline\b")
_LATEX_ENV_TOKEN_RE = re.compile(r"\\(begin|end)\{([^}]+)\}")
_LATEX_BEGIN_END_RE = re.compile(r"\\(begin|end)\s*\{([^}]+)\}")
_LATEX_LEFT_RIGHT_RE = re.compile(r"\\(left|right)(?![A-Za-z])")
_UNESCAPED_SINGLE_DOLLAR_RE = re.compile(r"(?<!\\)(?<!\$)\$(?!\$)")
_TTS_COMPLEX_FORMULA_RE = re.compile(r"\\begin\{(?:array|matrix|bmatrix|pmatrix|vmatrix|cases|aligned|align)\}|\\dbinom|\\\\")
_OTSL_CELL_TAG_RE = re.compile(r"<(?:fcel|ecel|lcel|ucel|xcel|ched)>")

# General standard TeX Live formula hygiene patterns (Unicode math/superscript normalization & trailing equation tags)
_UNICODE_SUP_TRANS = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹", "0123456789")
_UNICODE_SUP_RUN_RE = re.compile(r"[⁰¹²³⁴⁵⁶⁷⁸⁹]+")
_DTBINOM_RE = re.compile(r"\\[dt]binom(?![A-Za-z])")
_EQTAG_NUM_CORE = r"(?:\\left\s*)?\(\s*[A-Za-z]?[.\-]?\d+(?:[.\-]\d+)*[a-z]?\s*(?:\\right\s*)?\)"
_EQTAG_WRAPPED = (
    rf"(?:\{{\s*\\(?:text|mathrm)\s*\{{\s*{_EQTAG_NUM_CORE}\s*\}}\s*\}}"
    rf"|\\(?:text|mathrm)\s*\{{\s*{_EQTAG_NUM_CORE}\s*\}}"
    rf"|\{{\s*{_EQTAG_NUM_CORE}\s*\}}"
    rf"|{_EQTAG_NUM_CORE})"
)
_TRAILING_LEADER_EQTAG_RE = re.compile(
    rf"(?:\s|\\quad|\\qquad|\\,|\\;)*(?:\\cdots|\\dots|\\ldots|…)(?:(?:\s|\\quad|\\qquad|\\,|\\;)*(?:\\cdots|\\dots|\\ldots|…))+(?:\s|\\quad|\\qquad|\\,|\\;)*{_EQTAG_WRAPPED}\s*$"
)
_TRAILING_QUAD_EQTAG_RE = re.compile(
    rf"(?:(?:\\quad|\\qquad)+|(?:[,;]\s*(?:\\;|\\,|\\quad|\\qquad)+))(?:\s|\\quad|\\qquad|\\;|\\,)*{_EQTAG_WRAPPED}\s*$"
)
_FM_HYGIENE_UNI_RE = re.compile(r"[⁰¹²³⁴⁵⁶⁷⁸⁹℃℉]")
_FM_HYGIENE_UNESC_PCT_RE = re.compile(r"(?<!\\)%")

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{[\s\S]*?\})\s*```", re.IGNORECASE)
_MERMAID_FENCE_RE = re.compile(r"```mermaid\s*([\s\S]*?)\s*```", re.IGNORECASE)
_MERMAID_HEADER_RE = re.compile(
    r"^\s*(?:flowchart(?:\s+(?:TB|TD|BT|RL|LR))?|graph(?:\s+(?:TB|TD|BT|RL|LR))?|"
    r"sequenceDiagram|classDiagram|stateDiagram(?:-v2)?|erDiagram|mindmap|timeline|gantt|architecture(?:-beta)?)\b",
    re.IGNORECASE,
)
_MERMAID_EDGE_RE = re.compile(r"(?:-->|-.->|==>|---|-->>|->>|--x|--o|==>|<-->)")
_MERMAID_STRICT_HEADER_RE = re.compile(
    r"^(?:(?:flowchart|graph)\s+(?:TB|TD|BT|RL|LR)\b|"
    r"(?:sequenceDiagram|classDiagram|stateDiagram(?:-v2)?|erDiagram|gantt|pie|mindmap|"
    r"timeline|gitGraph|journey|quadrantChart|xychart-beta|sankey-beta|block-beta|"
    r"C4Context|C4Container|C4Component|C4Dynamic|C4Deployment|requirementDiagram|"
    r"architecture-beta|kanban|packet-beta)\b)",
    re.I,
)
_MERMAID_BARE_FLOW_RE = re.compile(r"^(flowchart|graph)\s*$", re.I)
_MERMAID_FENCE_LINE_RE = re.compile(r"^\s*```(?:\s*[A-Za-z0-9_-]+)?\s*$")
_MERMAID_OPEN_FENCE_RE = re.compile(r"^\s*```(?:\s*mermaid)?\s*$", re.I)
_MERMAID_CLOSE_FENCE_RE = re.compile(r"^\s*```\s*$")
_MERMAID_EDGE_LINE_RE = re.compile(
    r"(?:^|\s)[A-Za-z_][A-Za-z0-9_-]*(?:\s*(?:\[[^\n]*\]|\([^\n]*\)|\{[^\n]*\}))?\s*"
    r"(?:-->|-.->|==>|---|--x|--o|<-->|-\.-)\s*"
    r"(?:\|[^|\n]*\|\s*)?[A-Za-z_][A-Za-z0-9_-]*"
)
_MERMAID_DIRECTIVE_PREFIXES = (
    "%%",
    "subgraph ",
    "subgraph\t",
    "end",
    "style ",
    "classdef ",
    "class ",
    "click ",
    "linkstyle ",
    "direction ",
    "acctitle",
    "accdescr",
)
_MERMAID_SPECIAL_LABEL_CHARS = frozenset("()[]:/;<>#{}")

_UNICODE_MATH_TO_LATEX: dict[str, str] = {
    "≥": r"\geq ",
    "≤": r"\leq ",
    "≠": r"\neq ",
    "≈": r"\approx ",
    "≡": r"\equiv ",
    "∼": r"\sim ",
    "≃": r"\simeq ",
    "≅": r"\cong ",
    "∝": r"\propto ",
    "≪": r"\ll ",
    "≫": r"\gg ",
    "×": r"\times ",
    "÷": r"\div ",
    "±": r"\pm ",
    "∓": r"\mp ",
    "·": r"\cdot ",
    "∈": r"\in ",
    "∉": r"\notin ",
    "⊂": r"\subset ",
    "⊃": r"\supset ",
    "⊆": r"\subseteq ",
    "⊇": r"\supseteq ",
    "∪": r"\cup ",
    "∩": r"\cap ",
    "∅": r"\emptyset ",
    "∀": r"\forall ",
    "∃": r"\exists ",
    "¬": r"\neg ",
    "∧": r"\wedge ",
    "∨": r"\vee ",
    "→": r"\rightarrow ",
    "←": r"\leftarrow ",
    "↔": r"\leftrightarrow ",
    "⇒": r"\Rightarrow ",
    "⇐": r"\Leftarrow ",
    "⇔": r"\Leftrightarrow ",
    "↦": r"\mapsto ",
    "∞": r"\infty ",
    "∂": r"\partial ",
    "∇": r"\nabla ",
    "∠": r"\angle ",
    "⊥": r"\perp ",
    "∥": r"\parallel ",
    "∑": r"\sum ",
    "∏": r"\prod ",
    "∫": r"\int ",
    "∮": r"\oint ",
    "α": r"\alpha ",
    "β": r"\beta ",
    "γ": r"\gamma ",
    "δ": r"\delta ",
    "ε": r"\epsilon ",
    "ζ": r"\zeta ",
    "η": r"\eta ",
    "θ": r"\theta ",
    "ι": r"\iota ",
    "κ": r"\kappa ",
    "λ": r"\lambda ",
    "μ": r"\mu ",
    "ν": r"\nu ",
    "ξ": r"\xi ",
    "π": r"\pi ",
    "ρ": r"\rho ",
    "σ": r"\sigma ",
    "τ": r"\tau ",
    "υ": r"\upsilon ",
    "φ": r"\phi ",
    "χ": r"\chi ",
    "ψ": r"\psi ",
    "ω": r"\omega ",
    "Γ": r"\Gamma ",
    "Δ": r"\Delta ",
    "Θ": r"\Theta ",
    "Λ": r"\Lambda ",
    "Ξ": r"\Xi ",
    "Π": r"\Pi ",
    "Σ": r"\Sigma ",
    "Φ": r"\Phi ",
    "Ψ": r"\Psi ",
    "Ω": r"\Omega ",
    "⁰": "^{0}",
    "¹": "^{1}",
    "²": "^{2}",
    "³": "^{3}",
    "⁴": "^{4}",
    "⁵": "^{5}",
    "⁶": "^{6}",
    "⁷": "^{7}",
    "⁸": "^{8}",
    "⁹": "^{9}",
    "℃": r"^{\circ}\mathrm{C}",
    "℉": r"^{\circ}\mathrm{F}",
}

_KNOWN_LATEX_ENVS = frozenset(
    {
        "align", "align*", "aligned", "alignedat", "array",
        "bmatrix", "Bmatrix", "pmatrix", "vmatrix", "Vmatrix",
        "matrix", "smallmatrix", "cases", "dcases", "rcases",
        "equation", "equation*", "gather", "gather*", "multline",
        "multline*", "split",
    }
)
_BEGIN_END_RE = re.compile(r"\\begin\s*\{([^{}]+)\}|\\end\s*\{([^{}]+)\}")
_INLINE_DOLLAR_RE = re.compile(r"(?<!\\)(?<!\$)\$(?!\$)")


@dataclass(frozen=True)
class LayoutBlock:
    """Single detected document block in normalized [0, 1] coordinates."""

    block_type: str
    bbox_norm: tuple[float, float, float, float]
    angle: int = 0
    content: str = ""
    polygon_norm: tuple[float, ...] | None = None
    figure_understanding: dict[str, Any] | None = None
    polygon_px: tuple[tuple[float, float], ...] | None = None
    confidence: float | None = None
    reading_order: int | None = None
    logprob_stats: BlockLogprobStats | None = None
    crop_path: str = ""


@dataclass(frozen=True)
class BlockLogprobStats:
    """Zero-overhead per-block token uncertainty telemetry returned by vLLM logprobs."""

    mean_logprob: float = 0.0
    p10_logprob: float = 0.0
    low_conf_ratio: float = 0.0
    num_tokens: int = 0
    min_logprob: float = 0.0

    @property
    def valid(self) -> bool:
        return self.num_tokens > 0


def parse_layout_output(raw_output: str) -> list[LayoutBlock]:
    """Parse Stage-1 layout output while strictly preserving native reading order."""
    cleaned = raw_output or ""
    for ctrl in ("<|im_end|>", "<|endoftext|>", "<|end|>", "<|pad|>"):
        cleaned = cleaned.replace(ctrl, "")
    blocks: list[LayoutBlock] = []
    for raw_line in cleaned.splitlines():
        line = raw_line.strip()
        m = LAYOUT_LINE_RE.match(line)
        if not m:
            continue
        box_str, label, tail = m.groups()
        nums = [int(tok) for tok in box_str.split() if tok.isdigit()]
        if len(nums) < 4 or len(nums) % 2 != 0:
            continue
        if any(v < 0 or v > 1000 for v in nums):
            continue
        xs = nums[0::2]
        ys = nums[1::2]
        x0, y0, x1, y1 = min(xs) / 1000.0, min(ys) / 1000.0, max(xs) / 1000.0, max(ys) / 1000.0
        if x1 <= x0 or y1 <= y0:
            continue
        polygon_norm = tuple(v / 1000.0 for v in nums) if len(nums) > 4 else None
        angle = 0
        tail_l = tail.lower()
        for k, v in _ANGLE_MAP.items():
            if k in tail_l:
                angle = v
                break
        blocks.append(
            LayoutBlock(
                block_type=label.lower(),
                bbox_norm=(x0, y0, x1, y1),
                angle=angle,
                polygon_norm=polygon_norm,
            )
        )
    return blocks


def repair_html_table(html: str) -> str:
    """Repair common malformed HTML table tags and clamp degenerate span attributes."""
    s = (html or "").strip()
    if not s:
        return ""
    s = _SPAN_ATTR_RE.sub(lambda m: f'{m.group(1).lower()}="{max(1, min(64, int(m.group(2))))}"', s)
    if "<tr" in s.lower() and "<table" not in s.lower():
        s = f"<table>{s}</table>"
    if "<table" in s.lower() and "</table>" not in s.lower():
        s = f"{s}</table>"
    return s


def _try_fix_begin_end(latex: str) -> str:
    stack: list[str] = []
    out: list[str] = []
    last = 0
    for m in _BEGIN_END_RE.finditer(latex):
        out.append(latex[last : m.start()])
        b_env, e_env = m.group(1), m.group(2)
        tok = m.group(0)
        if b_env is not None:
            out.append(tok)
            if b_env in _KNOWN_LATEX_ENVS:
                stack.append(b_env)
        else:
            if e_env not in _KNOWN_LATEX_ENVS:
                out.append(tok)
            elif stack and stack[-1] == e_env:
                stack.pop()
                out.append(tok)
            elif e_env in stack:
                while stack and stack[-1] != e_env:
                    out.append(f"\\end{{{stack.pop()}}}")
                stack.pop()
                out.append(tok)
            else:
                out.append(tok)
        last = m.end()
    out.append(latex[last:])
    fixed = "".join(out)
    if stack:
        fixed += "".join(f"\\end{{{env}}}" for env in reversed(stack))
    return fixed


_GLUE_TEXT_PROTECTED_MACROS: frozenset[str] = frozenset(
    {
        "text",
        "textrm",
        "textbf",
        "textit",
        "textsf",
        "texttt",
        "mathrm",
        "mathbf",
        "mathit",
        "mathsf",
        "mathtt",
        "mathcal",
        "mathbb",
        "mathfrak",
        "mbox",
        "hbox",
        "operatorname",
        "begin",
        "end",
        "label",
        "ref",
        "eqref",
        "tag",
        "color",
        "textcolor",
        "verb",
    }
)
_BARE_GLUE_WORD_RE = re.compile(
    r"(?P<sep>(?:[,;]|\\quad|\\qquad|\\;|\\,|\\:|\\\\)\s*)"
    r"(?P<word>subject\s+to|otherwise|where|when|with|else|for|and|if)"
    r"(?P<after>(?:\s+|(?=[0-9\\(\[{])|(?=[a-zA-Z]\s*[=<>])))"
)
_BARE_GLUE_SINGLE_VAR_FOLLOW_RE = re.compile(r"^[a-zA-Z]\s*[=<>]")
_TRAILING_SENTENCE_PUNCT_RE = re.compile(r"(?P<space>(?:\s|\\,|\\;|\\:|\\!|\\quad|\\qquad)*)(?P<punct>[.,;])\s*$")
_NO_STRIP_DOT_BEFORE_RE = re.compile(
    r"(?:\.|\\(?:right|left|middle|big|Big|bigg|Bigg|dots|ldots|cdots|vdots|ddots)|\\)\s*$"
)
_HAS_MATH_OPERATOR_RE = re.compile(
    r"(?:=|<|>|\\(?:leq|le|geq|ge|neq|ne|approx|equiv|sim|to|rightarrow|mapsto|iff|Rightarrow|frac|dfrac|tfrac|int|sum|prod|lim)\b)"
)
_SPLIT_INLINE_GLUE_RE = re.compile(
    r"(?<!\\)(?<!\$)\$(?P<left>[^$\n]+?)(?<!\\)\$"
    r"\s*(?P<glue>when|where|with|for|if)\s*"
    r"(?<!\\)(?<!\$)\$(?P<right>[^$\n]+?)(?<!\\)\$"
)
_SPLIT_LEFT_TAIL_RE = re.compile(r"[,;]\s*(?:\\;|\\,|\\:|\\quad|\\qquad)?\s*$")
_SPLIT_RIGHT_HEAD_RE = re.compile(r"^\s*(?:\\;|\\,|\\:|\\quad|\\qquad)")
_BARE_UNICODE_OP_MAP: dict[str, str] = {
    "⊗": r"\otimes",
    "⊕": r"\oplus",
    "⊙": r"\odot",
    "⊖": r"\ominus",
    "≤": r"\leq",
    "≥": r"\geq",
    "≠": r"\neq",
    "≈": r"\approx",
    "≡": r"\equiv",
    "∈": r"\in",
    "∉": r"\notin",
    "⊂": r"\subset",
    "⊆": r"\subseteq",
    "⊃": r"\supset",
    "⊇": r"\supseteq",
    "↦": r"\mapsto",
    "⇒": r"\Rightarrow",
    "⇔": r"\Leftrightarrow",
    "∀": r"\forall",
    "∃": r"\exists",
    "∂": r"\partial",
    "∇": r"\nabla",
}
_BARE_UNICODE_MATH_SPAN_RE = re.compile(
    r"(?P<expr>"
    r"(?:\(\s*)?"
    r"(?:\\[A-Za-z]+(?:_\{?[A-Za-z0-9]+\}?|\^\{?[A-Za-z0-9]+\}?)?|[A-Za-z0-9]+(?:_\{?[A-Za-z0-9]+\}?|\^\{?[A-Za-z0-9]+\}?)?)"
    r"(?:\s*[⊗⊕⊙⊖≤≥≠≈≡∈∉⊂⊆⊃⊇↦⇒⇔]\s*"
    r"(?:\\[A-Za-z]+(?:_\{?[A-Za-z0-9]+\}?|\^\{?[A-Za-z0-9]+\}?)?|[A-Za-z0-9]+(?:_\{?[A-Za-z0-9]+\}?|\^\{?[A-Za-z0-9]+\}?)?))+"
    r"(?:\s*\))?"
    r")"
)
_STRICT_TENSOR_OPS = frozenset("⊗⊕⊙⊖")


def _find_protected_macro_spans(expr: str, protected_macros: frozenset[str]) -> list[tuple[int, int]] | None:
    """Return character spans ``(start, end)`` of ``\\macro{...}`` calls with balanced braces, or ``None`` if malformed."""
    spans: list[tuple[int, int]] = []
    n = len(expr)
    i = 0
    depth = 0
    while i < n:
        ch = expr[i]
        if ch == "\\":
            if i + 1 >= n:
                return None
            if expr[i + 1].isalpha():
                j = i + 1
                while j < n and expr[j].isalpha():
                    j += 1
                name = expr[i + 1 : j]
                k = j
                while k < n and expr[k].isspace():
                    k += 1
                if name in protected_macros and k < n and expr[k] == "{":
                    lvl = 1
                    p = k + 1
                    while p < n and lvl > 0:
                        if expr[p] == "\\":
                            p += 2
                            continue
                        if expr[p] == "{":
                            lvl += 1
                        elif expr[p] == "}":
                            lvl -= 1
                        p += 1
                    if lvl != 0:
                        return None
                    spans.append((i, p))
                    i = p
                    continue
                i = j
            else:
                i += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth < 0:
                return None
        i += 1
    if depth != 0:
        return None
    return spans


def normalize_display_formula_hygiene(body: str) -> str:
    """KaTeX- and CDM-safe display-formula hygiene (trailing sentence punctuation + bare English glue words).

    1. Strips outer trailing sentence punctuation (``.``, ``,``, ``;``) leaked inside ``$$...$$``
       while strictly protecting decimals (``3.14``), ellipses (``...``, ``\\dots``), invisible
       delimiters (``\\right.``), escaped punctuation, and internal matrix/cases environments.
    2. Wraps bare mathematical glue words (``for``, ``with``, ``when``, ``where``, ``if``,
       ``and``, ``else``, ``otherwise``, ``subject to``) immediately following ``,``/``;``/
       spacing macros with ``\\text{...}`` outside protected LaTeX macros.
    """
    s = (body or "").strip()
    if not s or "%" in s or r"\verb" in s:
        return body

    # 1. Strip outer trailing sentence punctuation (loop at most twice for e.g. `, .`)
    for _ in range(2):
        m_p = _TRAILING_SENTENCE_PUNCT_RE.search(s)
        if m_p is None:
            break
        punct = m_p.group("punct")
        prefix = s[: m_p.start()].rstrip()
        if not prefix:
            break
        if punct == ".":
            if _NO_STRIP_DOT_BEFORE_RE.search(prefix):
                break
            # Protect standalone decimal-ending numbers like `3.` unless inside a real equation/relation
            if prefix[-1].isdigit() and not _HAS_MATH_OPERATOR_RE.search(prefix):
                break
        elif prefix.endswith("\\"):
            break
        s = prefix

    # 2. Wrap bare English math glue words outside protected macros (\text, \mathrm, \begin, ...)
    protected = _find_protected_macro_spans(s, _GLUE_TEXT_PROTECTED_MACROS)
    if protected is not None and _BARE_GLUE_WORD_RE.search(s):
        def _wrap_glue(m: re.Match[str]) -> str:
            w_start = m.start("word")
            w_end = m.end("word")
            if any(a <= w_start < b for a, b in protected):
                return m.group(0)
            if w_start > 0 and s[w_start - 1] == "\\":
                return m.group(0)
            word = re.sub(r"\s+", " ", m.group("word").strip())
            after = m.group("after")
            if after == "" and word not in ("for", "with", "when", "where", "if"):
                return m.group(0)
            next_slice = s[w_end : w_end + 8]
            if not after and not (
                next_slice
                and (
                    next_slice[0].isdigit()
                    or next_slice[0] in "\\([{"
                    or _BARE_GLUE_SINGLE_VAR_FOLLOW_RE.match(next_slice)
                )
            ):
                return m.group(0)
            sep = m.group("sep")
            sep_norm = sep if sep.endswith(" ") else sep + " "
            return f"{sep_norm}\\text{{{word} }}"

        s = _BARE_GLUE_WORD_RE.sub(_wrap_glue, s)

    return s.strip()


def _wrap_bare_unicode_math_outside_dollars(text: str) -> str:
    """Wrap unambiguous bare Unicode-operator math spans (e.g. ``(1 ⊗ \\Delta_w)``) outside ``$...$``."""
    if not any(op in text for op in _BARE_UNICODE_OP_MAP):
        return text
    parts = re.split(r"((?<!\\)\$[^$\n]+?(?<!\\)\$)", text)
    changed = False
    for idx in range(0, len(parts), 2):
        seg = parts[idx]
        if not seg or not any(op in seg for op in _BARE_UNICODE_OP_MAP):
            continue

        def _rep(m: re.Match[str]) -> str:
            nonlocal changed
            expr = m.group("expr")
            has_latex = "\\" in expr or "_" in expr or "^" in expr
            has_tensor = any(ch in _STRICT_TENSOR_OPS for ch in expr)
            if not (has_latex or has_tensor):
                return expr
            lead = ""
            trail = ""
            core = expr
            if core.startswith("(") and not core.endswith(")"):
                lead = "("
                core = core[1:].lstrip()
            elif core.endswith(")") and not core.startswith("("):
                trail = ")"
                core = core[:-1].rstrip()
            conv = core
            for u_op, tex_op in _BARE_UNICODE_OP_MAP.items():
                if u_op in conv:
                    conv = conv.replace(u_op, f" {tex_op} ")
            conv = re.sub(r"\s+", " ", conv).strip()
            changed = True
            return f"{lead}${conv}${trail}"

        parts[idx] = _BARE_UNICODE_MATH_SPAN_RE.sub(_rep, seg)
    return "".join(parts) if changed else text


_INVALID_EQNO_RE = re.compile(r"\s*\\l?eqno\s*(?:\([^)]*\)|\{[^}]*\})")
_TYPO_RRBRACK_RE = re.compile(r"\\rrbrack(?![A-Za-z])")
_TYPO_LLBRACK_RE = re.compile(r"\\llbrack(?![A-Za-z])")
_UNDEFINED_OPT_OP_RE = re.compile(r"\\(minimize|maximize)(?![A-Za-z])")
_BRACED_1LVL = r"(?:\{(?:[^{}]|\{[^{}]*\})+\}|[A-Za-z0-9])"
_DOUBLE_SUBSCRIPT_RE = re.compile(
    rf"(\\[A-Za-z]+\{{[^{{}}]+\}}|[A-Za-z])_({_BRACED_1LVL})\^({_BRACED_1LVL})_({_BRACED_1LVL})"
)
_STRAY_TRAILING_BS_RE = re.compile(r"(?<!\\)\\\s*$")
_SPLIT_LIM_INF_SUP_RE = re.compile(r"\\lim\s+\\(inf|sup)(?![A-Za-z])")
_DISPLAYLIMITS_RE = re.compile(r"\\displaylimits(?![A-Za-z])")
_BRACED_LIMIT_OP_RE = re.compile(r"(?<!\\mathop)\{\\(sup|inf|lim|max|min|liminf|limsup|sum|prod|int)\}\s*\\limits")
_LEAKED_PAREN_DELIM_RE = re.compile(r"\\[\(\)]")
_INT_DIFF_SUP_RE = re.compile(r"^\s*d\s*[A-Za-z]\s*$")
_INT_SUB_FRAC_DIFF_RE = re.compile(r"^\s*\\frac\{[^{}]*d\s*[A-Za-z]")
_NUMBERED_EQ_LINE_RE = re.compile(r"^(\s*(?:\(\d+\.?|\d+[.)]|[•·\-])\s+)(.+)$")
_OUTSIDE_MATH_ALGEBRA_RE = re.compile(r"(?:[=+\-\(\)\[\]\{\}]|\b\d+\b|\bd[xyzuvt]\b)")
_UNWRAPPED_ALGEBRA_OPS_RE = re.compile(r"[=+\-\[\]\{\}\(\)]")
_COMMA_ADJ_EQS_RE = re.compile(
    r"(?<!\$)\$([^$\n]+?)\$(?!\$)\s*,\s*(?:(sin|cos|tan|cot|sec|csc|log|exp)\s+)?(?<!\$)\$([^$\n]+?)\$(?!\$)"
)
_NON_LATIN_SCRIPT_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]")
_MATH_FUNC_WORDS = frozenset(
    {
        "sin",
        "cos",
        "tan",
        "cot",
        "sec",
        "csc",
        "sinh",
        "cosh",
        "tanh",
        "arcsin",
        "arccos",
        "arctan",
        "log",
        "exp",
        "lim",
        "max",
        "min",
        "sup",
        "inf",
        "det",
        "dim",
        "ker",
        "deg",
        "gcd",
        "mod",
        "sqrt",
        "frac",
        "over",
        "cdot",
        "overline",
        "quad",
        "text",
        "mathrm",
        "mathbf",
        "left",
        "right",
        "vers",
    }
)


def _read_balanced_braced_arg(s: str, idx: int) -> tuple[str | None, int]:
    """Read a single balanced ``{...}`` argument starting at ``idx``."""
    n = len(s)
    if idx >= n or s[idx] != "{":
        return None, idx
    depth = 0
    j = idx
    while j < n:
        ch = s[j]
        if ch == "\\" and j + 1 < n:
            j += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return s[idx + 1 : j], j + 1
        j += 1
    return None, idx


def _repair_invalid_integral_diff_limits(s: str) -> str:
    """Rewrite impossible differential integral limits (``\\int_{denom}^{dx}`` -> ``\\int \\frac{dx}{denom}``)."""
    if r"\int" not in s or "_" not in s:
        return s
    out: list[str] = []
    i = 0
    n = len(s)
    changed = False
    while i < n:
        if s.startswith(r"\int", i) and (i + 4 == n or not s[i + 4].isalpha()):
            pos = i + 4
            while pos < n and s[pos].isspace():
                pos += 1
            if pos < n and s[pos] == "_":
                pos += 1
                while pos < n and s[pos].isspace():
                    pos += 1
                sub, end1 = _read_balanced_braced_arg(s, pos)
                if sub is not None:
                    p2 = end1
                    while p2 < n and s[p2].isspace():
                        p2 += 1
                    if p2 < n and s[p2] == "^":
                        p2 += 1
                        while p2 < n and s[p2].isspace():
                            p2 += 1
                        sup, end2 = _read_balanced_braced_arg(s, p2)
                        if sup is not None and _INT_DIFF_SUP_RE.match(sup):
                            out.append(f"\\int \\frac{{{sup.strip()}}}{{{sub.strip()}}}")
                            i = end2
                            changed = True
                            continue
                    elif _INT_SUB_FRAC_DIFF_RE.match(sub):
                        out.append(f"\\int {sub.strip()}")
                        i = end1
                        changed = True
                        continue
        out.append(s[i])
        i += 1
    return "".join(out) if changed else s


def repair_invalid_latex_syntax(latex: str) -> str:
    """Repair strictly-invalid LaTeX syntax that crashes KaTeX and/or pdflatex.

    Never strips trailing sentence punctuation (preserving CDM / pdflatex fidelity).
    """
    s = latex
    if not s or "%" in s or r"\verb" in s:
        return s
    if r"\eqno" in s or r"\leqno" in s:
        stripped = _INVALID_EQNO_RE.sub("", s).strip()
        if stripped:
            s = stripped
    if r"\rrbrack" in s:
        s = _TYPO_RRBRACK_RE.sub(r"\\rrbracket", s)
    if r"\llbrack" in s:
        s = _TYPO_LLBRACK_RE.sub(r"\\llbracket", s)
    if r"[\![" in s and r"\]" in s:
        s = s.replace(r"[\![", r"\llbracket ")
        s = re.sub(r"\]\s*\\\]", r" \\rrbracket", s)
    if r"\minimize" in s or r"\maximize" in s:
        s = _UNDEFINED_OPT_OP_RE.sub(r"\\operatorname{\1}", s)
    if "_" in s and "^" in s:
        s = _DOUBLE_SUBSCRIPT_RE.sub(r"{\1_\2^\3}_\4", s)
    if r"\lim" in s:
        s = _SPLIT_LIM_INF_SUP_RE.sub(r"\\lim\1", s)
    if r"\displaylimits" in s:
        s = _DISPLAYLIMITS_RE.sub(r"\\limits", s)
    if r"\limits" in s and "{" in s:
        s = _BRACED_LIMIT_OP_RE.sub(r"\\\1\\limits", s)
    if r"\(" in s or r"\)" in s:
        s = _LEAKED_PAREN_DELIM_RE.sub("", s).strip()
    s = _repair_invalid_integral_diff_limits(s)
    if s.rstrip().endswith("\\") and not s.rstrip().endswith("\\\\"):
        s = _STRAY_TRAILING_BS_RE.sub("", s).strip()
    return s


def _merge_fragmented_numbered_equation_lines(text: str) -> str:
    """Coalesce fragmented inline ``$...$`` spans or unwrapped pure-algebra numbered exercise lines."""
    lines = text.splitlines()
    changed = False
    out_lines: list[str] = []
    for line in lines:
        m = _NUMBERED_EQ_LINE_RE.match(line)
        if m:
            prefix, rest = m.group(1), m.group(2).strip()
            if not _NON_LATIN_SCRIPT_RE.search(rest):
                if rest.count("$") >= 2:
                    outside = re.sub(r"(?<!\\)\$[^$\n]+?(?<!\\)\$", " ", rest)
                    if _OUTSIDE_MATH_ALGEBRA_RE.search(outside):
                        no_tex = re.sub(r"\\[A-Za-z]+", " ", rest)
                        prose_words = [
                            w
                            for w in re.findall(r"[A-Za-z\u00c0-\u024f]{4,}", no_tex)
                            if w.lower() not in _MATH_FUNC_WORDS
                        ]
                        if not prose_words:
                            trail = ""
                            core = rest
                            if core and core[-1] in ".;,":
                                trail = core[-1]
                                core = core[:-1].strip()
                            merged = re.sub(r"(?<!\\)\$", "", core)
                            merged = re.sub(r"\s+", " ", merged).strip()
                            if merged:
                                out_lines.append(f"{prefix}${merged}${trail}")
                                changed = True
                                continue
                elif "$" not in rest and any(c in rest for c in "[{=^"):
                    if len(_UNWRAPPED_ALGEBRA_OPS_RE.findall(rest)) >= 4 and not re.findall(
                        r"[A-Za-z\u00c0-\u024f]{3,}", rest
                    ):
                        trail = ""
                        core = rest
                        if core and core[-1] in ".;,":
                            trail = core[-1]
                            core = core[:-1].strip()
                        if core:
                            core_tex = core.replace("{", r"\{").replace("}", r"\}")
                            out_lines.append(f"{prefix}${core_tex}${trail}")
                            changed = True
                            continue
        out_lines.append(line)
    return "\n".join(out_lines) if changed else text


def _merge_comma_adjacent_inline_equations(text: str) -> str:
    """Merge comma-adjacent inline relational equations (``$eq1$, $eq2$`` -> ``$eq1, eq2$``)."""
    if "$" not in text or "," not in text:
        return text

    def _rep(m: re.Match[str]) -> str:
        a = m.group(1).strip()
        mid = (m.group(2) or "").strip()
        b = m.group(3).strip()
        if "=" in a and "=" in b:
            if mid:
                return f"${a}, \\{mid} {b}$"
            return f"${a}, {b}$"
        return m.group(0)

    return _COMMA_ADJ_EQS_RE.sub(_rep, text)


def normalize_inline_math(text: str) -> str:
    """Normalize inline ``$...$`` spacing, merge split math-glue spans, and wrap bare Unicode math."""
    s = text.replace("$$", "$")
    s = _merge_fragmented_numbered_equation_lines(s)
    s = _merge_comma_adjacent_inline_equations(s)
    if "$" in s:
        def _merge_split(m: re.Match[str]) -> str:
            left = m.group("left").strip()
            right = m.group("right").strip()
            glue = m.group("glue").strip()
            if not (_SPLIT_LEFT_TAIL_RE.search(left) or _SPLIT_RIGHT_HEAD_RE.search(right)):
                return m.group(0)
            right_clean = normalize_display_formula_hygiene(right)
            return f"${left} \\text{{{glue} }} {right_clean}$"

        s = _SPLIT_INLINE_GLUE_RE.sub(_merge_split, s)
    s = _wrap_bare_unicode_math_outside_dollars(s)
    matches = list(_INLINE_DOLLAR_RE.finditer(s))
    if len(matches) == 0 or (len(matches) & 1):
        return s
    parts: list[str] = []
    last = 0
    n = len(s)
    for i in range(0, len(matches), 2):
        left, right = matches[i], matches[i + 1]
        parts.append(s[last : left.start()])
        if left.start() > 0 and not s[left.start() - 1].isspace():
            parts.append(" ")
        inner = repair_invalid_latex_syntax(s[left.end() : right.start()].strip())
        parts.append(f"${inner}$")
        if right.end() < n and not s[right.end()].isspace():
            parts.append(" ")
        last = right.end()
    parts.append(s[last:])
    return "".join(parts)


def sanitize_latex(latex: str) -> str:
    """Sanitize display formula LaTeX for clean compilation and CDM evaluation."""
    s = latex.strip()
    for left, right in (("$$", "$$"), ("\\[", "\\]"), ("\\(", "\\)"), ("$", "$")):
        if s.startswith(left) and s.endswith(right) and len(s) > len(left) + len(right):
            s = s[len(left) : -len(right)].strip()
    while s.startswith("$$"):
        s = s[2:].strip()
    while s.endswith("$$"):
        s = s[:-2].strip()
    s = re.sub(r"^\s*\\[\[\(]\s*", "", s)
    s = re.sub(r"\s*\\[\]\)]\s*$", "", s)
    # Strip any stray unescaped '$' / '$$' left inside display-math body (prevents TeX math-mode crash & odd $$ parity)
    if "$" in s:
        s = re.sub(r"(?<!\\)\$+", "", s).strip()
    s = _try_fix_begin_end(s)
    # General standard TeX Live hygiene: consecutive Unicode superscripts -> ^{...}, \dbinom/\tbinom -> \binom,
    # strip trailing leader-dot or quad-padded numeric equation tags (strictly requires digit-bearing tag).
    if _UNICODE_SUP_RUN_RE.search(s):
        s = _UNICODE_SUP_RUN_RE.sub(lambda m: "^{" + m.group(0).translate(_UNICODE_SUP_TRANS) + "}", s)
    for u_ch, tex_cmd in _UNICODE_MATH_TO_LATEX.items():
        if u_ch in s:
            s = s.replace(u_ch, tex_cmd)
    if _DTBINOM_RE.search(s):
        s = _DTBINOM_RE.sub(r"\\binom", s)
    stripped_eq = _TRAILING_LEADER_EQTAG_RE.sub("", s).strip()
    if stripped_eq:
        s = stripped_eq
    stripped_quad = _TRAILING_QUAD_EQTAG_RE.sub("", s).strip()
    if stripped_quad:
        s = stripped_quad
    s = re.sub(r"(?<!\\)%", r"\\%", s)
    # Repair illegal {\hline / {{\hline wrapped inside braces (causes TeX \misplaced \noalign crash)
    s = _ILLEGAL_HLINE_RE.sub(r"\\hline ", s)
    s = repair_invalid_latex_syntax(s)

    out_chars: list[str] = []
    depth = 0
    i = 0
    n = len(s)
    while i < n:
        ch = s[i]
        if ch == "\\" and i + 1 < n:
            out_chars.append(s[i : i + 2])
            i += 2
            continue
        if ch == "{":
            depth += 1
            out_chars.append(ch)
        elif ch == "}":
            if depth > 0:
                depth -= 1
                out_chars.append(ch)
        else:
            out_chars.append(ch)
        i += 1
    s = "".join(out_chars)
    if 0 < depth <= 4:
        s = s + ("}" * depth)

    left_cnt = len(re.findall(r"\\left(?![A-Za-z])", s))
    right_cnt = len(re.findall(r"\\right(?![A-Za-z])", s))
    if left_cnt > right_cnt and (left_cnt - right_cnt) <= 3:
        s = s + (" \\right." * (left_cnt - right_cnt))
    elif right_cnt > left_cnt and (right_cnt - left_cnt) <= 2:
        lr_depth = 0
        rebuilt: list[str] = []
        last = 0
        for m in re.finditer(r"\\(left|right)(?![A-Za-z])", s):
            rebuilt.append(s[last : m.start()])
            if m.group(1) == "left":
                lr_depth += 1
                rebuilt.append(m.group(0))
            elif lr_depth > 0:
                lr_depth -= 1
                rebuilt.append(m.group(0))
            last = m.end()
        rebuilt.append(s[last:])
        s = "".join(rebuilt)
    return s.strip()


_STACKED_CONJ_ROW_RE = re.compile(
    r"^(?:\\(?:text|mathrm|operatorname)\s*\{\s*(?:and|or|,)\s*\}|and|or|,)\s*$",
    re.I,
)
_STACKED_REL_OP_RE = re.compile(r"(?:=|\\le(?:q)?\b|\\ge(?:q)?\b|\\neq\b|\\approx\b|<|>)")
_STACKED_LEADING_CONT_RE = re.compile(
    r"^(?:&|\s)*(?:=|\+|-|\\le(?:q)?\b|\\ge(?:q)?\b|\\neq\b|\\approx\b|\\equiv\b|\\implies\b|\\Rightarrow\b|<|>)"
)


def _split_top_level(body: str, sep: str) -> list[str] | None:
    """Split LaTeX ``body`` on top-level separator (``'\\\\'`` or ``'&'``) outside nested braces/environments."""
    parts: list[str] = []
    depth = 0
    envs: list[str] = []
    start = 0
    i = 0
    n = len(body)
    seplen = len(sep)
    while i < n:
        m_env = _BEGIN_END_RE.match(body, i)
        if m_env:
            if m_env.group(1) is not None:
                envs.append(m_env.group(1))
            else:
                if not envs or envs.pop() != m_env.group(2):
                    return None
            i = m_env.end()
            continue
        if depth == 0 and not envs and body.startswith(sep, i):
            parts.append(body[start:i])
            i += seplen
            start = i
            continue
        if body[i] == "\\":
            if i + 1 < n and body[i + 1].isalpha():
                i += 2
                while i < n and body[i].isalpha():
                    i += 1
            else:
                i += 2
            continue
        if body[i] == "{":
            depth += 1
        elif body[i] == "}":
            depth -= 1
            if depth < 0:
                return None
        i += 1
    if depth != 0 or envs:
        return None
    parts.append(body[start:])
    return parts


def _has_balanced_delims(expr: str) -> bool:
    """Return True when ``{}`` braces and ``\\left``/``\\right`` commands are balanced."""
    depth = 0
    i = 0
    n = len(expr)
    while i < n:
        ch = expr[i]
        if ch == "\\" and i + 1 < n:
            i += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth < 0:
                return False
        i += 1
    if depth != 0:
        return False
    left_cnt = len(re.findall(r"\\left(?![A-Za-z])", expr))
    right_cnt = len(re.findall(r"\\right(?![A-Za-z])", expr))
    return left_cnt == right_cnt


def _binary_runs(mask: Any, *, max_gap: int = 0) -> list[tuple[int, int]]:
    import numpy as np

    xs = np.flatnonzero(mask)
    if len(xs) == 0:
        return []
    groups: list[list[int]] = []
    for x in xs:
        xi = int(x)
        if groups and xi - groups[-1][-1] <= max_gap + 1:
            groups[-1].append(xi)
        else:
            groups.append([xi])
    return [(g[0], g[-1] + 1) for g in groups]


def _split_top_level_integral_sum(expr: str) -> list[str]:
    """Split a top-level sum/difference of ``\\int`` terms (keeping trailing ``+``/``-`` on non-final terms)."""
    s = (expr or "").strip()
    if s.count(r"\int") < 2:
        return []
    brace_d = paren_d = brack_d = 0
    split_pts: list[int] = []
    i = 0
    n = len(s)
    while i < n:
        ch = s[i]
        if ch == "\\" and i + 1 < n:
            m = re.match(r"\\[A-Za-z]+|\\.", s[i:])
            i += len(m.group()) if m else 2
            continue
        if ch == "{":
            brace_d += 1
        elif ch == "}":
            brace_d = max(0, brace_d - 1)
        elif ch == "(":
            paren_d += 1
        elif ch == ")":
            paren_d = max(0, paren_d - 1)
        elif ch == "[":
            brack_d += 1
        elif ch == "]":
            brack_d = max(0, brack_d - 1)
        elif brace_d == 0 and paren_d == 0 and brack_d == 0 and ch in ("+", "-"):
            rest = s[i + 1 :].lstrip()
            if rest.startswith(r"\int"):
                split_pts.append(i + 1)
        i += 1
    if not split_pts:
        return []
    parts: list[str] = []
    prev = 0
    for pt in split_pts:
        seg = s[prev:pt].strip()
        if seg:
            parts.append(seg)
        prev = pt
    tail = s[prev:].strip()
    if tail:
        parts.append(tail)
    if len(parts) < 2:
        return []
    if any(r"\int" not in p or len(p) < 16 or not _has_balanced_delims(p) for p in parts):
        return []
    return parts


def split_stacked_display_equations(
    rgb: Image.Image,
    blk: LayoutBlock,
    *,
    metrics: Counter[str] | None = None,
) -> list[LayoutBlock]:
    """Split a merged multi-equation display formula block into individual stacked equations.

    Strictly gated for **0% false positives** on single-line formulas, piecewise ``cases``/``\\left\\{``
    systems, and multi-line aligned derivations (e.g. ``a = b \\\\ = c``):

    - **Case A (Conjunction-separated array/aligned equations)**:
      ``\\begin{array|aligned|align|gather} ... \\\\ \\text{and} \\\\ ... \\end{...}`` (without
      ``\\left\\{`` / ``cases``) containing ``>= 2`` complete independent relational equations.
    - **Case B (Tall multi-line summed integral block)**:
      Crop height ``>= 140 px`` and aspect ``w / h < 2.2`` containing ``>= 2`` top-level ``\\int``
      terms joined by ``+`` / ``-`` AND visually confirmed to have ``>= len(terms)`` separated
      horizontal ink bands in ``rgb``.
    """
    if blk.block_type not in FORMULA_BLOCK_TYPES or blk.angle != 0:
        return [blk]
    s = (blk.content or "").strip()
    if len(s) < 20:
        return [blk]

    b0, b1, b2, b3 = blk.bbox_norm

    def _emit_vertical_split(eqs: list[str], metric_key: str) -> list[LayoutBlock]:
        m = len(eqs)
        if m < 2:
            return [blk]
        if metrics is not None:
            metrics[metric_key] += 1
        out: list[LayoutBlock] = []
        dh = (b3 - b1) / float(m)
        for idx, eq in enumerate(eqs):
            out.append(
                LayoutBlock(
                    blk.block_type,
                    (b0, b1 + idx * dh, b2, b1 + (idx + 1) * dh),
                    0,
                    eq,
                    logprob_stats=blk.logprob_stats,
                )
            )
        return out

    # Case A: Conjunction-separated stacked equations inside array/aligned/gather (NEVER piecewise/cases!)
    if r"\begin{" in s and r"\left\{" not in s and r"\begin{cases}" not in s:
        m_env = re.fullmatch(
            r"\\begin\{(array|aligned|align\*?|gather\*?)\}(?:\{[^}]*\})?\s*(.*?)\s*\\end\{\1\}",
            s,
            flags=re.S,
        )
        if m_env:
            body = m_env.group(2)
            rows = _split_top_level(body, r"\\")
            if rows and len(rows) >= 3:
                has_conj = False
                eq_rows: list[str] = []
                valid_case_a = True
                for r in rows:
                    cleaned = re.sub(r"(?<!\\)&", " ", r).strip()
                    if not cleaned:
                        continue
                    if _STACKED_CONJ_ROW_RE.fullmatch(cleaned):
                        has_conj = True
                        continue
                    if _STACKED_LEADING_CONT_RE.match(cleaned):
                        valid_case_a = False
                        break
                    rel_m = _STACKED_REL_OP_RE.search(cleaned)
                    if (
                        rel_m is None
                        or not cleaned[: rel_m.start()].strip()
                        or not cleaned[rel_m.end() :].strip()
                        or not _has_balanced_delims(cleaned)
                    ):
                        valid_case_a = False
                        break
                    eq_rows.append(cleaned)
                if valid_case_a and has_conj and len(eq_rows) >= 2:
                    return _emit_vertical_split(eq_rows, "stacked_equations_conj_split")

    # Case B: Tall display block with >= 2 top-level \int terms visually stacked across horizontal ink bands
    if r"\begin{" not in s and s.count(r"\int") >= 2:
        terms = _split_top_level_integral_sum(s)
        if len(terms) >= 2:
            import numpy as np

            w, h = rgb.size
            box = [round(v * (w if i % 2 == 0 else h)) for i, v in enumerate(blk.bbox_norm)]
            if 0 <= box[0] < box[2] <= w and 0 <= box[1] < box[3] <= h:
                cw, ch = box[2] - box[0], box[3] - box[1]
                if ch >= 140 and cw >= 60 and (cw / float(ch)) < 2.2:
                    gray = np.asarray(rgb.convert("L").crop(box))
                    p85 = float(np.percentile(gray, 85))
                    ink = (gray < max(60.0, p85 - 35.0)).astype(np.uint8)
                    row_ink = ink.sum(axis=1)
                    active = row_ink > max(2, int(0.015 * cw))
                    min_gap = max(3, int(0.02 * ch))
                    bands = [
                        (y0, y1)
                        for y0, y1 in _binary_runs(active, max_gap=max(1, min_gap - 1))
                        if (y1 - y0) >= max(10, int(0.08 * ch))
                    ]
                    if len(bands) >= len(terms):
                        return _emit_vertical_split(terms, "stacked_integrals_split")

    return [blk]


_PROSE_TABLE_PURE_NUM_RE = re.compile(
    r"^\s*[+-]?(?:[¥￥$€£]\s*)?\(?[\d,]+(?:\.\d+)?\)?\s*%?\s*$"
)
_PROSE_TABLE_SENT_END_RE = re.compile(r"(?:[.!?](?:\s|$)|[。！？])")


def demote_unruled_single_col_prose_table(
    crop: Image.Image,
    blk: LayoutBlock,
    *,
    metrics: Counter[str] | None = None,
) -> LayoutBlock:
    """Demote a prose block mislabeled as ``table`` back to ``text`` with zero financial/data table FPs.

    Two strictly guarded regimes:
    1. **Sparse multi-sentence prose wrapper** (1-2 columns):
       - ``avg_cols <= 2.0`` and ``max_cols <= 2``, total cells ``<= 12``
       - ``>= 1`` cell has ``> 300`` chars AND ``>= 3`` sentence endings (``. ``, ``! ``, ``? ``, ``。``, ``！``, ``？``)
       - ``< 15%`` of non-empty cells are pure numeric/currency/percentage values
    2. **Borderless 1-column prose block**:
       - Single valid HTML grid with ``width == 1`` and ``rows >= 1`` (zero dot-leaders ``...``)
       - Visual ruling check confirms ZERO sustained horizontal or vertical table ruling lines in ``crop``
       - Natural-language prose sentences (or >=12-char 1x1 alphabetic/CJK prose line)
    """
    if blk.block_type != "table" or blk.angle != 0 or "<table" not in (blk.content or "").lower():
        return blk
    gs = parse_html_grids(blk.content or "")
    if len(gs) != 1:
        return blk
    g = gs[0]
    if g["rows"] < 1 or g["holes"] or g["conflicts"] or g["span_beyond_rows"]:
        return blk

    ordered_cells = sorted(g["cells"], key=lambda x: (x["row"], x["col"]))
    cells = [str(c.get("text", "")).strip() for c in ordered_cells]
    nonempty = [c for c in cells if c]
    if not nonempty:
        return blk

    # Regime 1: Sparse multi-sentence prose wrapper (<=2 cols, <=12 cells, long multi-sentence prose, <15% numeric)
    # Strictly protects genuine 2-column Key/Description tables (short header row, asymmetric key->description cols, or visual grid rulings).
    max_cols = int(g["width"])
    avg_cols = float(len(g["cells"])) / float(max(1, int(g["rows"])))
    if 1 <= max_cols <= 2 and avg_cols <= 2.0 and len(g["cells"]) <= 12:
        has_long_prose_cell = any(
            len(c) > 300 and len(_PROSE_TABLE_SENT_END_RE.findall(c)) >= 3 for c in nonempty
        )
        if has_long_prose_cell:
            num_cells = sum(1 for c in nonempty if _PROSE_TABLE_PURE_NUM_RE.fullmatch(c))
            if (float(num_cells) / float(len(nonempty))) < 0.15:
                allow_demote = True
                if max_cols == 2:
                    col0_vals = [str(c.get("text", "")).strip() for c in ordered_cells if int(c["col"]) == 0 and str(c.get("text", "")).strip()]
                    col1_vals = [str(c.get("text", "")).strip() for c in ordered_cells if int(c["col"]) == 1 and str(c.get("text", "")).strip()]
                    if col0_vals and col1_vals:
                        row0_vals = [str(c.get("text", "")).strip() for c in ordered_cells if int(c["row"]) == 0 and str(c.get("text", "")).strip()]
                        has_two_short_headers = (
                            len(row0_vals) == 2
                            and row0_vals[0].lower() != row0_vals[1].lower()
                            and all(
                                len(v) <= 35 and len(v.split()) <= 4 and not _PROSE_TABLE_SENT_END_RE.search(v)
                                for v in row0_vals
                            )
                        )
                        c0_mean = sum(len(v) for v in col0_vals) / float(len(col0_vals))
                        c1_mean = sum(len(v) for v in col1_vals) / float(len(col1_vals))
                        is_key_desc_asymmetric = c0_mean <= 60.0 and c1_mean >= 2.5 * max(1.0, c0_mean)
                        has_visual_rulings = False
                        cw, ch = crop.size
                        if cw >= 40 and ch >= 20:
                            try:
                                import cv2
                                import numpy as np
                                gray_r1 = np.asarray(crop.convert("L"))
                                ink_r1 = (gray_r1 < 165).astype(np.uint8)
                                hl_r1 = cv2.morphologyEx(ink_r1, cv2.MORPH_OPEN, np.ones((1, max(24, int(cw * 0.55))), np.uint8))
                                vl_r1 = cv2.morphologyEx(ink_r1, cv2.MORPH_OPEN, np.ones((max(16, int(ch * 0.55)), 1), np.uint8))
                                has_visual_rulings = bool(
                                    int(hl_r1.sum()) > max(24, int(cw * 0.55)) or int(vl_r1.sum()) > max(16, int(ch * 0.55))
                                )
                            except Exception:
                                has_visual_rulings = False
                        if has_two_short_headers or is_key_desc_asymmetric or has_visual_rulings:
                            allow_demote = False
                if allow_demote:
                    if metrics is not None:
                        metrics["sparse_prose_table_demoted"] += 1
                        metrics["single_col_prose_table_demoted"] += 1
                    return LayoutBlock(
                        "text",
                        blk.bbox_norm,
                        blk.angle,
                        "\n\n".join(nonempty),
                        polygon_norm=blk.polygon_norm,
                        logprob_stats=blk.logprob_stats,
                    )

    # Regime 2: Existing strict borderless 1-column prose demotion
    if g["width"] != 1:
        return blk
    if g["rows"] == 1:
        only = nonempty[0]
        if len(only) < 12 or not re.search(r"[A-Za-z\u4e00-\u9fff]", only):
            return blk
    else:
        if len(nonempty) < 2 or any("..." in c for c in nonempty):
            return blk
        sent = sum(
            1
            for c in nonempty
            if (c.endswith(".") and len(c.split()) >= 4)
            or (" — " in c and "," in c and len(c.split()) >= 6)
            or (": " in c and len(c.split()) >= 5 and c.endswith("."))
        )
        if sent < max(2, int(0.6 * len(nonempty))):
            return blk
    cw, ch = crop.size
    if cw >= 40 and ch >= 20:
        try:
            import cv2
            import numpy as np
        except Exception:
            return blk
        gray = np.asarray(crop.convert("L"))
        ink = (gray < 165).astype(np.uint8)
        h_lines = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, max(24, int(cw * 0.55))), np.uint8))
        v_lines = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((max(16, int(ch * 0.55)), 1), np.uint8))
        if int(h_lines.sum()) > max(24, int(cw * 0.55)) or int(v_lines.sum()) > max(16, int(ch * 0.55)):
            return blk
    if metrics is not None:
        metrics["single_col_prose_table_demoted"] += 1
    return LayoutBlock(
        "text",
        blk.bbox_norm,
        blk.angle,
        "\n\n".join(nonempty),
        polygon_norm=blk.polygon_norm,
        logprob_stats=blk.logprob_stats,
    )


def format_block_content(block_type: str, raw_content: str) -> str:
    """Normalize raw Stage-2 VLM output into clean Markdown / HTML / LaTeX."""
    s = (raw_content or "").strip()
    for tok in ("<|im_end|>", "<|endoftext|>", "<|end|>", "<|pad|>"):
        s = s.replace(tok, "")
    s = s.strip()
    if not s:
        return ""
    # Filter known empty-box Korean training hallucination from the 1.2B base checkpoint
    if "의대 증원" in s and "연세대" in s:
        return ""
    btype = (block_type or "").strip().lower()
    if btype == "diagram":
        repaired_mer, _was_rep = validate_and_repair_mermaid(s)
        return repaired_mer
    if btype == "table" or ("<fcel>" in s and "<nl>" in s):
        if "<table" in s.lower() and "<fcel>" not in s:
            return repair_html_table(s)
        ok, _ = validate_otsl(s)
        if ok:
            return repair_html_table(otsl_to_html(s))
        if "<fcel>" in s or "<ecel>" in s or "<nl>" in s:
            try:
                return repair_html_table(otsl_to_html_lenient(s))
            except Exception:
                pass
        return s
    if btype in FORMULA_BLOCK_TYPES:
        return sanitize_latex(s)
    if btype == "title":
        return re.sub(r"\n\s*", " ", s).strip()
    if btype == "text":
        return normalize_inline_math(s)
    return s


def _count_table_structure(raw_text: str) -> tuple[int, int, bool]:
    """Return ``(num_rows, num_cells, is_valid_otsl)`` for OTSL or HTML table output."""
    s = (raw_text or "").strip()
    if not s:
        return 0, 0, False
    if "<fcel>" in s or "<ecel>" in s or "<nl>" in s:
        ok, _ = validate_otsl(s)
        n_cells = len(_OTSL_CELL_TAG_RE.findall(s)) + s.count("<ched>")
        rows = [r for r in s.split("<nl>") if r.strip()]
        return len(rows), n_cells, ok
    if "<table" in s.lower() or "<tr" in s.lower():
        n_rows = len(re.findall(r"<tr\b", s, re.IGNORECASE))
        n_cells = len(re.findall(r"<(?:td|th)\b", s, re.IGNORECASE))
        return n_rows, n_cells, False
    return 0, 0, False


def _has_consecutive_identical_rows(raw_text: str, *, min_repeats: int = 20, min_row_len: int = 24) -> bool:
    """Detect runaway row-level loops (many consecutive identical non-trivial rows)."""
    if "<nl>" in raw_text:
        rows = [r.strip() for r in raw_text.split("<nl>") if r.strip()]
    elif "</tr>" in raw_text.lower():
        rows = [r.strip() for r in re.split(r"</tr>", raw_text, flags=re.IGNORECASE) if r.strip()]
    else:
        return False
    run = 1
    prev = ""
    for row in rows:
        if len(row) >= min_row_len and row == prev:
            run += 1
            if run >= min_repeats:
                return True
        else:
            prev = row
            run = 1
    return False


def _has_identical_otsl_row_loop(raw_text: str) -> bool:
    """Catch single- or multi-column OTSL identical-row repetition attractors (e.g. ``<fcel>381,024.65<nl>`` x N).

    Checks normalized OTSL rows by visible cell text (ignoring empty/1-2 char placeholders)
    and flags runs of ``>= 12`` identical rows or dominant ``>= 6``-row runs occupying ``>= 60%`` of a table.
    """
    if "<nl>" not in raw_text or ("<fcel>" not in raw_text and "<ched>" not in raw_text):
        return False
    rows = [re.sub(r"\s+", " ", r).strip() for r in raw_text.split("<nl>") if r.strip()]
    n = len(rows)
    if n < 6:
        return False
    max_run = 1
    cur_run = 1
    prev = ""
    for row in rows:
        vis = _STRIP_TAGS_RE.sub("", row).strip()
        if len(vis) >= 4 and row == prev:
            cur_run += 1
            if cur_run > max_run:
                max_run = cur_run
        else:
            prev = row
            cur_run = 1
    if max_run >= 12:
        return True
    if max_run >= 6 and (float(max_run) / float(n)) >= 0.60:
        return True
    return False


def _has_hard_table_loop(raw_text: str) -> bool:
    """Detect indisputable runaway table loops (huge span/empty runs, phrase loops, identical-row runs)."""
    s = (raw_text or "").strip()
    if len(s) < 70:
        return False
    if _TRAILING_EMPTY_OTSL_RE.search(s) or _TRAILING_EMPTY_TD_RE.search(s):
        return True
    if len(s) < 160:
        return False
    if (
        ("<ecel>" * 64) in s
        or ("<lcel>" * 64) in s
        or ("<ucel>" * 64) in s
        or ("<nl>" * 24) in s
        or ("<td></td>" * 64) in s
    ):
        return True
    if _TABLE_LOOP_PHRASE_RE.search(s):
        return True
    if _has_consecutive_identical_rows(s, min_repeats=20, min_row_len=24):
        return True
    if _has_identical_otsl_row_loop(s):
        return True
    return False


def _is_well_structured_multi_row_table(raw_text: str) -> bool:
    """Return True for cleanly closed multi-row tables (allowing minor 1-cell width jitter repaired by otsl_to_html)."""
    s = (raw_text or "").strip()
    if not s:
        return False
    if "<fcel>" in s or "<ecel>" in s:
        if not s.endswith("<nl>"):
            return False
        rows = [r for r in s.split("<nl>") if r.strip()]
        if len(rows) < 2:
            return False
        return validate_otsl(s)[0] or otsl_grid_consistency(s) >= 0.70
    low = s.lower()
    if "<table" in low and low.endswith("</table>"):
        return len(re.findall(r"<tr\b", s, re.IGNORECASE)) >= 2
    return False


def _normalize_loop_template(segment: str) -> str:
    """Normalize incrementing single-letter variables, Greek symbols, and numbers into placeholders."""
    s = (segment or "").strip()
    if not s:
        return ""
    s = s.replace("$$", "$")
    s = _GREEK_LATEX_RE.sub("<V>", s)
    s = _GREEK_UNICODE_RE.sub("<V>", s)
    s = _NUM_TOKEN_RE.sub("<N>", s)
    s = _CJK_ORDINAL_RE.sub("<N>", s)
    s = _SINGLE_LATIN_VAR_RE.sub("<V>", s)
    s = re.sub(r"\s+", " ", s).strip()
    s = _TEMPLATE_BULLET_RE.sub("", s).strip()
    return s


def _template_lexical_mass(template: str) -> int:
    """Measure non-placeholder prose/lexical content in a normalized template (0 for pure math matrices)."""
    stripped = _BEGIN_END_RE.sub(" ", template)
    stripped = stripped.replace("<V>", " ").replace("<N>", " ")
    stripped = _LATEX_CMD_NAME_RE.sub(" ", stripped)
    cjk_chars = len(_CJK_CHAR_RE.findall(stripped))
    ascii_chars = sum(len(w) for w in _ASCII_WORD_RE.findall(stripped))
    return 2 * cjk_chars + ascii_chars


def _latex_envs_balanced(text: str) -> bool:
    """Stack-based LaTeX ``\\begin{...}`` / ``\\end{...}`` balance check supporting nested environments."""
    stack: list[str] = []
    for kind, env_name in _LATEX_ENV_TOKEN_RE.findall(text):
        env = env_name.strip()
        if kind == "begin":
            stack.append(env)
        else:
            if not stack or stack[-1] != env:
                return False
            stack.pop()
    return not stack


def _is_closed_matrix_like_env(text: str) -> bool:
    """Return True when ``text`` contains a balanced matrix/array/cases/aligned environment."""
    if not _MATRIX_ENV_RE.search(text):
        return False
    return _latex_envs_balanced(text)


def _split_segments_with_offsets(text: str, splitter: re.Pattern[str]) -> list[tuple[str, int, int]]:
    """Split ``text`` into ``(segment_text, start_offset, end_offset)`` preserving exact boundaries."""
    parts: list[tuple[str, int, int]] = []
    pos = 0
    for m in splitter.finditer(text):
        seg = text[pos : m.start()]
        if seg.strip():
            parts.append((seg, pos, m.start()))
        pos = m.end()
    if pos < len(text) and text[pos:].strip():
        parts.append((text[pos:], pos, len(text)))
    return parts


def _find_template_loop_in_segments(
    text_len: int,
    segments: list[tuple[str, int, int]],
    *,
    min_mass: int,
    min_consecutive: int,
    min_run_chars: int,
    allow_dominant_share: bool,
    allow_low_mass_math: bool,
    is_closed_matrix: bool,
) -> int | None:
    """Return the character cut offset right after the first occurrence of a template loop, or None."""
    if len(segments) < min_consecutive:
        return None
    prev_tmpl = ""
    run_len = 0
    run_chars = 0
    first_end = 0
    tmpl_counts: Counter[str] = Counter()
    tmpl_chars: Counter[str] = Counter()
    tmpl_first_end: dict[str, int] = {}

    for seg, _start, end in segments:
        tmpl = _normalize_loop_template(seg)
        if not tmpl:
            prev_tmpl = ""
            run_len = 0
            run_chars = 0
            continue
        seg_len = len(seg.strip())
        mass = _template_lexical_mass(tmpl)
        if mass >= min_mass:
            tmpl_counts[tmpl] += 1
            tmpl_chars[tmpl] += seg_len
            if tmpl not in tmpl_first_end:
                tmpl_first_end[tmpl] = end

        if tmpl == prev_tmpl:
            run_len += 1
            run_chars += seg_len
        else:
            prev_tmpl = tmpl
            run_len = 1
            run_chars = seg_len
            first_end = end

        if mass >= min_mass and run_len >= min_consecutive and run_chars >= min_run_chars:
            return first_end
        if (
            allow_low_mass_math
            and not is_closed_matrix
            and len(tmpl) >= 12
            and run_len >= 14
            and run_chars >= 200
        ):
            return first_end

    if allow_dominant_share and text_len >= 160:
        for tmpl, cnt in tmpl_counts.items():
            if cnt >= 6 and tmpl_chars[tmpl] >= int(text_len * 0.45):
                return tmpl_first_end[tmpl]
    return None


def _find_template_loop_onset(raw_text: str, block_type: str) -> int | None:
    """Detect template-normalized incrementing clause/line loops (e.g. ``a/b/c`` variable cycling)."""
    btype = (block_type or "").lower().strip()
    if btype == "table":
        return None
    s = (raw_text or "").strip()
    if len(s) < 120:
        return None
    is_closed_matrix = _is_closed_matrix_like_env(s)
    primary = _split_segments_with_offsets(s, _PRIMARY_SEG_SPLIT_RE)
    cut = _find_template_loop_in_segments(
        len(s),
        primary,
        min_mass=10,
        min_consecutive=5,
        min_run_chars=100,
        allow_dominant_share=True,
        allow_low_mass_math=True,
        is_closed_matrix=is_closed_matrix,
    )
    if cut is not None:
        return cut
    if len(s) >= 160:
        secondary = _split_segments_with_offsets(s, _SECONDARY_SEG_SPLIT_RE)
        return _find_template_loop_in_segments(
            len(s),
            secondary,
            min_mass=12,
            min_consecutive=5,
            min_run_chars=120,
            allow_dominant_share=False,
            allow_low_mass_math=False,
            is_closed_matrix=is_closed_matrix,
        )
    return None


def _find_exact_repeat_span(
    text: str,
    *,
    min_period: int = 12,
    max_period: int = 240,
    min_repeats: int = 4,
) -> tuple[int, int, int] | None:
    """Linear-time exact substring repeat detector for periods ``[min_period, max_period]``."""
    n = len(text)
    anchor_len = min(12, min_period)
    if n < min_period * min_repeats or anchor_len < 4:
        return None
    last_seen: dict[str, int] = {}
    for pos in range(0, n - anchor_len + 1):
        chunk = text[pos : pos + anchor_len]
        prev = last_seen.get(chunk)
        last_seen[chunk] = pos
        if prev is None:
            continue
        period = pos - prev
        if period < min_period or period > max_period:
            continue
        start = prev
        back_limit = max(0, prev - period)
        while start > back_limit and text[start - 1] == text[start - 1 + period]:
            start -= 1
        if start + period * min_repeats > n:
            continue
        sub = text[start : start + period]
        if len(set(sub.strip())) < 4:
            continue
        count = 1
        while start + (count + 1) * period <= n and text[start + count * period : start + (count + 1) * period] == sub:
            count += 1
        if count >= min_repeats:
            return start, period, count
    return None


def has_verbatim_hallucination(raw_text: str, block_type: str) -> bool:
    """Detect runaway or anomalous ``\\begin{verbatim}`` VLM hallucinations in non-code blocks."""
    s = (raw_text or "").strip()
    btype = (block_type or "").lower().strip()
    if len(s) < 20 or btype in ("table", "code"):
        return False
    n_begin = len(_VERBATIM_BEGIN_RE.findall(s))
    if n_begin == 0:
        return False
    if btype in FORMULA_BLOCK_TYPES:
        return True
    n_end = len(_VERBATIM_END_RE.findall(s))
    if n_begin != n_end:
        return True
    if _VERBATIM_BEGIN_RE.match(s) and ("$" in s or "。" in s or "；" in s):
        return True
    return False


def _has_formula_prose_hallucination(raw_text: str) -> bool:
    """Detect runaway multi-sentence Chinese explanatory prose hallucinated inside a formula block."""
    s = (raw_text or "").strip()
    if len(s) < 80:
        return False
    cjk_cnt = len(_CJK_CHAR_RE.findall(s))
    if cjk_cnt < 45:
        return False
    periods = s.count("。")
    semis = s.count("；")
    return periods >= 2 or (cjk_cnt >= 50 and (periods + semis) >= 3)


def find_numeric_repetition_or_counter_loop(text: str) -> tuple[int, int, str] | None:
    """Detect short-numeric repetition runs or bare monotonic counter hallucinations in non-table text.

    Catches runaway VLM numeric loops without false positives on clean numbered lists (which have
    words between numbers), tables (callers skip ``block_type == "table"``), or short calendar/axis
    strips (``1..31``):

    1. **Identical short numeric repeat** (``>= 10`` consecutive identical bare numbers, e.g.
       ``19. 19. 19. ...``, ``101 101 101 ...``, ``1. 1. 1. ...``).
    2. **Monotonic dotted hierarchical counter** (``>= 10`` consecutive bare dotted counters with
       matching prefix incrementing by ``+1``, e.g. ``1.2.3. 1.2.4. ... 1.2.27.``).
    3. **Monotonic bare integer counter** (``>= 16`` consecutive ``.``/``:``-punctuated bare integers
       incrementing by ``+1``, e.g. ``1. 2. 3. ... 299.`` or ``23: 24: ... 59``, or ``>= 33``
       space-separated bare integers incrementing by ``+1``, e.g. ``3 4 5 ... 65``).

    Returns ``(loop_start, keep_end, kind)`` where ``keep_end`` marks the end of the clean prefix.
    """
    s = text or ""
    if len(s) < 28:
        return None
    matches = list(_BARE_NUM_COUNTER_TOK_RE.finditer(s))
    if len(matches) < 10:
        return None

    toks: list[tuple[int, int, str, int, str]] = []
    for m in matches:
        toks.append((m.start(), m.end(), m.group(1), int(m.group(2)), m.group(3)))

    n = len(toks)
    i = 0
    while i < n:
        # 1. Identical short numeric repeat run (>= 10 consecutive identical bare numeric tokens)
        j = i + 1
        while j < n:
            gap = s[toks[j - 1][1] : toks[j][0]]
            if "\n" in gap or not _BARE_NUM_SEP_RE.match(gap):
                break
            if toks[j][2] == toks[i][2] and toks[j][3] == toks[i][3]:
                j += 1
            else:
                break
        if (j - i) >= 10:
            loop_start = toks[i][0]
            prefix_txt = s[:loop_start].strip()
            keep_end = loop_start if prefix_txt else toks[i][1]
            return loop_start, keep_end, "numeric_repeat_loop"

        # 2. Monotonic bare counter run (+1 steps, allowing at most 1 skipped integer per step)
        j = i + 1
        skips_used = 0
        punct_hits = 1 if toks[i][4] in (".", ":") else 0
        while j < n:
            gap = s[toks[j - 1][1] : toks[j][0]]
            if "\n" in gap or not _BARE_NUM_SEP_RE.match(gap):
                break
            if toks[j][2] != toks[i][2]:
                break
            diff = toks[j][3] - toks[j - 1][3]
            if diff == 1:
                if toks[j][4] in (".", ":") or "." in gap or ":" in gap:
                    punct_hits += 1
                j += 1
            elif diff == 2 and skips_used < 1 and (j - i) >= 3:
                skips_used += 1
                if toks[j][4] in (".", ":") or "." in gap or ":" in gap:
                    punct_hits += 1
                j += 1
            else:
                break
        run_len = j - i
        has_dotted_prefix = bool(toks[i][2])
        is_punctuated = punct_hits >= max(6, run_len // 2)
        if (
            (has_dotted_prefix and run_len >= 10)
            or (is_punctuated and run_len >= 16)
            or (run_len >= 33)
        ):
            loop_start = toks[i][0]
            prefix_txt = s[:loop_start].strip()
            keep_end = loop_start if prefix_txt else toks[i][1]
            return loop_start, keep_end, "monotonic_counter_loop"

        i += 1
    return None


def _is_decorative_rule_token(token: str) -> bool:
    """Return True when a short repeated token consists solely of decorative ASCII rule chars."""
    stripped = (token or "").strip()
    return bool(stripped) and all(ch in _DECORATIVE_RULE_CHARS for ch in stripped)


def has_degenerate_loop(raw_text: str, block_type: str) -> bool:
    """Detect degenerate repetition loops without false-positiving on large sparse tables or valid matrices."""
    s = (raw_text or "").strip()
    btype = (block_type or "").lower().strip()
    if not s:
        return False
    if btype != "table" and has_verbatim_hallucination(s, btype):
        return True
    if btype != "table" and find_numeric_repetition_or_counter_loop(s) is not None:
        return True
    if len(s) < 70:
        return False
    if btype != "table" and _UNDERLINE_LOOP_RE.search(s):
        return True
    if btype == "table":
        if _has_hard_table_loop(s):
            return True
        if len(s) < 160:
            return False
        # Cleanly closed multi-row tables (e.g. wide sparse 0/1 cladistic matrices or repeated unit rows
        # like `ppb`, even with minor 1-cell width jitter repaired by otsl_to_html) must NOT be
        # false-positived by intra-row cell repeats.
        if _is_well_structured_multi_row_table(s):
            return False
        if _TABLE_LOOP_HTML_RE.search(s) or _TABLE_LOOP_OTSL_RE.search(s):
            return True
        n = len(s)
        step = max(24, n // 48)
        for i in range(0, n - 120, step):
            for plen in (24, 36, 48):
                if i + plen * 5 > n:
                    continue
                sub = s[i : i + plen]
                if sub.strip() and len(_STRIP_TAGS_RE.sub("", sub).strip()) >= 4 and s[i : i + plen * 5] == sub * 5:
                    return True
        return False

    if _find_template_loop_onset(s, btype) is not None:
        return True
    is_formula = btype in FORMULA_BLOCK_TYPES
    if is_formula and _has_formula_prose_hallucination(s):
        return True
    if len(s) < 160:
        return False
    for ch in set(s):
        if not ch.isspace() and ch not in "_.-=*~#" and (ch * 18) in s:
            return True
    if is_formula and _FORMULA_SPACE_LOOP_RE.search(s):
        return True
    exact_min_repeats = 8 if (is_formula and _is_closed_matrix_like_env(s)) else 4
    if _find_exact_repeat_span(s, min_period=12, max_period=240, min_repeats=exact_min_repeats) is not None:
        return True
    if not is_formula:
        m_rep = _TEXT_LOOP_RE.search(s)
        if m_rep and len(set(m_rep.group(1).strip())) >= 4:
            return True
    if len(s) >= 200:
        for m_short in _SHORT_LOOP_RE.finditer(s):
            tok = m_short.group(1).strip()
            if tok and not _is_decorative_rule_token(tok):
                return True
    if find_short_period_loop_span(s) is not None:
        return True
    return False


_SHORT_PERIOD_LOOP_RE = re.compile(r"(.{4,12}?)\1{11,}")
_SHORT_PERIOD_ALNUM_RE = re.compile(r"[0-9A-Za-z\u4e00-\u9fff]")
_HTML_TD_CELL_RE = re.compile(r"(<(?:td|th)\b[^>]*>)(.*?)(</(?:td|th)>)", re.IGNORECASE | re.DOTALL)
_HTML_TR_BLOCK_RE = re.compile(r"<tr\b[^>]*>.*?</tr>", re.IGNORECASE | re.DOTALL)


def find_short_period_loop_span(
    text: str,
    *,
    min_period: int = 4,
    max_period: int = 12,
    min_repeats: int = 12,
) -> tuple[int, int, int] | None:
    """Detect ``>= min_repeats`` consecutive repeats of a 4-12 char non-decorative motif.

    Excludes pure whitespace, Markdown table dividers (``|---|``), and TOC dot leaders (``.....``)
    by requiring at least one alphanumeric or CJK character inside the repeating motif.
    Returns ``(start_idx, period, repeat_count)`` or ``None``.
    """
    s = text or ""
    if len(s) < min_period * min_repeats:
        return None
    for m in _SHORT_PERIOD_LOOP_RE.finditer(s):
        motif = m.group(1)
        if not (min_period <= len(motif) <= max_period):
            continue
        if not motif.strip() or not _SHORT_PERIOD_ALNUM_RE.search(motif):
            continue
        if all(ch in " .·…_-=*~|+-:#\\/\t" for ch in motif):
            continue
        rep_cnt = len(m.group(0)) // len(motif)
        if rep_cnt >= min_repeats:
            return m.start(), len(motif), rep_cnt
    return None


def _truncate_html_table_loop(html_s: str) -> str:
    """Deterministically truncate repeating row blocks or intra-cell loops in an HTML table and rebalance tags."""
    s = (html_s or "").strip()
    if not s or "<table" not in s.lower():
        return s

    tr_matches = list(_HTML_TR_BLOCK_RE.finditer(s))
    if len(tr_matches) >= 4:
        norm_rows = [re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", m.group(0))).strip() for m in tr_matches]
        n = len(norm_rows)
        cut_tr_idx: int | None = None
        for period in range(1, min(7, n // 4 + 1)):
            for start in range(0, n - period * 4 + 1):
                unit = norm_rows[start : start + period]
                if not any(u for u in unit):
                    continue
                reps = 1
                while start + (reps + 1) * period <= n and norm_rows[start + reps * period : start + (reps + 1) * period] == unit:
                    reps += 1
                if reps >= 4:
                    cut_tr_idx = start + period * 2
                    break
            if cut_tr_idx is not None:
                break
        if cut_tr_idx is not None and 0 < cut_tr_idx < n:
            cut_pos = tr_matches[cut_tr_idx - 1].end()
            s = s[:cut_pos] + "</table>"

    def _clean_cell(m: re.Match[str]) -> str:
        open_tag, inner, close_tag = m.group(1), m.group(2), m.group(3)
        if len(inner) >= 40 and (
            find_short_period_loop_span(inner) is not None
            or _find_exact_repeat_span(inner, min_period=12, max_period=240, min_repeats=4) is not None
            or find_numeric_repetition_or_counter_loop(inner) is not None
        ):
            cleaned_inner = truncate_degenerate_loop(inner, "text")
            return f"{open_tag}{cleaned_inner}{close_tag}"
        return m.group(0)

    s = _HTML_TD_CELL_RE.sub(_clean_cell, s)
    return repair_html_table(s)


def truncate_degenerate_loop(raw_text: str, block_type: str) -> str:
    """Deterministically strip runaway repetition tails and unclosed ``\\begin{verbatim}`` while preserving valid prefix."""
    orig = (raw_text or "").strip()
    btype = (block_type or "").lower().strip()
    if not orig:
        return orig
    if btype == "table":
        if "<table" in orig.lower():
            return _truncate_html_table_loop(orig)
        return orig

    s = orig
    truncated = False

    # 1. Strip runaway or illegal \begin{verbatim} wrappers
    if btype in FORMULA_BLOCK_TYPES:
        cleaned_v = _VERBATIM_END_RE.sub("", _VERBATIM_BEGIN_RE.sub("", s)).strip()
        if cleaned_v != s:
            s = cleaned_v
            truncated = True
    elif btype != "code" and _VERBATIM_BEGIN_RE.search(s):
        n_begin = len(_VERBATIM_BEGIN_RE.findall(s))
        n_end = len(_VERBATIM_END_RE.findall(s))
        if n_begin > n_end or has_verbatim_hallucination(s, btype):
            s = _VERBATIM_END_RE.sub("", _VERBATIM_BEGIN_RE.sub("", s)).strip()
            truncated = True

    # 2. Collapse runaway LaTeX spacing loops inside formulas
    if btype in FORMULA_BLOCK_TYPES and _FORMULA_SPACE_LOOP_RE.search(s):
        s = _FORMULA_SPACE_LOOP_RE.sub(r"\1", s).strip()
        truncated = True

    # 3. Cut off template-normalized incrementing clause/line loops (keep first occurrence)
    for _ in range(3):
        cut = _find_template_loop_onset(s, btype)
        if cut is None or cut <= 0 or cut >= len(s):
            break
        s = s[:cut].rstrip()
        truncated = True

    # 3b. Trim runaway multi-sentence Chinese prose hallucinated inside a formula block
    if btype in FORMULA_BLOCK_TYPES and _has_formula_prose_hallucination(s):
        first_period = s.find("。")
        if first_period > 0:
            s = s[:first_period].rstrip()
            truncated = True

    # 3c. Strip runaway numeric repetition / monotonic counter loop tails
    for _ in range(3):
        num_span = find_numeric_repetition_or_counter_loop(s)
        if num_span is None:
            break
        _loop_start, keep_end, _kind = num_span
        if 0 < keep_end < len(s):
            s = s[:keep_end].rstrip(" .,;:-")
            truncated = True
        else:
            break

    # 4. Cut off exact repeating substring tails (12..240 chars) and short token loops
    is_formula = btype in FORMULA_BLOCK_TYPES
    exact_min_repeats = 8 if (is_formula and _is_closed_matrix_like_env(s)) else 4
    for _ in range(2):
        span = _find_exact_repeat_span(s, min_period=12, max_period=240, min_repeats=exact_min_repeats)
        if span is None:
            break
        start, period, _cnt = span
        keep_end = start + period
        if keep_end < len(s):
            s = s[:keep_end].rstrip()
            truncated = True
        else:
            break

    if len(s) >= 200:
        for m_short in _SHORT_LOOP_RE.finditer(s):
            tok = m_short.group(1).strip()
            if tok and not _is_decorative_rule_token(tok):
                keep_end = m_short.start() + len(m_short.group(1))
                if keep_end < len(s):
                    s = s[:keep_end].rstrip()
                    truncated = True
                break

    for _ in range(3):
        sp = find_short_period_loop_span(s)
        if sp is None:
            break
        sp_start, sp_period, _sp_cnt = sp
        keep_end = sp_start + sp_period * 2
        if keep_end < len(s):
            s = s[:keep_end].rstrip()
            truncated = True
        else:
            break

    for ch in sorted(set(s)):
        if not ch.isspace() and ch not in "_.-=*~#" and (ch * 18) in s:
            s = re.sub(re.escape(ch) + r"{18,}", ch * 3, s).strip()
            truncated = True

    if truncated:
        s = s.rstrip("；;，, ")
        # Drop trailing broken inline math fragment if truncation split a `$...$` pair
        dollar_matches = list(_UNESCAPED_SINGLE_DOLLAR_RE.finditer(s))
        if len(dollar_matches) % 2 == 1:
            last_dollar = dollar_matches[-1].start()
            if last_dollar > 0:
                s = s[:last_dollar].rstrip("；;，, ")
        if is_formula and s:
            s = _try_fix_begin_end(s)

    return s.strip() or orig


def should_accept_loop_retry(orig_raw: str, retry_raw: str, block_type: str) -> bool:
    """Accept a loop-retry candidate when it recovers from a loop without catastrophically collapsing."""
    retry_s = (retry_raw or "").strip()
    if not retry_s:
        return False
    if block_type == "table":
        if _has_hard_table_loop(retry_s):
            return False
        orig_rows, orig_cells, orig_valid = _count_table_structure(orig_raw)
        retry_rows, retry_cells, retry_valid = _count_table_structure(retry_s)
        orig_hard = _has_hard_table_loop(orig_raw)
        if orig_hard:
            # Original had an indisputable hard loop (e.g. 1-row <lcel>*1000); accept any
            # non-hard-loop retry that recovers multi-row structure or is completely loop-free.
            if retry_cells == 0 and orig_cells > 0:
                return False
            return retry_rows > orig_rows or not has_degenerate_loop(retry_s, block_type)
        if has_degenerate_loop(retry_s, block_type):
            return False
        if orig_cells > 0 and retry_cells == 0:
            return False
        # Never overwrite a valid multi-row table with a collapsed tiny retry (e.g. 18 rows -> 1 row)
        if orig_valid and orig_rows >= 2 and not retry_valid and retry_cells < int(orig_cells * 0.80):
            return False
        if orig_rows >= 4 and retry_rows <= 2 and retry_cells < max(6, int(orig_cells * 0.45)):
            return False
        if orig_valid and orig_rows >= 2 and orig_cells >= 12 and retry_cells < max(4, int(orig_cells * 0.45)):
            return False
        return True
    if not has_degenerate_loop(retry_s, block_type):
        return True
    return _is_converged_underline_retry(orig_raw, retry_s, block_type)


_UNDERLINE_RUN_RE = re.compile(r"_{3,}")


def _is_converged_underline_retry(orig_raw: str, retry_raw: str, block_type: str) -> bool:
    """Accept a non-table retry whose only remaining issue is a clearly shorter fill-in-blank underline run.

    Worksheets legitimately contain many ``____`` blanks, so a penalized retry can still match
    ``_UNDERLINE_LOOP_RE`` even though it has converged (e.g. 94 -> 65 blanks). Accept it when the
    underline count shrank by >= 20%, the non-underline text is preserved, and no other loop remains.
    """
    if block_type == "table":
        return False
    orig_s = (orig_raw or "").strip()
    retry_s = (retry_raw or "").strip()
    if not (_UNDERLINE_LOOP_RE.search(orig_s) and _UNDERLINE_LOOP_RE.search(retry_s)):
        return False
    orig_runs = len(_UNDERLINE_RUN_RE.findall(orig_s))
    retry_runs = len(_UNDERLINE_RUN_RE.findall(retry_s))
    if orig_runs == 0 or retry_runs > int(orig_runs * 0.80):
        return False
    orig_body = " ".join(_UNDERLINE_RUN_RE.sub(" ", orig_s).split())
    retry_body = " ".join(_UNDERLINE_RUN_RE.sub(" ", retry_s).split())
    if len(retry_body) < int(len(orig_body) * 0.80):
        return False
    # Any loop other than the underline blanks must still reject the retry.
    return not has_degenerate_loop(retry_body, block_type)


# ==================== Single-Model Verifier & Test-Time Scaling v3.1 ====================


def _braces_balanced_fast(text: str) -> bool:
    depth = 0
    esc = False
    for ch in text:
        if esc:
            esc = False
            continue
        if ch == "\\":
            esc = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth < 0:
                return False
    return depth == 0


def _envs_balanced_fast(text: str) -> bool:
    stack: list[str] = []
    for kind, env in _LATEX_BEGIN_END_RE.findall(text):
        env_n = env.strip()
        if kind == "begin":
            stack.append(env_n)
        else:
            if not stack or stack[-1] != env_n:
                return False
            stack.pop()
    return len(stack) == 0


def _left_right_balanced_fast(text: str) -> bool:
    depth = 0
    for kind in _LATEX_LEFT_RIGHT_RE.findall(text):
        if kind == "left":
            depth += 1
        else:
            depth -= 1
            if depth < 0:
                return False
    return depth == 0


def _formula_hygiene_penalty(text: str) -> float:
    """Compute small [0, 0.25] penalty for standard TeX Live hygiene defects during MBR selection."""
    pen = 0.0
    if _FM_HYGIENE_UNI_RE.search(text):
        pen += 0.06
    if _DTBINOM_RE.search(text):
        pen += 0.04
    if _TRAILING_LEADER_EQTAG_RE.search(text) or _TRAILING_QUAD_EQTAG_RE.search(text):
        pen += 0.08
    if _FM_HYGIENE_UNESC_PCT_RE.search(text):
        pen += 0.05
    if not _left_right_balanced_fast(text):
        pen += 0.12
    return min(0.25, pen)


def needs_verifier_retry(raw_text: str, block_type: str) -> tuple[bool, str]:
    """Deterministic single-model verifier for syntax/structure defects."""
    s = (raw_text or "").strip()
    btype = (block_type or "").lower().strip()
    if btype in FORMULA_BLOCK_TYPES:
        if not s:
            return True, "formula_empty"
        if has_verbatim_hallucination(s, btype):
            return True, "formula_verbatim_hallucination"
        if not _braces_balanced_fast(s):
            return True, "formula_unbalanced_braces"
        if not _latex_envs_balanced(s):
            return True, "formula_unbalanced_env"
        if not _left_right_balanced_fast(s):
            return True, "formula_unbalanced_left_right"
        if _ILLEGAL_HLINE_RE.search(s):
            return True, "formula_illegal_hline"
        return False, ""
    if btype == "table":
        if not s:
            return True, "table_empty"
        if "<table" in s.lower() and "</table>" not in s.lower() and "<fcel>" not in s:
            return True, "table_truncated_html"
        return False, ""
    if btype in ("text", "title", "caption", "footnote", "reference", "list"):
        if "$" in s:
            single_dollars = len(_UNESCAPED_SINGLE_DOLLAR_RE.findall(s))
            if single_dollars % 2 != 0:
                return True, "text_unbalanced_inline_math"
            if not _braces_balanced_fast(s):
                return True, "text_unbalanced_math_braces"
    return False, ""


def parse_vllm_logprobs(choice: dict[str, Any], *, low_conf_cutoff: float = -1.0) -> BlockLogprobStats:
    """Extract mean/p10/low-confidence ratio from an OpenAI-compatible vLLM choice."""
    lp_obj = choice.get("logprobs")
    if not isinstance(lp_obj, dict):
        return BlockLogprobStats()
    content_lps = lp_obj.get("content")
    if not isinstance(content_lps, list) or not content_lps:
        return BlockLogprobStats()
    vals: list[float] = []
    for item in content_lps:
        if isinstance(item, dict) and isinstance(item.get("logprob"), (int, float)):
            v = float(item["logprob"])
            if v == v:
                vals.append(v)
    if not vals:
        return BlockLogprobStats()
    n = len(vals)
    mean_lp = sum(vals) / float(n)
    sv = sorted(vals)
    p10_lp = sv[max(0, int(0.10 * (n - 1)))]
    low_ratio = sum(1 for v in vals if v < low_conf_cutoff) / float(n)
    return BlockLogprobStats(
        mean_logprob=round(mean_lp, 5),
        p10_logprob=round(p10_lp, 5),
        low_conf_ratio=round(low_ratio, 5),
        num_tokens=n,
        min_logprob=round(sv[0], 5),
    )


def otsl_grid_consistency(raw_otsl: str) -> float:
    """Return [0, 1] structural grid health for OTSL table output."""
    s = (raw_otsl or "").strip()
    if not s:
        return 0.0
    if "<fcel>" not in s and "<ecel>" not in s and "<ched>" not in s:
        return 0.90 if ("<table" in s.lower() and "</table>" in s.lower()) else 0.25
    rows = [r for r in s.split("<nl>") if r.strip()]
    if not rows:
        return 0.0
    counts = [c for c in (len(_OTSL_CELL_TAG_RE.findall(r)) for r in rows) if c > 0]
    if not counts:
        return 0.0
    mode_cols = Counter(counts).most_common(1)[0][0]
    match_ratio = sum(1 for c in counts if c == mode_cols) / float(len(counts))
    last_tags = _OTSL_CELL_TAG_RE.findall(rows[-1])
    trail_ecel = 0
    for tag in reversed(last_tags):
        if tag == "<ecel>":
            trail_ecel += 1
        else:
            break
    drift_pen = 0.25 if trail_ecel >= 8 else (0.10 if trail_ecel >= 5 else 0.0)
    return max(0.0, min(1.0, match_ratio - drift_pen))


class _HTMLTableGridParser(HTMLParser):
    """Stdlib HTML ``<table>`` grid topology parser (handles nested tables, rowspan/colspan, conflicts, holes)."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.stack: list[dict[str, Any]] = []
        self.completed: list[dict[str, Any]] = []

    def _finish_cell(self, tbl: dict[str, Any]) -> None:
        if tbl["active_cell"] is not None:
            cell = tbl["active_cell"]
            cell["text"] = "".join(tbl["cell_buf"])
            tbl["active_cell"] = None
            tbl["cell_buf"] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t == "table":
            tbl = {
                "rows": 0,
                "in_row": False,
                "col": 0,
                "occupied": {},
                "cells": [],
                "conflicts": [],
                "active_cell": None,
                "cell_buf": [],
            }
            self.stack.append(tbl)
            return
        if not self.stack:
            return
        tbl = self.stack[-1]
        if t == "tr":
            self._finish_cell(tbl)
            tbl["in_row"] = True
            tbl["rows"] += 1
            tbl["col"] = 0
        elif t in ("td", "th") and tbl["in_row"]:
            self._finish_cell(tbl)
            r = tbl["rows"] - 1
            col = tbl["col"]
            occ = tbl["occupied"]
            while (r, col) in occ:
                col += 1
            amap = {k.lower(): (v or "") for k, v in attrs}
            try:
                rs = max(1, int(amap.get("rowspan") or 1))
                cs = max(1, int(amap.get("colspan") or 1))
            except ValueError:
                rs = cs = 1
                tbl["conflicts"].append("invalid_span")
            if rs > 512 or cs > 512:
                tbl["conflicts"].append("excessive_span")
                tbl["col"] = col + 1
                return
            idx = len(tbl["cells"])
            cell_obj = {
                "row": r,
                "col": col,
                "rowspan": rs,
                "colspan": cs,
                "text": "",
            }
            tbl["cells"].append(cell_obj)
            tbl["active_cell"] = cell_obj
            tbl["cell_buf"] = []
            for y in range(r, r + rs):
                for x in range(col, col + cs):
                    if (y, x) in occ:
                        tbl["conflicts"].append([y, x])
                    occ[(y, x)] = idx
            tbl["col"] = col + cs

    def handle_data(self, data: str) -> None:
        if not self.stack:
            return
        # Accumulate text into innermost open cell (and enclosing table cells in document tree order)
        for tbl in self.stack:
            if tbl["active_cell"] is not None:
                tbl["cell_buf"].append(data)

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if not self.stack:
            return
        tbl = self.stack[-1]
        if t in ("td", "th"):
            self._finish_cell(tbl)
        elif t == "tr":
            self._finish_cell(tbl)
            tbl["in_row"] = False
        elif t == "table":
            self._finish_cell(tbl)
            self.stack.pop()
            self.completed.append(tbl)

    def finalize(self) -> list[dict[str, Any]]:
        while self.stack:
            tbl = self.stack.pop()
            self._finish_cell(tbl)
            self.completed.append(tbl)
        out: list[dict[str, Any]] = []
        for tbl in self.completed:
            occ = tbl["occupied"]
            n_rows = int(tbl["rows"])
            width = max((x + 1 for _, x in occ), default=0)
            holes = sum((y, x) not in occ for y in range(n_rows) for x in range(width))
            span_beyond = any(y >= n_rows for y, _ in occ)
            out.append(
                {
                    "rows": n_rows,
                    "width": width,
                    "cells": tbl["cells"],
                    "conflicts": tbl["conflicts"],
                    "holes": holes,
                    "span_beyond_rows": span_beyond,
                }
            )
        return out


def parse_html_grids(markup: str) -> list[dict[str, Any]]:
    """Inspect HTML ``<table>`` grid topology for holes, span conflicts, and spans beyond row count."""
    if not markup or "<table" not in markup.lower():
        return []
    parser = _HTMLTableGridParser()
    try:
        parser.feed(markup)
        parser.close()
    except Exception:
        return []
    return parser.finalize()


def compute_table_signature(markup: str) -> dict[str, Any] | None:
    """Compute grid validity, non-empty row count, and normalized numeric token list for a single HTML table."""
    parsed = parse_html_grids(markup)
    if len(parsed) != 1:
        return None
    g = parsed[0]
    valid = not (g["holes"] or g["conflicts"] or g["span_beyond_rows"])
    nonempty_rows = len({c["row"] for c in g["cells"] if str(c["text"]).strip()})
    text = " ".join(str(c["text"]) for c in g["cells"])
    text = unicodedata.normalize("NFKC", html_lib.unescape(text)).replace("−", "-")
    text = text.replace("{", " ").replace("}", " ")
    num_tokens = re.findall(r"[+\-]|\d+(?:\.\d*)?|\.\d+", text)
    return {
        "valid": valid,
        "holes": g["holes"],
        "conflicts": len(g["conflicts"]),
        "span_beyond": g["span_beyond_rows"],
        "rows": g["rows"],
        "width": g["width"],
        "cells": len(g["cells"]),
        "nonempty_rows": nonempty_rows,
        "num_tokens": num_tokens,
    }


def _norm_sim_fast(a: str, b: str) -> float:
    sa, sb = (a or "").strip(), (b or "").strip()
    if sa == sb:
        return 1.0
    if not sa or not sb:
        return 0.0
    try:
        from rapidfuzz.distance import Levenshtein

        return float(Levenshtein.normalized_similarity(sa, sb))
    except Exception:
        from difflib import SequenceMatcher

        return float(SequenceMatcher(None, sa, sb).ratio())


def upscale_crop_for_tts(crop: Image.Image, *, scale: float, max_edge: int, sharpness: float = 1.20) -> Image.Image:
    rgb = crop.convert("RGB")
    w, h = rgb.size
    if max(w, h) < max_edge:
        eff_scale = min(scale, max_edge / float(max(1, max(w, h))))
        if eff_scale > 1.05:
            rgb = rgb.resize(
                (max(28, int(round(w * eff_scale))), max(28, int(round(h * eff_scale)))),
                Image.Resampling.LANCZOS,
            )
    if sharpness != 1.0:
        rgb = ImageEnhance.Sharpness(rgb).enhance(sharpness)
    return rgb


def formula_tts_zoom_crop(crop: Image.Image) -> Image.Image:
    """Adaptive zoom: 2.0x for tiny/medium formulas (<700px), gentle 1.25x for large crops."""
    if max(crop.size) < 700:
        return upscale_crop_for_tts(crop, scale=2.0, max_edge=2048, sharpness=1.20)
    return upscale_crop_for_tts(crop, scale=1.25, max_edge=2200, sharpness=1.08)


def should_trigger_formula_tts(
    raw_text: str,
    crop_size: tuple[int, int],
    *,
    enable_cjk_zoom: bool = True,
) -> tuple[bool, str]:
    """Select tiny, complex, CJK, or syntactically invalid display formulas for Multi-Scale MBR / clean zoom."""
    s = (raw_text or "").strip()
    bad, reason = needs_verifier_retry(s, "equation")
    if bad:
        return True, reason
    if has_degenerate_loop(s, "equation"):
        return True, "formula_loop"
    if sum(1 for ch in s if "\u4e00" <= ch <= "\u9fff") >= 4:
        return (True, "formula_cjk_clean_zoom") if enable_cjk_zoom else (False, "")
    w, h = crop_size
    if (min(w, h) <= 96 or max(w, h) <= 460) and len(s) >= 10:
        return True, "formula_tiny_lowres"
    if _TTS_COMPLEX_FORMULA_RE.search(s) or len(s) >= 56:
        return True, "formula_complex_matrix"
    return False, ""


def accept_cjk_formula_candidate(
    orig_raw: str,
    orig_lp: BlockLogprobStats,
    cand_raw: str,
    cand_lp: BlockLogprobStats,
    *,
    min_gain: float = 0.025,
) -> bool:
    """Strictly accept clean 1.5x greedy CJK formula zoom ONLY if verifier or logprob improves cleanly."""
    co, cc = (orig_raw or "").strip(), (cand_raw or "").strip()
    if not cc or cc == co or has_degenerate_loop(cc, "equation"):
        return False
    orig_bad = has_degenerate_loop(co, "equation") or needs_verifier_retry(co, "equation")[0]
    cand_bad = needs_verifier_retry(cc, "equation")[0]
    if orig_bad and not cand_bad:
        return True
    if cand_bad:
        return False
    len_ratio = len(cc) / float(max(1, len(co)))
    if not (0.60 <= len_ratio <= 1.55):
        return False
    if _formula_hygiene_penalty(cc) > _formula_hygiene_penalty(co) + 1e-6:
        return False
    if orig_lp.valid and cand_lp.valid:
        return (cand_lp.mean_logprob >= orig_lp.mean_logprob + min_gain) and (
            cand_lp.low_conf_ratio <= orig_lp.low_conf_ratio + 0.02
        )
    return False


def should_trigger_logprob_text_tts(
    raw_text: str,
    crop_size: tuple[int, int],
    lp: BlockLogprobStats,
    *,
    mean_thresh: float = -0.38,
    lowconf_thresh: float = 0.10,
    tightened_v32b: bool = True,
) -> tuple[bool, str]:
    """Surgical Top 2-4% uncertainty-gated Text TTS trigger (zero regression on confident text)."""
    s = (raw_text or "").strip()
    bad, reason = needs_verifier_retry(s, "text")
    if bad:
        return True, reason
    if has_degenerate_loop(s, "text"):
        return True, "text_loop"
    min_len = 24 if tightened_v32b else 6
    if not s or len(s) < min_len:
        return False, ""
    if lp.valid:
        if lp.mean_logprob <= mean_thresh:
            return True, "text_low_mean_lp"
        if lp.low_conf_ratio >= lowconf_thresh and lp.p10_logprob <= -1.25:
            return True, "text_high_entropy"
        return False, ""
    w, h = crop_size
    if "$" in s and len(s) >= 24:
        return True, "text_inline_math"
    if min(w, h) <= 42 and len(s) >= 16:
        return True, "text_tiny_lowres"
    return False, ""


def accept_logprob_text_candidate(
    orig_raw: str,
    orig_lp: BlockLogprobStats,
    cand_raw: str,
    cand_lp: BlockLogprobStats,
    *,
    min_gain: float = 0.03,
    tightened_v32b: bool = True,
) -> bool:
    """Accept zoomed text candidate ONLY if syntax improves or logprob rises cleanly without truncation."""
    co, cc = (orig_raw or "").strip(), (cand_raw or "").strip()
    if not cc or cc == co or has_degenerate_loop(cc, "text"):
        return False
    orig_loop = has_degenerate_loop(co, "text")
    orig_bad = orig_loop or needs_verifier_retry(co, "text")[0]
    cand_bad = needs_verifier_retry(cc, "text")[0]
    if orig_bad and not cand_bad:
        if (not orig_loop) and len(co) >= 120 and len(cc) < int(0.65 * len(co)):
            return False
        return True
    if cand_bad:
        return False
    len_ratio = len(cc) / float(max(1, len(co)))
    lo_r, hi_r = (0.85, 1.25) if tightened_v32b else (0.65, 1.45)
    if not (lo_r <= len_ratio <= hi_r):
        return False
    eff_gain = max(min_gain, 0.06) if tightened_v32b else min_gain
    lc_delta = 0.01 if tightened_v32b else 0.02
    if orig_lp.valid and cand_lp.valid:
        return (cand_lp.mean_logprob >= orig_lp.mean_logprob + eff_gain) and (
            cand_lp.low_conf_ratio <= orig_lp.low_conf_ratio + lc_delta
        )
    return False


def should_trigger_surgical_table_tts(
    raw_text: str,
    crop_size: tuple[int, int],
    lp: BlockLogprobStats,
    *,
    mean_thresh: float = -0.18,
    mega_edge: int = 2200,
    mega_lp_thresh: float = -0.12,
) -> tuple[bool, str]:
    """Surgical Greedy High-Res Table Verifier trigger (A3_px36m_ver2048: zero touch on healthy tables!)."""
    s = (raw_text or "").strip()
    bad, reason = needs_verifier_retry(s, "table")
    if bad:
        return True, reason
    if has_degenerate_loop(s, "table"):
        return True, "table_loop"
    if otsl_grid_consistency(s) < 0.92:
        return True, "table_grid_broken"
    orig_w, orig_h = crop_size
    if max(orig_w, orig_h) >= mega_edge and lp.valid and lp.mean_logprob <= mega_lp_thresh:
        return True, "table_mega_low_lp"
    if lp.valid and (
        lp.mean_logprob <= mean_thresh
        or (lp.p10_logprob <= -0.75 and lp.low_conf_ratio >= 0.06)
    ):
        return True, "table_low_lp"
    return False, ""


def accept_surgical_table_candidate(
    orig_raw: str,
    orig_lp: BlockLogprobStats,
    cand_raw: str,
    cand_lp: BlockLogprobStats,
) -> bool:
    """Strictly accept greedy high-res re-parsed table ONLY if structural grid or logprob cleanly improves."""
    co, cc = (orig_raw or "").strip(), (cand_raw or "").strip()
    if not cc or cc == co or has_degenerate_loop(cc, "table") or needs_verifier_retry(cc, "table")[0]:
        return False
    orig_broken = has_degenerate_loop(co, "table") or needs_verifier_retry(co, "table")[0]
    g_orig = otsl_grid_consistency(co)
    g_cand = otsl_grid_consistency(cc)
    if orig_broken and g_cand >= 0.80:
        return True
    if g_cand >= g_orig + 0.03:
        if orig_lp.valid and cand_lp.valid and cand_lp.mean_logprob < orig_lp.mean_logprob - 0.08:
            return False
        return True
    if g_cand >= max(0.95, g_orig) and orig_lp.valid and cand_lp.valid:
        len_ratio = len(cc) / float(max(1, len(co)))
        if 0.75 <= len_ratio <= 1.35 and cand_lp.mean_logprob >= orig_lp.mean_logprob + 0.035:
            return True
    return False


def select_mbr_candidate(candidates: list[str], block_type: str) -> str:
    """Minimum Bayes Risk (MBR) + deterministic syntax/grid/hygiene selection with safe greedy tie-break."""
    if not candidates:
        return ""
    if len(candidates) == 1:
        return candidates[0]
    btype = (block_type or "").lower().strip()
    is_table = btype == "table"
    is_formula = btype in FORMULA_BLOCK_TYPES

    health: list[float] = []
    valid_indices: list[int] = []
    for i, c in enumerate(candidates):
        s = (c or "").strip()
        if not s:
            health.append(0.0)
            continue
        loop_bad = has_degenerate_loop(s, btype)
        ver_bad, _ = needs_verifier_retry(s, btype)
        if is_table:
            h_sc = otsl_grid_consistency(s) * (0.2 if loop_bad else 1.0) * (0.5 if ver_bad else 1.0)
        elif is_formula:
            h_sc = max(0.05, (0.2 if loop_bad else 1.0) * (0.3 if ver_bad else 1.0) - _formula_hygiene_penalty(s))
        else:
            h_sc = (0.2 if loop_bad else 1.0) * (0.3 if ver_bad else 1.0)
        health.append(h_sc)
        if not loop_bad and not ver_bad:
            valid_indices.append(i)

    pool = valid_indices if valid_indices else list(range(len(candidates)))
    best_idx = pool[0]
    best_score = -1.0
    for i in pool:
        peers = [j for j in pool if j != i]
        mbr = (sum(_norm_sim_fast(candidates[i], candidates[j]) for j in peers) / len(peers)) if peers else 1.0
        if is_table:
            tot = 0.45 * health[i] + 0.55 * mbr
            if i == 0 and health[0] >= 0.96:
                tot += 0.03
        else:
            tot = 0.35 * health[i] + 0.65 * mbr
            if i == 0 and health[0] >= 0.99:
                tot += 0.025
        if tot > best_score:
            best_score = tot
            best_idx = i
    return candidates[best_idx]


# ==================== Multi-LoRA Figure Specialist (Chart & Mermaid Diagram) ====================


def _extract_json_object(raw_text: str) -> dict[str, Any] | None:
    s = (raw_text or "").strip()
    for tok in ("<|im_end|>", "<|endoftext|>", "<|end|>", "<|pad|>"):
        s = s.replace(tok, "")
    s = s.strip()
    if not s:
        return None
    m_fence = _JSON_FENCE_RE.search(s)
    if m_fence:
        try:
            obj = json.loads(m_fence.group(1))
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    start = s.find("{")
    end = s.rfind("}")
    if start >= 0 and end > start:
        try:
            obj = json.loads(s[start : end + 1])
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    return None


_CHART_NUM_RE = re.compile(r"(?<![A-Za-z0-9_])-?\d+(?:,\d{3})*(?:\.\d+)?%?")
_CHART_MD_SEP_RE = re.compile(r"^\s*\|[\s:\-\|]+\|\s*$")


def repair_chart_json(raw_text: str) -> str:
    """Zero-hallucination chart JSON self-healing (v3.0.2 ``clean_heal``).

    If valid JSON is already present, returns ``raw_text`` verbatim. Otherwise recovers
    ``data_table_markdown`` from truncated/malformed JSON or Markdown table lines, drops any
    incomplete final row, collapses consecutive runaway repeats, and re-wraps into strict JSON.
    """
    s = (raw_text or "").strip()
    if not s:
        return raw_text
    if _extract_json_object(s) is not None:
        return raw_text

    m = re.search(r'"data_table_markdown"\s*:\s*"((?:[^"\\]|\\.)*)', s, re.DOTALL)
    tbl = ""
    if m:
        raw_val = m.group(1)
        try:
            tbl = json.loads('"' + raw_val.rstrip("\\") + '"')
        except Exception:
            tbl = raw_val.replace("\\n", "\n").replace('\\"', '"').replace("\\t", "\t")
        lines = [ln for ln in tbl.splitlines() if ln.strip()]
        if lines and lines[-1].count("|") < 2:
            lines = lines[:-1]
        if len(lines) >= 8:
            dedup: list[str] = []
            repeat_run = 0
            for ln in lines:
                if dedup and ln.strip() == dedup[-1].strip():
                    repeat_run += 1
                    if repeat_run >= 2:
                        continue
                else:
                    repeat_run = 0
                dedup.append(ln)
            lines = dedup
        tbl = "\n".join(lines)
    else:
        tbl_lines = [ln for ln in s.splitlines() if ln.strip().startswith("|") and ln.count("|") >= 2]
        if len(tbl_lines) >= 2:
            tbl = "\n".join(tbl_lines)

    if tbl and "|" in tbl:
        ct_m = re.search(r'"chart_type"\s*:\s*"([^"]+)"', s)
        title_m = re.search(r'"title"\s*:\s*"((?:[^"\\]|\\.)*)"', s)
        ct = ct_m.group(1) if ct_m else "chart"
        title = title_m.group(1) if title_m else ""
        return json.dumps(
            {
                "chart_type": ct,
                "title": title,
                "axes": {},
                "data_table_markdown": tbl,
                "summary": "",
            },
            ensure_ascii=False,
        )
    return raw_text


def _extract_chart_numbers(raw_text: str) -> tuple[bool, bool, bool, list[float]]:
    obj = _extract_json_object(raw_text)
    valid_json = obj is not None
    tbl = str(obj.get("data_table_markdown") or "").strip() if obj else ""
    has_tbl = bool(tbl and "|" in tbl and "\n" in tbl)
    looping = has_degenerate_loop(raw_text, "text")
    clean = "\n".join(ln for ln in tbl.splitlines() if not _CHART_MD_SEP_RE.match(ln)) if tbl else ""
    nums: list[float] = []
    for tok in _CHART_NUM_RE.findall(clean):
        try:
            nums.append(float(tok.replace(",", "").rstrip("%")))
        except ValueError:
            continue
    return valid_json, has_tbl, looping, nums


def _chart_numeric_f1(a: list[float], b: list[float], *, rel_tol: float, abs_tol: float) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    used = [False] * len(b)
    matched = 0
    for av in a:
        for idx, bv in enumerate(b):
            if used[idx]:
                continue
            if abs(av - bv) <= max(abs_tol, rel_tol * max(abs(av), abs(bv))):
                used[idx] = True
                matched += 1
                break
    return (2.0 * matched) / float(len(a) + len(b))


def select_chart_mbr_candidate(
    candidates: list[tuple[str, str, str]],
    *,
    orig_longest: int = 1280,
) -> str:
    """Deterministic multi-scale numeric-F1 MBR selector for Chart Specialist (``mbr5_det``)."""
    if not candidates:
        return ""
    if len(candidates) == 1:
        return candidates[0][1]
    parsed = [(name, raw, fr, *_extract_chart_numbers(raw)) for name, raw, fr in candidates]
    best_idx = 0
    best_score = -1e9
    for i, (name_i, _raw_i, fr_i, vj_i, ht_i, lp_i, nums_i) in enumerate(parsed):
        pair_scores: list[float] = []
        for j, (_name_j, _raw_j, _fr_j, _vj_j, ht_j, lp_j, nums_j) in enumerate(parsed):
            if i == j:
                continue
            w = 1.0 if (ht_j and not lp_j) else 0.25
            s_tol = _chart_numeric_f1(nums_i, nums_j, rel_tol=0.02, abs_tol=0.15)
            s_str = _chart_numeric_f1(nums_i, nums_j, rel_tol=0.005, abs_tol=0.05)
            pair_scores.append(w * (0.6 * s_tol + 0.4 * s_str))
        mbr = sum(pair_scores) / max(1, len(pair_scores))
        bonus = (
            (0.08 if vj_i else 0.0)
            + (0.08 if ht_i else -0.35)
            - (0.40 if lp_i else 0.0)
            - (0.06 if fr_i == "length" else 0.0)
        )
        if orig_longest >= 1000 and name_i == "base1280":
            bonus += 0.015
        elif orig_longest < 1000 and name_i in ("hires1536", "hires1792"):
            bonus += 0.015
        tot = mbr + bonus
        if tot > best_score:
            best_score = tot
            best_idx = i
    return parsed[best_idx][1]


def _repair_mermaid_flowchart_line(line: str) -> tuple[str, bool]:
    """Auto-quote unquoted Mermaid flowchart/graph node labels containing parser-breaking chars."""
    stripped = line.lstrip()
    low = stripped.lower()
    if not stripped or any(low == p or low.startswith(p) for p in _MERMAID_DIRECTIVE_PREFIXES):
        return line, False

    out: list[str] = []
    n = len(line)
    i = 0
    changed = False
    closers = {"[": "]", "(": ")", "{": "}"}

    while i < n:
        ch = line[i]
        if (ch.isalpha() or ch == "_") and (i == 0 or not (line[i - 1].isalnum() or line[i - 1] in "_.-\\")):
            j = i + 1
            while j < n and (line[j].isalnum() or line[j] in "_-"):
                j += 1
            if j < n and line[j] in closers:
                open_ch = line[j]
                close_ch = closers[open_ch]
                nxt_ch = line[j + 1] if (j + 1) < n else ""
                # Preserve Mermaid multi-character node shapes: ([stadium]), [(db)], [[sub]], [/trap/], ((circle)), {{hex}}
                is_special_shape = (
                    (open_ch == "[" and nxt_ch in ("(", "[", "/", "\\"))
                    or (open_ch == "(" and nxt_ch in ("(", "["))
                    or (open_ch == "{" and nxt_ch == "{")
                )
                if not is_special_shape:
                    depth = 1
                    k = j + 1
                    in_q = False
                    while k < n and depth > 0:
                        ck = line[k]
                        if ck == '"' and (k == 0 or line[k - 1] != "\\"):
                            in_q = not in_q
                        elif not in_q:
                            if ck == open_ch:
                                depth += 1
                            elif ck == close_ch:
                                depth -= 1
                                if depth == 0:
                                    break
                        k += 1
                    if depth == 0 and k < n:
                        inner = line[j + 1 : k]
                        inner_s = inner.strip()
                        already_quoted = len(inner_s) >= 2 and inner_s[0] == '"' and inner_s[-1] == '"'
                        if (
                            inner_s
                            and not already_quoted
                            and any(c in _MERMAID_SPECIAL_LABEL_CHARS for c in inner)
                        ):
                            safe_inner = inner.replace('"', "&quot;")
                            out.append(f'{line[i:j]}{open_ch}"{safe_inner}"{close_ch}')
                            i = k + 1
                            changed = True
                            continue
                        out.append(line[i : k + 1])
                        i = k + 1
                        continue
            out.append(line[i:j])
            i = j
            continue
        out.append(ch)
        i += 1
    return ("".join(out), True) if changed else (line, False)


def validate_and_repair_mermaid(text: str) -> tuple[str, bool]:
    """Clean-room deterministic Mermaid diagram quarantine validator & syntax repairer.

    Repairs common VLM Mermaid syntax defects while guaranteeing **0% false positives** on
    already-valid Mermaid blocks and non-diagram prose/math/tables:
    1. Strips stray, unbalanced, or nested markdown code fences (```` ```mermaid ```` / ```` ``` ````).
    2. Completes bare ``flowchart``/``graph`` headers or prepends ``flowchart TD`` ONLY when
       the input is an unmistakable unheaded Mermaid node-edge graph (``>= 2`` Mermaid edge
       statements, zero prose/HTML/LaTeX).
    3. Auto-quotes unquoted flowchart/graph node labels containing parser-breaking symbols
       (``(``, ``)``, ``[``, ``]``, ``:``, ``/``, ``;``, ``<``, ``>``, ``#``, ``{``, ``}``),
       preserving already-quoted labels and valid Mermaid shape delimiters (``([..])``,
       ``[(..)]``, ``((..))``, ``[[..]]``, ``{{..}}``).

    Returns ``(output_text, was_repaired)``.
    """
    if not text or not text.strip():
        return text, False

    raw_lines = text.splitlines()
    nonempty_idx = [idx for idx, ln in enumerate(raw_lines) if ln.strip()]
    if not nonempty_idx:
        return text, False

    first_i, last_i = nonempty_idx[0], nonempty_idx[-1]
    fence_indices = [idx for idx, ln in enumerate(raw_lines) if _MERMAID_FENCE_LINE_RE.match(ln)]
    had_clean_wrapper = (
        len(fence_indices) == 2
        and fence_indices[0] == first_i
        and fence_indices[1] == last_i
        and bool(_MERMAID_OPEN_FENCE_RE.match(raw_lines[first_i]))
        and bool(_MERMAID_CLOSE_FENCE_RE.match(raw_lines[last_i]))
    )

    fences_repaired = False
    if had_clean_wrapper:
        open_fence_line = raw_lines[first_i]
        close_fence_line = raw_lines[last_i]
        body_lines = list(raw_lines[first_i + 1 : last_i])
    elif fence_indices:
        body_lines = [ln for idx, ln in enumerate(raw_lines) if idx not in set(fence_indices)]
        fences_repaired = True
    else:
        body_lines = list(raw_lines)

    first_code_idx: int | None = None
    for idx, ln in enumerate(body_lines):
        s = ln.strip()
        if not s or s.startswith("%%"):
            continue
        first_code_idx = idx
        break
    if first_code_idx is None:
        return text, False

    first_code = body_lines[first_code_idx].strip()
    header_repaired = False
    is_flowchart = False

    if _MERMAID_STRICT_HEADER_RE.match(first_code):
        is_flowchart = bool(re.match(r"^(?:flowchart|graph)\s+", first_code, re.I))
    elif _MERMAID_BARE_FLOW_RE.match(first_code):
        m_bare = _MERMAID_BARE_FLOW_RE.match(first_code)
        kw = m_bare.group(1) if m_bare else "flowchart"
        indent = body_lines[first_code_idx][
            : len(body_lines[first_code_idx]) - len(body_lines[first_code_idx].lstrip())
        ]
        body_lines[first_code_idx] = f"{indent}{kw} TD"
        header_repaired = True
        is_flowchart = True
    else:
        joined_body = "\n".join(body_lines)
        if any(tok in joined_body for tok in ("<table", "<tr", "$$", r"\begin{")):
            return text, False
        code_lines = [ln.strip() for ln in body_lines if ln.strip() and not ln.strip().startswith("%%")]
        edge_count = sum(1 for ln in code_lines if _MERMAID_EDGE_LINE_RE.search(ln))
        prose_lines = sum(
            1
            for ln in code_lines
            if not _MERMAID_EDGE_LINE_RE.search(ln)
            and not any(ln.lower().startswith(p) or ln.lower() == p for p in _MERMAID_DIRECTIVE_PREFIXES)
            and len(ln.split()) >= 6
        )
        if edge_count >= 2 and prose_lines == 0:
            body_lines.insert(first_code_idx, "flowchart TD")
            header_repaired = True
            is_flowchart = True
        else:
            return text, False

    labels_repaired = False
    if is_flowchart:
        for idx in range(first_code_idx + 1, len(body_lines)):
            fixed_ln, chg = _repair_mermaid_flowchart_line(body_lines[idx])
            if chg:
                body_lines[idx] = fixed_ln
                labels_repaired = True

    was_repaired = fences_repaired or header_repaired or labels_repaired
    if not was_repaired:
        return text, False

    while body_lines and not body_lines[0].strip():
        body_lines.pop(0)
    while body_lines and not body_lines[-1].strip():
        body_lines.pop()

    if had_clean_wrapper:
        rebuilt = "\n".join([open_fence_line, *body_lines, close_fence_line])
    else:
        rebuilt = "\n".join(body_lines)
    return rebuilt, True


def is_valid_mermaid_syntax(mermaid: str) -> bool:
    """Lightweight deterministic validator for Mermaid flowchart/architecture/sequence diagrams."""
    code = (mermaid or "").strip()
    if not code or has_degenerate_loop(code, "text"):
        return False
    m_fence = _MERMAID_FENCE_RE.search(code)
    if m_fence:
        code = m_fence.group(1).strip()
    lines = [ln.strip() for ln in code.splitlines() if ln.strip() and not ln.strip().startswith("%%")]
    if len(lines) < 2:
        return False
    if not _MERMAID_HEADER_RE.match(lines[0]):
        return False
    subgraphs = sum(1 for ln in lines if ln.lower().startswith("subgraph "))
    ends = sum(1 for ln in lines if ln.lower() == "end")
    if subgraphs != ends:
        return False
    if lines[0].lower().startswith(("flowchart", "graph", "sequencediagram")):
        if not any(_MERMAID_EDGE_RE.search(ln) for ln in lines[1:]):
            return False
    return True


def parse_figure_specialist_output(
    raw_text: str,
    *,
    specialist: str = "chart",
) -> tuple[str, dict[str, Any] | None]:
    """Parse JSON returned by the ``chart`` or ``diagram`` Multi-LoRA specialist into clean Markdown + metadata.

    Suppresses decorative photos / logos (`chart_type == "non_chart"`) with empty Markdown to guarantee
    zero hallucinated tables or diagrams on real-world photos.
    """
    obj = _extract_json_object(raw_text)
    if obj is None:
        m_mer = _MERMAID_FENCE_RE.search(raw_text or "")
        cand_mer = m_mer.group(1).strip() if m_mer else (raw_text or "").strip()
        repaired_mer, _ = validate_and_repair_mermaid(cand_mer)
        if repaired_mer and is_valid_mermaid_syntax(repaired_mer):
            code = repaired_mer.strip()
            meta_diagram: dict[str, Any] = {
                "specialist": specialist,
                "chart_type": "diagram",
                "title": "",
                "mermaid": code,
                "summary": "",
            }
            return f"```mermaid\n{code}\n```", meta_diagram
        return "", None

    chart_type = str(obj.get("chart_type") or obj.get("figure_type") or "").strip().lower()
    if chart_type in {"non_chart", "decorative", "photo", "logo", "none"}:
        return "", {"specialist": specialist, "chart_type": "non_chart", "title": "", "summary": ""}

    title = str(obj.get("title") or "").strip()
    summary = str(obj.get("summary") or "").strip()
    data_table = str(obj.get("data_table_markdown") or "").strip()
    mermaid = str(obj.get("mermaid") or "").strip()
    m_mer = _MERMAID_FENCE_RE.search(mermaid)
    if m_mer:
        mermaid = m_mer.group(1).strip()
    if mermaid:
        mermaid, _ = validate_and_repair_mermaid(mermaid)

    meta: dict[str, Any] = {
        "specialist": specialist,
        "chart_type": chart_type or specialist,
        "title": title,
        "summary": summary,
    }
    if obj.get("axes") is not None:
        meta["axes"] = obj["axes"]
    if data_table:
        meta["data_table_markdown"] = data_table
    if mermaid:
        meta["mermaid"] = mermaid
        meta["mermaid_valid"] = is_valid_mermaid_syntax(mermaid)

    md_parts: list[str] = []
    if title:
        md_parts.append(f"**{title}**")
    if mermaid and is_valid_mermaid_syntax(mermaid):
        md_parts.append(f"```mermaid\n{mermaid}\n```")
    elif data_table and not has_degenerate_loop(data_table, "text"):
        md_parts.append(data_table)
    if summary and not md_parts:
        md_parts.append(summary)
    return "\n\n".join(md_parts), meta


def overlap_ratio_in_box1(b1: tuple[float, float, float, float], b2: tuple[float, float, float, float]) -> float:
    """Intersection area divided by area of b1."""
    ix0, iy0 = max(b1[0], b2[0]), max(b1[1], b2[1])
    ix1, iy1 = min(b1[2], b2[2]), min(b1[3], b2[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    area1 = max(0.0, (b1[2] - b1[0]) * (b1[3] - b1[1]))
    if area1 <= 0.0:
        return 0.0
    return ((ix1 - ix0) * (iy1 - iy0)) / area1


def crop_block_image(
    rgb: Image.Image,
    blk: LayoutBlock,
    *,
    padding: float = 0.0,
    pad_x_px: int = 0,
    pad_y_px: int = 0,
) -> Image.Image:
    """Crop a rectangular or polygonal block from the original high-res page image."""
    w, h = rgb.size
    x0, y0, x1, y1 = blk.bbox_norm
    if padding > 0.0:
        bw, bh = x1 - x0, y1 - y0
        x0, y0 = max(0.0, x0 - bw * padding), max(0.0, y0 - bh * padding)
        x1, y1 = min(1.0, x1 + bw * padding), min(1.0, y1 + bh * padding)
    px0, py0 = max(0, int(round(x0 * w)) - max(0, int(pad_x_px))), max(0, int(round(y0 * h)) - max(0, int(pad_y_px)))
    px1 = min(w, max(px0 + 4, int(round(x1 * w)) + max(0, int(pad_x_px))))
    py1 = min(h, max(py0 + 4, int(round(y1 * h)) + max(0, int(pad_y_px))))
    crop = rgb.crop((px0, py0, px1, py1))

    if blk.polygon_norm and len(blk.polygon_norm) >= 6 and len(blk.polygon_norm) % 2 == 0:
        try:
            from PIL import ImageDraw

            cw, ch = crop.size
            pts = [
                (
                    max(0, min(cw - 1, int(round(blk.polygon_norm[i] * w)) - px0)),
                    max(0, min(ch - 1, int(round(blk.polygon_norm[i + 1] * h)) - py0)),
                )
                for i in range(0, len(blk.polygon_norm), 2)
            ]
            mask = Image.new("L", (cw, ch), 0)
            ImageDraw.Draw(mask).polygon(pts, fill=255)
            white_bg = Image.new("RGB", (cw, ch), (255, 255, 255))
            white_bg.paste(crop, mask=mask)
            crop.close()
            mask.close()
            crop = white_bg
        except Exception:
            pass

    if blk.angle in (90, 180, 270):
        rotated = crop.rotate(blk.angle, expand=True)
        crop.close()
        crop = rotated

    # Guard extreme >50:1 aspect ratio crops and tiny <28px strips
    cw, ch = crop.size
    if cw > 0 and ch > 0:
        if max(cw, ch) / max(1, min(cw, ch)) > 50.0:
            nw = cw if cw > ch else int(round(ch / 50.0)) + 1
            nh = ch if ch >= cw else int(round(cw / 50.0)) + 1
            padded = Image.new("RGB", (nw, nh), (255, 255, 255))
            padded.paste(crop, ((nw - cw) // 2, (nh - ch) // 2))
            crop.close()
            crop = padded
            cw, ch = crop.size
        if min(cw, ch) < 28:
            sc = 28.0 / max(1, min(cw, ch))
            resized = crop.resize((max(28, int(round(cw * sc))), max(28, int(round(ch * sc)))), Image.Resampling.BICUBIC)
            crop.close()
            crop = resized
    return crop


_BORDERLESS_LEADER_MULTI_VAL_RE = re.compile(
    r"\.{4,}\s*[$£€¥]?\s*\d[\d,.$£€¥%]*(?:\s+[$£€¥]?\s*\d[\d,.$£€¥%]*)+"
)
_BORDERLESS_DATA_TOK_RE = re.compile(
    r"(?:[$£€¥]\s*\d|\d[\d,.]*\s*%|\b\d{2,}-\d{2,}(?:-\d+)*\b|\b\d{1,3}(?:,\d{3})+(?:\.\d+)?\b|\b\d+\.\d+\b|\b\d{2,}\b)"
)
_PROSE_SENTENCE_SPLIT_RE = re.compile(r"[.!?]\s+[A-Z][a-z]{2,}")
_HTML_TAG_STRIP_RE = re.compile(r"<[^>]+>")


def _crop_has_aligned_column_gutters(
    crop: Image.Image,
    *,
    min_gutters: int = 2,
    min_rows: int = 3,
) -> bool:
    """Pure-geometry pixel projection check confirming >= 3 aligned vertical columns (>= 2 gutters) and >= 3 rows."""
    import cv2
    import numpy as np

    w, h = crop.size
    if w < 220 or h < 54:
        return False
    gray = np.asarray(crop.convert("L"))
    bg = float(np.percentile(gray[:: max(1, h // 48), :: max(1, w // 48)], 85))
    thresh = max(18.0, min(bg - 30.0, 210.0))
    ink = (gray < thresh).astype(np.uint8)
    h_rules = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, max(30, w // 3)), np.uint8))
    mask = ink & (1 - h_rules)

    row_dens = mask.mean(axis=1)
    active_r = row_dens >= max(0.008, 0.12 * float(row_dens.max()))
    r_edges = np.diff(np.r_[False, active_r, False].astype(int))
    r_starts = np.where(r_edges == 1)[0]
    r_ends = np.where(r_edges == -1)[0]
    n_rows = sum(1 for a, b in zip(r_starts.tolist(), r_ends.tolist(), strict=True) if (b - a) >= 3)
    if n_rows < min_rows:
        return False

    col_dens = mask.mean(axis=0)
    gutter_thr = min(0.018, max(0.004, float(np.median(col_dens)) * 0.25))
    is_gutter = col_dens <= gutter_thr
    c_edges = np.diff(np.r_[False, is_gutter, False].astype(int))
    min_gw = max(10, int(0.018 * w))
    gutters = [
        (int(a), int(b))
        for a, b in zip(np.where(c_edges == 1)[0], np.where(c_edges == -1)[0], strict=True)
        if a > 0.10 * w and b < 0.90 * w and (b - a) >= min_gw
    ]
    if len(gutters) < min_gutters:
        return False
    cuts = [0] + [(a + b) // 2 for a, b in sorted(gutters)] + [w]
    populated_cols = sum(
        1
        for x0, x1 in zip(cuts, cuts[1:], strict=False)
        if (x1 - x0) >= 18 and float(mask[:, x0:x1].mean()) >= 0.008
    )
    return populated_cols >= (min_gutters + 1)


def detect_missed_borderless_table_regions(
    rgb: Image.Image,
    blocks: list[LayoutBlock],
    *,
    max_regions: int = 2,
) -> list[dict[str, Any]]:
    """Detect high-precision missed borderless tabular regions on pages where Stage-1 emitted 0 tables.

    100% content-agnostic and strictly gated for 0% false positives on normal prose, multi-column
    articles, and 2-column dot-leader TOCs:
    - Fast-exits immediately if the page already contains any ``table`` block.
    - Detects either:
      1. Multi-value dot-leader tabular clusters (``.....`` followed by >= 2 numeric/currency columns,
         distinct from single-page-number TOCs), OR
      2. Visually verified ``>= 3``-column aligned short-row data grids with ``>= 60%`` numeric/code rows
         and zero multi-sentence prose paragraphs.
    """
    if not blocks or max_regions <= 0:
        return []
    if any(b.block_type == "table" for b in blocks):
        return []

    eligible: list[tuple[int, LayoutBlock]] = []
    for idx, b in enumerate(blocks):
        if b.block_type != "text" or b.angle != 0 or getattr(b, "abstained", False):
            continue
        txt = (b.content or "").strip()
        if not txt:
            continue
        x0, y0, x1, y1 = b.bbox_norm
        if not (0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0):
            continue
        if (x1 - x0) < 0.30 or (y1 - y0) < 0.012:
            continue
        eligible.append((idx, b))
    if not eligible:
        return []

    eligible.sort(key=lambda z: (z[1].bbox_norm[1], z[1].bbox_norm[0]))
    clusters: list[list[tuple[int, LayoutBlock]]] = []
    for idx, blk in eligible:
        txt = (blk.content or "").strip()
        lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
        if not lines:
            continue
        if any(len(_PROSE_SENTENCE_SPLIT_RE.findall(ln)) >= 2 for ln in lines):
            continue
        if max(len(ln) for ln in lines) > 180:
            continue
        bx0, by0, bx1, by1 = blk.bbox_norm
        placed = False
        if clusters:
            prev_cluster = clusters[-1]
            _, prev_b = prev_cluster[-1]
            px0, py0, px1, py1 = prev_b.bbox_norm
            v_gap = by0 - py1
            h_ov = min(bx1, px1) - max(bx0, px0)
            min_w = max(1e-6, min(bx1 - bx0, px1 - px0))
            if -0.01 <= v_gap <= 0.038 and (h_ov / min_w) >= 0.45:
                prev_cluster.append((idx, blk))
                placed = True
        if not placed:
            clusters.append([(idx, blk)])

    regions: list[dict[str, Any]] = []
    w_img, h_img = rgb.size
    for cl in clusters:
        if len(regions) >= max_regions:
            break
        all_lines: list[str] = []
        for _, b in cl:
            all_lines.extend(ln.strip() for ln in (b.content or "").splitlines() if ln.strip())
        if len(all_lines) < 3 or len(all_lines) > 45:
            continue

        ux0 = min(b.bbox_norm[0] for _, b in cl)
        uy0 = min(b.bbox_norm[1] for _, b in cl)
        ux1 = max(b.bbox_norm[2] for _, b in cl)
        uy1 = max(b.bbox_norm[3] for _, b in cl)
        if (ux1 - ux0) < 0.35 or (uy1 - uy0) > 0.72 or (uy1 - uy0) < 0.04:
            continue

        leader_hits = sum(1 for ln in all_lines if _BORDERLESS_LEADER_MULTI_VAL_RE.search(ln))
        if leader_hits >= 2:
            regions.append(
                {
                    "indices": [i for i, _ in cl],
                    "union_bbox": (ux0, uy0, ux1, uy1),
                    "reason": "borderless_leader_table",
                }
            )
            continue

        toc_tail_nums: list[int] = []
        for ln in all_lines:
            m_tail = re.search(r"\s+(\d{1,4})\s*$", ln)
            if m_tail is not None and len(_BORDERLESS_DATA_TOK_RE.findall(ln)) <= 1:
                toc_tail_nums.append(int(m_tail.group(1)))
        if len(toc_tail_nums) >= max(3, int(0.55 * len(all_lines))) and all(
            a <= b for a, b in zip(toc_tail_nums, toc_tail_nums[1:], strict=False)
        ):
            continue

        data_lines = sum(1 for ln in all_lines if _BORDERLESS_DATA_TOK_RE.search(ln))
        mean_len = sum(len(ln) for ln in all_lines) / float(len(all_lines))
        if data_lines < max(3, int(math.ceil(0.60 * len(all_lines)))) or mean_len > 110.0:
            continue

        px0, py0 = max(0, int(round(ux0 * w_img))), max(0, int(round(uy0 * h_img)))
        px1, py1 = min(w_img, int(round(ux1 * w_img))), min(h_img, int(round(uy1 * h_img)))
        if (px1 - px0) < 220 or (py1 - py0) < 54:
            continue
        crop = rgb.crop((px0, py0, px1, py1))
        try:
            if _crop_has_aligned_column_gutters(crop, min_gutters=2, min_rows=3):
                regions.append(
                    {
                        "indices": [i for i, _ in cl],
                        "union_bbox": (ux0, uy0, ux1, uy1),
                        "reason": "borderless_aligned_grid",
                    }
                )
        finally:
            crop.close()

    return regions


def accept_missed_borderless_table_rescue(
    orig_texts: list[str],
    cand_html: str,
    cand_sig: dict[str, Any] | None,
) -> bool:
    """Strictly accept a rescued borderless HTML table ONLY when rectangular, non-looping, and content-preserving."""
    if not cand_html or "<table" not in cand_html.lower():
        return False
    if has_degenerate_loop(cand_html, "table"):
        return False
    if cand_sig is None or not cand_sig.get("valid", False):
        return False
    if int(cand_sig.get("rows", 0)) < 2 or int(cand_sig.get("width", 0)) < 2:
        return False
    if int(cand_sig.get("cells", 0)) < 4:
        return False

    orig_joined = "\n".join(t for t in orig_texts if t)
    orig_nums = re.findall(r"\d+(?:[.,]\d+)*", orig_joined)
    cand_plain = _HTML_TAG_STRIP_RE.sub(" ", cand_html)
    cand_nums = re.findall(r"\d+(?:[.,]\d+)*", cand_plain)
    if orig_nums and len(cand_nums) < int(0.85 * len(orig_nums)):
        return False

    orig_alnum = len(re.findall(r"[A-Za-z0-9\u4e00-\u9fff\uac00-\ud7af]", orig_joined))
    cand_alnum = len(re.findall(r"[A-Za-z0-9\u4e00-\u9fff\uac00-\ud7af]", cand_plain))
    if orig_alnum >= 20 and not (0.70 * orig_alnum <= cand_alnum <= 1.65 * orig_alnum):
        return False
    return True


_CROSS_BLOCK_HYPHEN_END_RE = re.compile(r"(?<![A-Za-z\u00c0-\u024f-])([A-Za-z\u00c0-\u024f]{2,})-$")
_CROSS_BLOCK_HYPHEN_START_RE = re.compile(r"^[a-z\u00df-\u024f]")


def _should_dehyphenate_text_blocks(prev_text: str, next_text: str) -> bool:
    """Return True when two consecutive body ``text`` blocks split a hyphenated Latin word."""
    if not prev_text or not next_text:
        return False
    if prev_text.endswith("--") or prev_text.count("$") % 2 != 0:
        return False
    return bool(
        _CROSS_BLOCK_HYPHEN_END_RE.search(prev_text)
        and _CROSS_BLOCK_HYPHEN_START_RE.match(next_text)
    )


def blocks_to_artifacts(
    pages_blocks: list[tuple[tuple[int, int], list[LayoutBlock]]],
    *,
    include_table_semantics: bool = True,
    page_metrics: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Assemble multi-page parsed blocks into Markdown, content_list, middle_json, and tables_structured."""
    content_list: list[dict[str, Any]] = []
    pdf_info: list[dict[str, Any]] = []
    md_pages: list[str] = []

    for page_idx, ((page_w, page_h), blocks) in enumerate(pages_blocks):
        page_cl: list[dict[str, Any]] = []
        para_blocks: list[dict[str, Any]] = []
        page_md_parts: list[str] = []
        prev_is_plain_text = False

        # Aggregate list items contained inside <label:list> blocks (overlap >= 0.8)
        list_indices = [i for i, b in enumerate(blocks) if b.block_type == "list"]
        list_children: dict[int, list[str]] = {i: [] for i in list_indices}
        absorbed_to_list: set[int] = set()
        if list_indices:
            for bi, blk in enumerate(blocks):
                if blk.block_type not in ("text", "ref_text"):
                    continue
                txt = blk.content.strip()
                if not txt:
                    continue
                for li in list_indices:
                    if overlap_ratio_in_box1(blk.bbox_norm, blocks[li].bbox_norm) >= 0.8:
                        list_children[li].append(txt)
                        absorbed_to_list.add(bi)
                        break

        for bi, blk in enumerate(blocks):
            x0, y0, x1, y1 = blk.bbox_norm
            bbox_px = [int(round(x0 * page_w)), int(round(y0 * page_h)), int(round(x1 * page_w)), int(round(y1 * page_h))]
            bbox_1000 = [int(round(x0 * 1000)), int(round(y0 * 1000)), int(round(x1 * 1000)), int(round(y1 * 1000))]
            btype = blk.block_type
            text = blk.content.strip()

            if btype in DISCARD_TYPES:
                continue

            if btype == "list":
                items = list_children.get(bi) or []
                if items:
                    joined = "  \n".join(items)
                    item: dict[str, Any] = {"type": "text", "text": joined, "bbox": bbox_1000, "page_idx": page_idx}
                    page_md_parts.append(joined)
                    prev_is_plain_text = False
                    page_cl.append(item)
                    para_blocks.append({"type": "list", "bbox": bbox_px, "content": joined, "angle": blk.angle})
                continue

            if bi in absorbed_to_list:
                continue

            if btype == "table":
                item = {
                    "type": "table",
                    "table_body": text,
                    "table_caption": [],
                    "table_footnote": [],
                    "bbox": bbox_1000,
                    "page_idx": page_idx,
                }
                if text:
                    page_md_parts.append(text)
                    prev_is_plain_text = False
            elif btype in FORMULA_BLOCK_TYPES:
                item = {"type": "equation", "text": text, "text_format": "latex", "bbox": bbox_1000, "page_idx": page_idx}
                if text:
                    page_md_parts.append(f"$$\n{text}\n$$")
                    prev_is_plain_text = False
            elif btype in FIGURE_BLOCK_TYPES:
                item = {"type": "image", "img_path": "", "image_caption": [], "bbox": bbox_1000, "page_idx": page_idx}
                if text:
                    item["text"] = text
                    page_md_parts.append(text)
                    prev_is_plain_text = False
                if blk.figure_understanding is not None:
                    item["figure_understanding"] = blk.figure_understanding
            elif btype == "title":
                item = {"type": "text", "text": text, "text_level": 1, "bbox": bbox_1000, "page_idx": page_idx}
                if text:
                    page_md_parts.append(f"# {text}")
                    prev_is_plain_text = False
            elif btype == "code":
                item = {"type": "code", "code_body": text, "bbox": bbox_1000, "page_idx": page_idx}
                if text:
                    page_md_parts.append(f"```\n{text}\n```")
                    prev_is_plain_text = False
            else:
                item = {"type": "text", "text": text, "bbox": bbox_1000, "page_idx": page_idx}
                if text:
                    is_body_text = btype == "text"
                    if prev_is_plain_text and is_body_text and page_md_parts and _should_dehyphenate_text_blocks(page_md_parts[-1], text):
                        page_md_parts[-1] = page_md_parts[-1][:-1] + text
                    else:
                        page_md_parts.append(text)
                    prev_is_plain_text = is_body_text

            page_cl.append(item)
            pb_entry: dict[str, Any] = {"type": item["type"], "bbox": bbox_px, "content": text, "angle": blk.angle}
            if blk.figure_understanding is not None:
                pb_entry["figure_understanding"] = blk.figure_understanding
            para_blocks.append(pb_entry)

        content_list.extend(page_cl)
        pdf_info.append({"page_idx": page_idx, "page_size": [page_w, page_h], "para_blocks": para_blocks})
        md_pages.append("\n\n".join(p for p in page_md_parts if p).strip())

    md_content = "\n\n".join(p for p in md_pages if p) + ("\n" if any(md_pages) else "")
    result: dict[str, Any] = {
        "md_content": md_content,
        "content_list": content_list,
        "middle_json": {"pdf_info": pdf_info, "_backend": "uzhi-ocr"},
    }
    if include_table_semantics:
        try:
            result["tables_structured"] = extract_structured_tables_from_content_list(content_list)
        except Exception:
            result["tables_structured"] = []
    if page_metrics is not None:
        result["page_metrics"] = page_metrics
    return result
