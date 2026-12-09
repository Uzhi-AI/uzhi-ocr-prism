"""Structured Table Hierarchy, Cell Position & Cell Semantic Type Engine for Uzhi-OCR.

Zero external dependencies (Python stdlib ``html.parser`` + precompiled ``re`` only),
sub-millisecond per table (<2.5ms/table typical), and crash-proof against malformed or
truncated HTML tables produced by OCR models.

Extracts every ``<table>...</table>`` block from Markdown/HTML output into structured JSON:
- Exact 2D grid with sanitized/clamped ``rowspan`` and ``colspan`` -> ``row_idx``,
  ``col_idx``, ``row_span``, ``col_span``, ``num_rows``, ``num_cols``.
- Multi-level column header detection (``<thead>``, ``<th>``, and pure-``<td>`` OTSL/HTML
  financial tables) -> ``header_row_indices`` and per-column ``col_header_path``.
- Row hierarchy detection (leading whitespace/CSS indent, Chinese & English numbering
  such as ``一、``, ``(一)``, ``1.``, ``其中：``, ``减：``, ``加：``, rowspan group columns,
  section headers, subtotals, totals) -> ``row_header_cols``, ``indent_level``,
  ``row_header_path``, ``is_section_header``, ``is_subtotal``, ``is_total``.
- Cell semantic typing across 14 types (``column_header``, ``row_header``, ``section_header``,
  ``total_label``, ``currency``, ``percentage``, ``numeric``, ``ratio``, ``date``,
  ``identifier``, ``unit``, ``note``, ``text``, ``empty``) with normalized ``parsed_value``
  and ``unit``.
- Compact ``row_records`` view mapping each data row's ``row_header_path`` and
  ``col_header_path`` to typed values for downstream RAG, analytics, and audit SQL pipelines.
"""

from __future__ import annotations

import difflib
import html as _html
import math
import re
import unicodedata
from dataclasses import dataclass, field
from html.parser import HTMLParser
from typing import Any, Sequence

# Hard safety caps against hallucinated/pathological OCR spans
_MAX_COLSPAN = 128
_MAX_ROWSPAN = 512

# Locate <table>...</table> blocks; also tolerate a truncated trailing <table> without </table>
_TABLE_TAG_OPEN_RE = re.compile(r"<table\b[^>]*>", re.IGNORECASE)
_TABLE_TAG_TOKEN_RE = re.compile(r"</?table\b[^>]*>", re.IGNORECASE)

# Pre-table unit line in surrounding Markdown (e.g. "单位：人民币万元" / "Unit: RMB Million")
_PRE_TABLE_UNIT_RE = re.compile(
    r"(?:货币)?单位\s*[：:]\s*([^\s，。；;、|<>]{1,24})|units?\s*:\s*([^\n,;<>|]{1,32})",
    re.IGNORECASE,
)

# Inline unit extraction from column headers or banners
_HEADER_PAREN_UNIT_RE = re.compile(
    r"[（(]\s*(?:单位\s*[：:]\s*)?"
    r"(人民币?(?:亿元|万元|千元|元)|亿元|万元|千元|百万元|美元|港元|欧元|元|%|％|"
    r"个百分点|百分点|bps|bp|倍|股|万股|亿股|吨|万吨|千瓦时|kWh|MW|GW|"
    r"RMB|CNY|USD|HKD|EUR|GBP|\$[MBK]?|¥[万亿]?|￥[万亿]?|人|家|台|套|件|个|次|天|月|年)"
    r"\s*[）)]",
    re.IGNORECASE,
)
_BANNER_UNIT_RE = re.compile(
    r"^\s*(?:(?:货币|金额)?单位\s*[：:]\s*([^\s，。；;]{1,24})|units?\s*:\s*([^\n,;]{1,32}))\s*$",
    re.IGNORECASE,
)

# CSS indentation extraction
_CSS_INDENT_RE = re.compile(
    r"(?:padding-left|margin-left|text-indent)\s*:\s*(\d+(?:\.\d+)?)\s*(px|em|rem|pt|ch)?",
    re.IGNORECASE,
)

# Span integer parsing (handles "2", " 2 ", "2px", etc.)
_LEADING_INT_RE = re.compile(r"^\s*([+-]?\d+)")

# Whitespace cleanup inside normalized text
_MULTI_SPACE_RE = re.compile(r"[ \t\u00a0\u3000]+")

# Empty / accounting dash placeholders
_EMPTY_DASH_RE = re.compile(r"^[\s\-–—－−_/\\·•]*$|^n/?a$|^null$|^none$", re.IGNORECASE)

# Row hierarchy prefixes & numbering
_CN_MAJOR_NUM_RE = re.compile(r"^[一二三四五六七八九十百千万]+\s*[、.．]")
_CN_CHAPTER_RE = re.compile(r"^第[一二三四五六七八九十百\d]+(?:部分|章|节|类|项)")
_CN_PAREN_NUM_RE = re.compile(r"^[（(]\s*[一二三四五六七八九十]+\s*[）)]")
_ARABIC_NUM_RE = re.compile(r"^\d{1,3}\s*[、.．]\s*(?!\d)\S")
_ALPHA_NUM_RE = re.compile(r"^[A-Za-z]\s*[、.)）]\s*\S")
_ARABIC_PAREN_NUM_RE = re.compile(r"^[（(]\s*\d{1,3}\s*[）)]|^[①②③④⑤⑥⑦⑧⑨⑩⑪⑫⑬⑭⑮⑯⑰⑱⑲⑳]")
_BULLET_PREFIX_RE = re.compile(r"^(?:[-•·▪▫◆◇▶►–—]\s+)")
_BREAKDOWN_PREFIX_RE = re.compile(
    r"^(?:其中|减去?|加上?|包括|含|不含|扣除|扣减|剔除)\s*[：:]"
    r"|^(?:of\s+which|including|incl\.|less|minus|add|plus|deduct|excluding)\s*[:：]?",
    re.IGNORECASE,
)

# Total / subtotal detection
_SUBTOTAL_RE = re.compile(r"(?:小计|sub[\s-]*total)", re.IGNORECASE)
_GRAND_TOTAL_RE = re.compile(
    r"(?:总计|总合计|合计总计|资产总计|负债和所有者权益(?:或股东权益)?总计|负债及所有者权益总计|"
    r"grand\s+total|\btotal\s+(?:assets|liabilities\s+and\s+equity)\b)",
    re.IGNORECASE,
)
_TOTAL_RE = re.compile(
    r"(?:总计|合计|汇总|净额|\btotal\b|\bsum\b|\bnet\s+(?:amount|cash|assets?|income|profit|loss)\b)",
    re.IGNORECASE,
)

# Column header keyword heuristics (Chinese & English financial/enterprise tables)
_COL_HEADER_KW_RE = re.compile(
    r"(?:项目|科目|指标|名称|内容|摘要|类别|分类|序号|编号|附注|注释|备注|说明|单位|币种|"
    r"金额|余额|发生额|本期|上期|期末|期初|年初|年末|本年|上年|年度|季度|月份|日期|时间|"
    r"占比|比例|比重|同比|环比|增减|变动|增幅|跌幅|毛利率|净利率|收益率|增长率|比率|"
    r"资产|负债|权益|收入|成本|费用|利润|现金|数量|单价|价格|合计|总计|小计|"
    r"item|account|metric|description|category|name|note|ref|unit|currency|"
    r"amount|balance|revenue|cost|expense|profit|income|asset|liabilit|equity|cash|"
    r"total|subtotal|ratio|rate|margin|share|change|yoy|qoq|date|period|year|fy\d{2,4}|q[1-4])",
    re.IGNORECASE,
)
_ROW_HEADER_COL_KW_RE = re.compile(
    r"(?:项目|科目|指标|名称|内容|摘要|类别|分类|大类|明细|资产|负债|所有者权益|股东权益|报表项目|"
    r"item|line\s*item|account|metric|description|category|section|name|particulars)",
    re.IGNORECASE,
)
_SERIAL_COL_KW_RE = re.compile(r"^(?:序号|编号|行次|行号|代码|编码|no\.?|#|id|code|seq|line)$", re.IGNORECASE)
_NOTE_COL_KW_RE = re.compile(r"(?:附注|注释|注解|备注|说明|脚注|note|notes|footnote|ref\.?|remark)", re.IGNORECASE)
_UNIT_COL_KW_RE = re.compile(r"^(?:单位|计量单位|币种|货币单位|unit|units|uom|currency)$", re.IGNORECASE)
_ID_COL_KW_RE = re.compile(
    r"(?:序号|编号|行次|代码|编码|股票代码|证券代码|合同号|合同编号|发票号|账号|卡号|税号|工号|订单号|"
    r"\bno\.?\b|\bid\b|\bcode\b|\bsku\b|\bisin\b|\bticker\b)",
    re.IGNORECASE,
)
_PCT_COL_KW_RE = re.compile(
    r"(?:%|％|占比|比例|比重|毛利率|净利率|增长率|增速|收益率|资产负债率|同比|环比|变动幅度|增减幅|百分点|"
    r"\brate\b|\bmargin\b|\bpercent|\byoy\b|\bqoq\b|\bgrowth\b|\broe\b|\broa\b|\bshare\b)",
    re.IGNORECASE,
)
_RATIO_COL_KW_RE = re.compile(
    r"(?:比率|倍数|周转率|流动比率|速动比率|市盈率|市净率|杠杆|\bratio\b|\bmultiple\b|\bturnover\b|\bp/e\b|\bp/b\b)",
    re.IGNORECASE,
)
_CURRENCY_COL_KW_RE = re.compile(
    r"(?:金额|余额|发生额|收入|成本|费用|利润|资产|负债|权益|现金|原值|净值|账面价值|公允价值|预算|报价|单价|价格|市值|总额|净额|"
    r"本期|上期|期末|期初|年初|年末|本年|上年|亿元|万元|千元|人民币|元|¥|￥|\$|€|£|"
    r"\bamount\b|\bbalance\b|\brevenue\b|\bsales\b|\bcost\b|\bexpense\b|\bprofit\b|\bincome\b|"
    r"\bassets?\b|\bliabilit|\bequity\b|\bcash\b|\bprice\b|\bvalue\b|\brmb\b|\bcny\b|\busd\b|\bhkd\b|\beur\b)",
    re.IGNORECASE,
)

# Standalone unit values
_STANDALONE_UNIT_RE = re.compile(
    r"^(?:人民币?(?:亿元|万元|千元|元)|亿元|万元|千元|百万元|元|美元|港元|欧元|日元|英镑|"
    r"RMB|CNY|USD|HKD|EUR|GBP|JPY|%|％|‰|bps|bp|个百分点|百分点|倍|"
    r"股|万股|亿股|吨|万吨|千克|kg|g|克|米|m|km|m²|㎡|平方米|立方米|m³|升|L|"
    r"kWh|MWh|GWh|MW|GW|kW|人|万人|家|台|套|件|个|次|笔|项|年|月|日|天|小时|h)$",
    re.IGNORECASE,
)

# Date / reporting period patterns
_ISO_DATE_RE = re.compile(r"^(19\d{2}|20\d{2}|21\d{2})[-/.年](\d{1,2})(?:[-/.月](\d{1,2})日?)?$")
_CN_YEAR_PERIOD_RE = re.compile(
    r"^(19\d{2}|20\d{2}|21\d{2})\s*(?:年度|年|年半年度|年上半年度|年下半年|年第一季度|年第二季度|年第三季度|年第四季度|年Q[1-4]|Q[1-4])$",
    re.IGNORECASE,
)
_EN_PERIOD_RE = re.compile(
    r"^(?:FY\s*(?:19|20)?\d{2}|Q[1-4]\s*(?:19|20)\d{2}|(?:19|20)\d{2}\s*Q[1-4]|"
    r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\.?\s+\d{1,2},?\s+(?:19|20)\d{2}|"
    r"\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\.?,?\s+(?:19|20)\d{2})$",
    re.IGNORECASE,
)
_DATE_RANGE_RE = re.compile(
    r"^(?:19|20)\d{2}[-/.年]\d{1,2}(?:[-/.月]\d{1,2}日?)?\s*(?:至|到|~|—|–|-)\s*"
    r"(?:19|20)\d{2}[-/.年]\d{1,2}(?:[-/.月]\d{1,2}日?)?$"
)
_BARE_YEAR_RE = re.compile(r"^(?:19\d{2}|20\d{2})$")

# Footnote / note reference patterns
_EXPLICIT_NOTE_RE = re.compile(
    r"^(?:附注\s*[一二三四五六七八九十\d(（、.．)]+|"
    r"注\s*\d+(?:[.、]\d+)*|"
    r"notes?\s*\d+(?:\.\d+)*|"
    r"[一二三四五六七八九十]+[、.．]\s*\d+(?:[.、]\d+)*|"
    r"[一二三四五六七八九十]+[（(]\s*\d+\s*[）)]|"
    r"\[\d+\])$",
    re.IGNORECASE,
)

# Identifier / code patterns (stock tickers, leading-zero codes, structured doc/invoice IDs)
_EXPLICIT_ID_RE = re.compile(
    r"^(?:\d{6}\.(?:SH|SZ|BJ|HK)|"
    r"0\d{3,19}|"
    r"[A-Z]{1,6}[-_]\d{2,}(?:[-_][A-Z0-9]+)*|"
    r"[0-9A-HJ-NPQRTUWXY]{18})$",
)

# Numeric / currency / percentage / ratio value parsing
_PCT_VAL_RE = re.compile(
    r"^\s*(?P<op>[（(])?\s*(?P<sign>[+\-－−])?\s*"
    r"(?P<num>(?:\d{1,3}(?:[,， ]\d{3})+|\d+)(?:\.\d+)?)\s*"
    r"(?P<u1>%|％|‰|个百分点|百分点|bps|bp)?\s*"
    r"(?P<cp>[）)])?\s*"
    r"(?P<u2>%|％|‰|个百分点|百分点|bps|bp)?\s*$",
    re.IGNORECASE,
)

_RATIO_COLON_RE = re.compile(r"^\s*\d+(?:\.\d+)?\s*[:：]\s*\d+(?:\.\d+)?\s*$")
_RATIO_MULT_RE = re.compile(
    r"^\s*(?P<op>[（(])?\s*(?P<sign>[+\-－−])?\s*"
    r"(?P<num>(?:\d{1,3}(?:[,， ]\d{3})+|\d+)(?:\.\d+)?)\s*"
    r"(?P<unit>倍|x|X)\s*(?P<cp>[）)])?\s*$"
)

_CURRENCY_PREFIX_TOKENS = r"(?:HK\$|US\$|NT\$|RMB|CNY|USD|HKD|EUR|GBP|JPY|¥|￥|\$|€|£)"
_CURRENCY_SUFFIX_TOKENS = r"(?:人民币?(?:亿元|万元|千元|元)|亿元|万元|千元|百万元|元|美元|港元|欧元|RMB|CNY|USD|HKD|EUR|GBP)"
_CURRENCY_MAG_TOKENS = r"(?:M|B|K)"
_CURRENCY_VAL_RE = re.compile(
    rf"^\s*(?P<op1>[（(])?\s*(?P<pre1>{_CURRENCY_PREFIX_TOKENS})?\s*"
    rf"(?P<sign>[+\-－−])?\s*(?P<op2>[（(])?\s*(?P<pre2>{_CURRENCY_PREFIX_TOKENS})?\s*"
    r"(?P<num>(?:\d{1,3}(?:[,， ]\d{3})+|\d+)(?:\.\d+)?)\s*"
    rf"(?P<suf1>{_CURRENCY_SUFFIX_TOKENS}|{_CURRENCY_MAG_TOKENS})?\s*"
    r"(?P<cp>[）)])?\s*"
    rf"(?P<suf2>{_CURRENCY_SUFFIX_TOKENS}|{_CURRENCY_MAG_TOKENS})?\s*$",
    re.IGNORECASE,
)

_NUMERIC_VAL_RE = re.compile(
    r"^\s*(?P<op>[（(])?\s*(?P<sign>[+\-－−])?\s*"
    r"(?P<num>(?:\d{1,3}(?:[,， ]\d{3})+|\d+)(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*"
    r"(?P<cp>[）)])?\s*"
    r"(?P<unit>万股|亿股|股|万吨|吨|千瓦时|kWh|MW|GW|万人|人|家|台|套|件|个|次|笔|项|天|月|年|km|m²|㎡|m|kg|g)?\s*$"
)


@dataclass
class _RawCell:
    tag: str
    section: str
    raw_text: str = ""
    rowspan: int = 1
    colspan: int = 1
    style: str = ""
    css_class: str = ""
    align: str = ""
    chunks: list[str] = field(default_factory=list)


@dataclass
class _RawRow:
    section: str
    cells: list[_RawCell] = field(default_factory=list)


def _parse_span_attr(val: str | None, *, max_val: int) -> int:
    if not val:
        return 1
    m = _LEADING_INT_RE.match(val)
    if not m:
        return 1
    try:
        n = int(m.group(1))
    except ValueError:
        return 1
    if n < 1:
        return 1
    return min(n, max_val)


def _normalize_cell_text(raw: str) -> str:
    """Clean cell text while preserving meaningful line breaks from <br>."""
    if not raw:
        return ""
    if "\n" not in raw and "\r" not in raw:
        s = raw.strip()
        if "  " in s or "\t" in s or "\u00a0" in s or "\u3000" in s:
            return _MULTI_SPACE_RE.sub(" ", s)
        return s
    lines = raw.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    cleaned = [_MULTI_SPACE_RE.sub(" ", ln).strip() for ln in lines]
    cleaned = [ln for ln in cleaned if ln]
    return "\n".join(cleaned)


def _measure_leading_indent(raw_text: str, style: str = "", css_class: str = "") -> int:
    """Measure leading indentation in abstract indent units (0, 1, 2, ...)."""
    if not style and not css_class:
        if not raw_text or raw_text[0] not in " \t\u00a0\u3000\n\r":
            return 0
    spaces = 0
    # Measure leading spaces on the first non-empty line
    for line in raw_text.replace("\r\n", "\n").split("\n"):
        if line.strip():
            for ch in line:
                if ch == " " or ch == "\u00a0":
                    spaces += 1
                elif ch == "\u3000":
                    spaces += 2
                elif ch == "\t":
                    spaces += 4
                else:
                    break
            break

    css_units = 0
    if style:
        m = _CSS_INDENT_RE.search(style)
        if m:
            try:
                val = float(m.group(1))
                unit = (m.group(2) or "px").lower()
                if unit == "px":
                    css_units = int(round(val / 12.0))
                elif unit in {"em", "rem"}:
                    css_units = int(round(val))
                elif unit == "pt":
                    css_units = int(round(val / 9.0))
                elif unit == "ch":
                    css_units = int(round(val / 2.0))
            except ValueError:
                pass
    if css_units == 0 and css_class:
        m_cls = re.search(r"indent[-_]?(\d+)", css_class, re.IGNORECASE)
        if m_cls:
            css_units = min(8, int(m_cls.group(1)))

    space_units = spaces // 2 if spaces >= 2 else (1 if spaces == 1 else 0)
    return min(10, max(space_units, css_units))


class _SingleHTMLTableParser(HTMLParser):
    """Crash-proof HTML5-lenient parser for a single ``<table>`` block."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.rows: list[_RawRow] = []
        self.caption_parts: list[str] = []
        self._table_depth: int = 0
        self._section: str = "tbody"
        self._in_caption: bool = False
        self._cur_row: _RawRow | None = None
        self._cur_cell: _RawCell | None = None

    def _close_cell(self) -> None:
        if self._cur_cell is not None:
            self._cur_cell.raw_text = "".join(self._cur_cell.chunks)
            self._cur_cell.chunks.clear()
            if self._cur_row is None:
                self._cur_row = _RawRow(section=self._section)
            self._cur_row.cells.append(self._cur_cell)
            self._cur_cell = None

    def _close_row(self) -> None:
        self._close_cell()
        if self._cur_row is not None:
            if self._cur_row.cells:
                self.rows.append(self._cur_row)
            self._cur_row = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t == "table":
            self._table_depth += 1
            return
        # Flatten nested tables cleanly into enclosing cell text instead of corrupting outer grid
        if self._table_depth > 1:
            if t in {"tr", "br", "p", "div"} and self._cur_cell is not None:
                self._cur_cell.chunks.append("\n")
            elif t in {"td", "th"} and self._cur_cell is not None:
                self._cur_cell.chunks.append(" ")
            return

        if t in {"thead", "tbody", "tfoot"}:
            self._close_row()
            self._section = t
        elif t == "caption":
            self._close_row()
            self._in_caption = True
        elif t == "tr":
            self._close_row()
            self._cur_row = _RawRow(section=self._section)
        elif t in {"td", "th"}:
            self._close_cell()
            if self._cur_row is None:
                self._cur_row = _RawRow(section=self._section)
            attr_map = {k.lower(): (v or "") for k, v in attrs}
            self._cur_cell = _RawCell(
                tag=t,
                section=self._section,
                rowspan=_parse_span_attr(attr_map.get("rowspan"), max_val=_MAX_ROWSPAN),
                colspan=_parse_span_attr(attr_map.get("colspan"), max_val=_MAX_COLSPAN),
                style=attr_map.get("style", ""),
                css_class=attr_map.get("class", ""),
                align=attr_map.get("align", "").strip().lower(),
            )
        elif t in {"br", "p", "div", "li"}:
            if self._cur_cell is not None and self._cur_cell.chunks:
                self._cur_cell.chunks.append("\n")

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t == "br" and self._cur_cell is not None and self._cur_cell.chunks:
            self._cur_cell.chunks.append("\n")
        elif t in {"td", "th"} and self._table_depth <= 1:
            self.handle_starttag(t, attrs)
            self._close_cell()

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t == "table":
            if self._table_depth > 1:
                self._table_depth -= 1
                return
            self._close_row()
            self._table_depth = max(0, self._table_depth - 1)
            return
        if self._table_depth > 1:
            return
        if t in {"td", "th"}:
            self._close_cell()
        elif t == "tr":
            self._close_row()
        elif t in {"thead", "tbody", "tfoot"}:
            self._close_row()
            self._section = "tbody"
        elif t == "caption":
            self._in_caption = False

    def handle_data(self, data: str) -> None:
        if self._in_caption:
            self.caption_parts.append(data)
        elif self._cur_cell is not None:
            self._cur_cell.chunks.append(data)

    def finalize(self) -> None:
        self._close_row()


# Fast C-engine tag tokenizer for flat tables (falls back to HTMLParser when nested <table> exists)
_FAST_TABLE_TAG_RE = re.compile(
    r"<(/?)(tr|td|th|thead|tbody|tfoot|caption|br|p|div|li)\b([^>]*)>",
    re.IGNORECASE,
)
_FAST_ANY_TAG_RE = re.compile(r"<[^>]+>")
_FAST_ATTR_RE = re.compile(
    r"""(rowspan|colspan|style|class)\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'=<>`]+))""",
    re.IGNORECASE,
)


def _parse_table_fast(table_html: str) -> tuple[list[_RawRow], str]:
    """Ultra-fast stdlib C-regex HTML table parser for flat tables; delegates nested tables to HTMLParser."""
    # Check for nested <table beyond the opening tag
    m_first = _TABLE_TAG_OPEN_RE.search(table_html)
    start_pos = m_first.end() if m_first else 0
    if "<table" in table_html[start_pos:].lower():
        parser = _SingleHTMLTableParser()
        try:
            parser.feed(table_html)
            parser.close()
        except Exception:
            pass
        parser.finalize()
        return parser.rows, "".join(parser.caption_parts)

    # Trim trailing </table> if present
    end_idx = table_html.lower().rfind("</table>")
    body = table_html[start_pos:end_idx] if end_idx > start_pos else table_html[start_pos:]

    rows: list[_RawRow] = []
    caption_parts: list[str] = []
    section = "tbody"
    in_caption = False
    cur_row: _RawRow | None = None
    cur_cell: _RawCell | None = None
    last_pos = 0

    def _emit_text(chunk: str) -> None:
        if not chunk:
            return
        if "<" in chunk:
            chunk = _FAST_ANY_TAG_RE.sub("", chunk)
        if "&" in chunk:
            chunk = _html.unescape(chunk)
        if in_caption:
            caption_parts.append(chunk)
        elif cur_cell is not None:
            cur_cell.chunks.append(chunk)

    def _close_cell() -> None:
        nonlocal cur_cell, cur_row
        if cur_cell is not None:
            cur_cell.raw_text = "".join(cur_cell.chunks)
            cur_cell.chunks.clear()
            if cur_row is None:
                cur_row = _RawRow(section=section)
            cur_row.cells.append(cur_cell)
            cur_cell = None

    def _close_row() -> None:
        nonlocal cur_row
        _close_cell()
        if cur_row is not None:
            if cur_row.cells:
                rows.append(cur_row)
            cur_row = None

    for m in _FAST_TABLE_TAG_RE.finditer(body):
        if m.start() > last_pos:
            _emit_text(body[last_pos : m.start()])
        last_pos = m.end()

        is_close = bool(m.group(1))
        tag = m.group(2).lower()
        attrs_raw = m.group(3)
        is_self_close = attrs_raw.endswith("/")

        if is_close:
            if tag in {"td", "th"}:
                _close_cell()
            elif tag == "tr":
                _close_row()
            elif tag in {"thead", "tbody", "tfoot"}:
                _close_row()
                section = "tbody"
            elif tag == "caption":
                in_caption = False
        else:
            if tag in {"td", "th"}:
                _close_cell()
                if cur_row is None:
                    cur_row = _RawRow(section=section)
                rspan = 1
                cspan = 1
                style = ""
                css_cls = ""
                if attrs_raw and ("=" in attrs_raw):
                    for am in _FAST_ATTR_RE.finditer(attrs_raw):
                        k = am.group(1).lower()
                        v = am.group(2) if am.group(2) is not None else (am.group(3) if am.group(3) is not None else (am.group(4) or ""))
                        if k == "rowspan":
                            rspan = _parse_span_attr(v, max_val=_MAX_ROWSPAN)
                        elif k == "colspan":
                            cspan = _parse_span_attr(v, max_val=_MAX_COLSPAN)
                        elif k == "style":
                            style = v
                        elif k == "class":
                            css_cls = v
                cur_cell = _RawCell(
                    tag=tag,
                    section=section,
                    rowspan=rspan,
                    colspan=cspan,
                    style=style,
                    css_class=css_cls,
                )
                if is_self_close:
                    _close_cell()
            elif tag == "tr":
                _close_row()
                cur_row = _RawRow(section=section)
            elif tag in {"thead", "tbody", "tfoot"}:
                _close_row()
                section = tag
            elif tag == "caption":
                _close_row()
                in_caption = True
            elif tag in {"br", "p", "div", "li"}:
                if cur_cell is not None and cur_cell.chunks:
                    cur_cell.chunks.append("\n")

    if last_pos < len(body):
        _emit_text(body[last_pos:])
    _close_row()
    return rows, "".join(caption_parts)


def _iter_table_html_blocks(content: str) -> list[tuple[str, str | None]]:
    """Extract every top-level ``<table>...</table>`` block (plus optional unit hint from preceding line).

    Handles nested ``<table>`` tags and truncated/unclosed ``<table>`` blocks gracefully.
    """
    if not content or "<table" not in content.lower():
        return []

    blocks: list[tuple[str, str | None]] = []
    pos = 0
    n = len(content)

    while pos < n:
        m_open = _TABLE_TAG_OPEN_RE.search(content, pos)
        if not m_open:
            break
        start = m_open.start()

        # Look back up to 200 chars for a unit annotation right before the table (e.g. "单位：万元")
        pre_unit: str | None = None
        prefix = content[max(0, start - 200) : start]
        pre_lines = [ln.strip() for ln in prefix.splitlines() if ln.strip()]
        if pre_lines:
            m_u = _PRE_TABLE_UNIT_RE.search(pre_lines[-1])
            if m_u:
                pre_unit = (m_u.group(1) or m_u.group(2) or "").strip() or None

        depth = 1
        scan = m_open.end()
        end = n
        for tok in _TABLE_TAG_TOKEN_RE.finditer(content, scan):
            t_str = tok.group(0).lower()
            if t_str.startswith("</table"):
                depth -= 1
                if depth == 0:
                    end = tok.end()
                    break
            else:
                depth += 1
        blocks.append((content[start:end], pre_unit))
        pos = end

    return blocks


def _extract_unit_from_label(text: str) -> str | None:
    if not text:
        return None
    m = _HEADER_PAREN_UNIT_RE.search(text)
    if m:
        u = m.group(1).strip()
        return "%" if u == "％" else u
    m_ban = _BANNER_UNIT_RE.match(text)
    if m_ban:
        return (m_ban.group(1) or m_ban.group(2) or "").strip() or None
    if "%" in text or "％" in text:
        return "%"
    return None


def _parse_float_str(num_str: str, negative: bool) -> float | None:
    cleaned = num_str.replace(",", "").replace("，", "").replace(" ", "")
    try:
        val = float(cleaned)
    except ValueError:
        return None
    return -val if negative and val != 0.0 else val


def _parse_date_value(text: str) -> tuple[bool, str | None]:
    s = text.strip()
    if not s or len(s) > 48:
        return False, None
    m = _ISO_DATE_RE.match(s)
    if m:
        yr, mo, dy = int(m.group(1)), int(m.group(2)), m.group(3)
        if 1 <= mo <= 12:
            if dy is not None:
                di = int(dy)
                if 1 <= di <= 31:
                    return True, f"{yr:04d}-{mo:02d}-{di:02d}"
                return False, None
            return True, f"{yr:04d}-{mo:02d}"
        return False, None
    if _CN_YEAR_PERIOD_RE.match(s) or _EN_PERIOD_RE.match(s) or _DATE_RANGE_RE.match(s):
        return True, s
    return False, None


def _looks_like_data_number(text: str) -> bool:
    """Fast check: True for actual numerical/currency/percentage data values (NOT bare years or dates)."""
    s = text.strip()
    if not s or not any(ch.isdigit() for ch in s):
        return False
    if _BARE_YEAR_RE.match(s) or _parse_date_value(s)[0]:
        return False
    m_pct = _PCT_VAL_RE.match(s)
    if m_pct and (m_pct.group("u1") or m_pct.group("u2")):
        return True
    m_cur = _CURRENCY_VAL_RE.match(s)
    if m_cur:
        pre = m_cur.group("pre1") or m_cur.group("pre2")
        suf = m_cur.group("suf1") or m_cur.group("suf2")
        if suf and suf.upper() in {"M", "B", "K"} and not pre:
            suf = None
        has_curr = bool(pre or suf)
        has_neg_paren = bool(m_cur.group("op1") or m_cur.group("op2")) and bool(m_cur.group("cp"))
        num_s = m_cur.group("num")
        if has_curr or has_neg_paren or "," in num_s or "，" in num_s or "." in num_s:
            return True
    m_num = _NUMERIC_VAL_RE.match(s)
    if m_num:
        num_s = m_num.group("num")
        if "." in num_s or "," in num_s or "，" in num_s or m_num.group("sign") or m_num.group("op") or m_num.group("unit"):
            return True
        if num_s.isdigit():
            return True
    # Slash-paired numeric values common in broker KV tables (e.g. "500/500", "18.20/11.50");
    # calendar dates like "2024/01" were already excluded above via _parse_date_value.
    if "/" in s and re.match(r"^\s*[-+]?\d[\d,，\.]*%?\s*/\s*[-+]?\d[\d,，\.]*%?\s*$", s):
        return True
    return False


def _is_banner_unit_row(row_cells: list[dict[str, Any]], num_cols: int) -> str | None:
    non_empty = [c for c in row_cells if c["text"]]
    if len(non_empty) == 1 and (non_empty[0]["col_span"] >= max(2, num_cols - 1) or num_cols == 1):
        m = _BANNER_UNIT_RE.match(non_empty[0]["text"])
        if m:
            return (m.group(1) or m.group(2) or "").strip() or None
    return None


def _detect_header_rows(
    raw_rows: list[_RawRow],
    cells: list[dict[str, Any]],
    num_rows: int,
    num_cols: int,
) -> tuple[list[int], set[int], str | None]:
    """Detect multi-level column header rows reliably for both ``<thead>/<th>`` and pure-``<td>`` tables.

    Returns ``(header_row_indices, banner_row_indices, banner_unit)``.
    """
    if num_rows == 0 or num_cols == 0:
        return [], set(), None

    rows_cells: list[list[dict[str, Any]]] = [[] for _ in range(num_rows)]
    for cell in cells:
        rows_cells[cell["row_idx"]].append(cell)

    banner_rows: set[int] = set()
    banner_unit: str | None = None
    header_set: set[int] = set()

    # Check if row 0 is a table-wide unit banner (e.g. "单位：万元")
    start_row = 0
    if num_rows >= 2:
        bu = _is_banner_unit_row(rows_cells[0], num_cols)
        if bu:
            banner_unit = bu
            banner_rows.add(0)
            header_set.add(0)
            start_row = 1

    # 1. Explicit <thead> rows from start_row
    r = start_row
    while r < num_rows and raw_rows[r].section == "thead":
        header_set.add(r)
        r += 1

    # 2. Consecutive top rows where majority of non-empty cells are <th>
    while r < num_rows:
        rc = [c for c in rows_cells[r] if c["text"]]
        if not rc:
            break
        th_count = sum(1 for c in rc if c["_tag"] == "th")
        if th_count > 0 and th_count >= len(rc) * 0.5:
            header_set.add(r)
            r += 1
        else:
            break

    # 3. Expand downward through any rowspan originating in already-detected header rows
    def _expand_rowspans() -> None:
        changed = True
        while changed:
            changed = False
            if not header_set:
                break
            max_h = max(header_set)
            for cell in cells:
                if cell["row_idx"] in header_set:
                    end_r = cell["row_idx"] + cell["row_span"] - 1
                    for rr in range(cell["row_idx"] + 1, min(num_rows, end_r + 1)):
                        if rr not in header_set:
                            header_set.add(rr)
                            changed = True
            # Fill any gaps from start_row..max_h
            for rr in range(start_row, max_h + 1):
                if rr not in header_set:
                    header_set.add(rr)
                    changed = True

    _expand_rowspans()

    # 4. Pure-<td> heuristic (essential for OTSL-generated HTML tables with no <thead>/<th>)
    if not (header_set - banner_rows) and start_row < num_rows:
        r0_cells = [c for c in rows_cells[start_row] if c["text"]]
        if r0_cells:
            num_data_vals = sum(1 for c in r0_cells if _looks_like_data_number(c["text"]))
            has_span = any(c["col_span"] > 1 or c["row_span"] > 1 for c in r0_cells)
            has_kw = any(
                _COL_HEADER_KW_RE.search(c["text"])
                or _BARE_YEAR_RE.match(c["text"])
                or _parse_date_value(c["text"])[0]
                for c in r0_cells
            )
            # Check if later rows contain actual data numbers
            later_has_numbers = any(
                _looks_like_data_number(c["text"])
                for rr in range(start_row + 1, min(num_rows, start_row + 8))
                for c in rows_cells[rr]
            )
            is_full_section = (
                len(r0_cells) == 1
                and r0_cells[0]["col_span"] == num_cols
                and num_cols >= 2
                and bool(_CN_MAJOR_NUM_RE.match(r0_cells[0]["text"]))
            )
            if not is_full_section and num_data_vals == 0 and (has_span or has_kw or later_has_numbers or num_rows >= 2):
                header_set.add(start_row)
                _expand_rowspans()

    # 5. Detect additional sub-header rows below merged super-headers or unit-only sub-headers
    max_header_rows = min(5, max(1, num_rows - 1)) if num_rows >= 2 else num_rows
    while header_set and len(header_set) < max_header_rows:
        next_r = max(header_set) + 1
        if next_r >= num_rows:
            break
        prev_r = next_r - 1
        prev_has_colspan = any(c["col_span"] > 1 for c in rows_cells[prev_r])
        rc = [c for c in rows_cells[next_r] if c["text"]]
        if not rc:
            break
        # Full-width merged row below header is a section header, NOT a column header
        if len(rc) == 1 and rc[0]["col_span"] == num_cols and num_cols >= 2:
            break
        first_txt = rc[0]["text"]
        if (
            _CN_MAJOR_NUM_RE.match(first_txt)
            or _BREAKDOWN_PREFIX_RE.match(first_txt)
            or _TOTAL_RE.search(first_txt)
            or _SUBTOTAL_RE.search(first_txt)
        ):
            break
        if any(_looks_like_data_number(c["text"]) for c in rc):
            break

        # Sub-header criteria:
        # (a) previous header row had colspan > 1 AND this row has >= 2 header-like / date / unit cells
        # (b) OR all non-empty cells in this row are unit labels / column header keywords and following rows have numbers
        all_unit_or_kw = all(
            bool(
                _STANDALONE_UNIT_RE.match(c["text"])
                or _HEADER_PAREN_UNIT_RE.search(c["text"])
                or _COL_HEADER_KW_RE.search(c["text"])
                or _BARE_YEAR_RE.match(c["text"])
                or _parse_date_value(c["text"])[0]
            )
            for c in rc
        )
        later_has_numbers = any(
            _looks_like_data_number(c["text"])
            for rr in range(next_r + 1, min(num_rows, next_r + 6))
            for c in rows_cells[rr]
        )
        if (prev_has_colspan and len(rc) >= 2) or (all_unit_or_kw and later_has_numbers and len(rc) >= 1):
            header_set.add(next_r)
            _expand_rowspans()
        else:
            break

    # Safety guard: never consume all rows as headers in a multi-row table unless every row is <thead>
    if num_rows >= 2 and len(header_set) >= num_rows and not all(rr.section == "thead" for rr in raw_rows):
        header_set = {start_row} | banner_rows

    return sorted(header_set), banner_rows, banner_unit


def _detect_row_header_cols(
    grid: list[list[dict[str, Any] | None]],
    num_rows: int,
    num_cols: int,
    header_rows: set[int],
    col_header_paths: list[list[str]],
) -> tuple[list[int], set[int]]:
    """Detect row-header column indices (usually ``[0]``, or ``[0, 1]`` for grouped/serial tables).

    Returns ``(row_header_cols, serial_cols)``.
    """
    if num_cols <= 1:
        return ([0] if num_cols == 1 else []), set()

    data_rows = [r for r in range(num_rows) if r not in header_rows]
    if not data_rows:
        return [0], set()

    def _col_stats(col_idx: int) -> tuple[int, int, int, bool]:
        non_empty = 0
        numeric_like = 0
        text_like = 0
        has_rowspan = False
        for r in data_rows:
            cell = grid[r][col_idx]
            if cell is None:
                continue
            # Ignore full-width section banner rows when profiling columns
            if cell["col_span"] == num_cols and num_cols >= 2:
                continue
            if cell["row_span"] > 1 and cell["row_idx"] == r:
                has_rowspan = True
            txt = cell["text"]
            if not txt or _EMPTY_DASH_RE.match(txt):
                continue
            non_empty += 1
            if _looks_like_data_number(txt):
                numeric_like += 1
            else:
                text_like += 1
        return non_empty, text_like, numeric_like, has_rowspan

    col0_hdr = " ".join(col_header_paths[0]).strip() if col_header_paths else ""
    col1_hdr = " ".join(col_header_paths[1]).strip() if len(col_header_paths) > 1 else ""
    c0_n, c0_txt, c0_num, c0_rspan = _col_stats(0)
    c1_n, c1_txt, c1_num, _ = _col_stats(1)

    serial_cols: set[int] = set()
    col0_is_serial = bool(_SERIAL_COL_KW_RE.match(col0_hdr))
    col0_is_row_hdr = bool(_ROW_HEADER_COL_KW_RE.search(col0_hdr)) or (c0_n > 0 and c0_txt >= c0_num)

    if col0_is_serial:
        serial_cols.add(0)
        if num_cols >= 3 and not _NOTE_COL_KW_RE.search(col1_hdr) and not _UNIT_COL_KW_RE.match(col1_hdr):
            if _ROW_HEADER_COL_KW_RE.search(col1_hdr) or (c1_n > 0 and c1_txt >= c1_num):
                return [1], serial_cols
        return [0], serial_cols

    # Grouped 2-column row hierarchy (e.g. Col 0 has vertical rowspan categories, Col 1 has item names)
    if (
        num_cols >= 3
        and c0_rspan
        and col0_is_row_hdr
        and not _NOTE_COL_KW_RE.search(col1_hdr)
        and not _UNIT_COL_KW_RE.match(col1_hdr)
        and not _CURRENCY_COL_KW_RE.search(col1_hdr)
        and not _PCT_COL_KW_RE.search(col1_hdr)
        and (_ROW_HEADER_COL_KW_RE.search(col1_hdr) or (c1_n > 0 and c1_txt > c1_num and c1_num == 0))
    ):
        return [0, 1], serial_cols

    if col0_is_row_hdr or c0_n == 0:
        return [0], serial_cols
    return [], serial_cols


def _classify_row_prefix(label: str) -> tuple[int, bool, bool, bool]:
    """Classify a row label into ``(semantic_rank, is_breakdown, is_subtotal, is_total)``."""
    s = label.strip()
    if not s:
        return 40, False, False, False

    is_breakdown = bool(_BREAKDOWN_PREFIX_RE.match(s))
    is_subtotal = bool(_SUBTOTAL_RE.search(s))
    is_grand_total = bool(_GRAND_TOTAL_RE.search(s))
    # Avoid misclassifying breakdown items like "其中：应收账款净额" as total rows unless ending in 合计/总计/小计
    if is_breakdown and not re.search(r"(?:合计|总计|小计|\btotal\b)\s*$", s, re.IGNORECASE):
        is_total = False
        is_subtotal = False
    else:
        is_total = (not is_subtotal) and (is_grand_total or bool(_TOTAL_RE.search(s)))

    if is_grand_total:
        return 0, False, False, True
    if is_subtotal or is_total:
        return 5, False, is_subtotal, is_total
    if _CN_MAJOR_NUM_RE.match(s) or _CN_CHAPTER_RE.match(s):
        return 0, False, False, False
    if _CN_PAREN_NUM_RE.match(s):
        return 10, False, False, False
    if _ARABIC_NUM_RE.match(s) or _ALPHA_NUM_RE.match(s):
        return 20, False, False, False
    if _ARABIC_PAREN_NUM_RE.match(s):
        return 30, False, False, False
    if is_breakdown:
        return 50, True, False, False
    if _BULLET_PREFIX_RE.match(s):
        return 45, False, False, False
    return 40, False, False, False


@dataclass(frozen=True)
class _ColSemanticHints:
    is_note: bool
    is_unit: bool
    is_id: bool
    is_pct: bool
    is_ratio: bool
    is_currency: bool
    col_unit: str | None


_PLAIN_NUM_CHARS = frozenset("0123456789.,，+-－−()（） ")
_PURE_NUM_FAST_RE = re.compile(
    r"^\s*(?P<op>[（(])?\s*(?P<sign>[+\-－−])?\s*"
    r"(?P<num>(?:\d{1,3}(?:[,， ]\d{3})+|\d+)(?:\.\d+)?)\s*"
    r"(?P<cp>[）)])?\s*$"
)


def _classify_data_cell(
    text: str,
    *,
    hints: _ColSemanticHints,
    table_unit: str | None,
    table_unit_is_currency: bool,
) -> tuple[str, float | str | None, str | None]:
    """Classify a non-header data cell into ``(cell_type, parsed_value, unit)``."""
    s = text.strip()
    if not s or _EMPTY_DASH_RE.match(s):
        return "empty", None, None

    # 1. Explicit Note column
    if hints.is_note:
        return "note", s, None

    # 2. Unit column or standalone unit text
    if hints.is_unit:
        norm_u = "%" if s == "％" else s
        return "unit", norm_u, norm_u

    # Ultra-fast path for pure numeric/accounting strings like "125,430.50" or "(1,234.56)"
    if s[0] in "0123456789(（+-－−" and set(s) <= _PLAIN_NUM_CHARS:
        # Check identifier column or leading-zero code (e.g. "000123") or ISO dash/dot dates first
        if hints.is_id and len(s) <= 48:
            return "identifier", s, None
        if "-" in s or (s.count(".") >= 1 and s[0] in "12" and len(s) >= 6):
            is_dt, dt_val = _parse_date_value(s)
            if is_dt:
                return "date", dt_val, None
        if len(s) >= 4 and s[0] == "0" and s.isdigit():
            return "identifier", s, None
        m_fast = _PURE_NUM_FAST_RE.match(s)
        if m_fast:
            neg = (m_fast.group("sign") in {"-", "－", "−"}) or bool(m_fast.group("op") and m_fast.group("cp"))
            val = _parse_float_str(m_fast.group("num"), neg)
            if hints.is_pct:
                return "percentage", val, hints.col_unit or "%"
            if hints.is_ratio:
                return "ratio", val, hints.col_unit
            if hints.is_currency or table_unit_is_currency:
                return "currency", val, hints.col_unit or table_unit
            if (m_fast.group("op") and m_fast.group("cp")) and (
                table_unit or "," in m_fast.group("num") or "." in m_fast.group("num")
            ):
                return "currency", val, hints.col_unit or table_unit
            return "numeric", val, hints.col_unit

    if _STANDALONE_UNIT_RE.match(s):
        norm_u = "%" if s == "％" else s
        return "unit", norm_u, norm_u

    has_digit = any(ch.isdigit() for ch in s)

    # Fast path for purely non-numeric text (skip all numeric/date/currency/pct/ratio regexes!)
    if not has_digit:
        if _EXPLICIT_NOTE_RE.match(s):
            return "note", s, None
        if hints.is_id and len(s) <= 48 and "\n" not in s:
            return "identifier", s, None
        return "text", None, None

    if _EXPLICIT_NOTE_RE.match(s):
        return "note", s, None

    # 3. Date / reporting period
    is_dt, dt_val = _parse_date_value(s)
    if is_dt:
        return "date", dt_val, None

    # 4. Explicit Serial / Identifier column
    if hints.is_id and len(s) <= 48 and "\n" not in s:
        return "identifier", s, None

    # 5. Explicit Percentage value (contains %, ％, 百分点, bps)
    if "%" in s or "％" in s or "‰" in s or "点" in s or "bp" in s.lower():
        m_pct = _PCT_VAL_RE.match(s)
        if m_pct and (m_pct.group("u1") or m_pct.group("u2")):
            neg = (m_pct.group("sign") in {"-", "－", "−"}) or bool(m_pct.group("op") and m_pct.group("cp"))
            val = _parse_float_str(m_pct.group("num"), neg)
            raw_u = (m_pct.group("u1") or m_pct.group("u2") or "%").strip()
            unit = "%" if raw_u in {"%", "％"} else raw_u
            return "percentage", val, unit

    # 6. Explicit Ratio value ("3:1", "2.5x", "3.2倍")
    if ":" in s or "：" in s:
        if _RATIO_COLON_RE.match(s):
            return "ratio", s.replace("：", ":"), None
    if "倍" in s or "x" in s or "X" in s:
        m_rat = _RATIO_MULT_RE.match(s)
        if m_rat:
            neg = (m_rat.group("sign") in {"-", "－", "−"}) or bool(m_rat.group("op") and m_rat.group("cp"))
            val = _parse_float_str(m_rat.group("num"), neg)
            return "ratio", val, m_rat.group("unit")

    # 7. Explicit Currency value (with currency symbol or 万元/亿元/元/USD/RMB)
    m_cur = _CURRENCY_VAL_RE.match(s)
    if m_cur:
        pre = (m_cur.group("pre1") or m_cur.group("pre2") or "").strip()
        suf = (m_cur.group("suf1") or m_cur.group("suf2") or "").strip()
        # Bare M/B/K suffix only counts as currency when accompanied by an explicit currency prefix (e.g. $50M)
        if suf.upper() in {"M", "B", "K"} and not pre:
            suf = ""
        has_explicit_curr = bool(pre or suf)
        neg = (m_cur.group("sign") in {"-", "－", "−"}) or bool(
            (m_cur.group("op1") or m_cur.group("op2")) and m_cur.group("cp")
        )
        if has_explicit_curr:
            val = _parse_float_str(m_cur.group("num"), neg)
            unit = suf if suf else pre
            if pre and suf and pre != suf:
                unit = f"{pre}{suf}"
            return "currency", val, unit

    # 8. Structured Identifier (stock ticker, leading-zero code, contract/invoice code)
    if _EXPLICIT_ID_RE.match(s):
        return "identifier", s, None

    # 9. Bare numeric values — disambiguate via precomputed column/table semantic context
    m_num = _NUMERIC_VAL_RE.match(s)
    if m_num:
        neg = (m_num.group("sign") in {"-", "－", "−"}) or bool(m_num.group("op") and m_num.group("cp"))
        val = _parse_float_str(m_num.group("num"), neg)
        inline_unit = (m_num.group("unit") or "").strip() or None

        if inline_unit:
            return "numeric", val, inline_unit

        if hints.is_pct:
            return "percentage", val, hints.col_unit or "%"

        if hints.is_ratio:
            return "ratio", val, hints.col_unit

        if hints.is_currency or table_unit_is_currency:
            return "currency", val, hints.col_unit or table_unit

        if (m_num.group("op") and m_num.group("cp")) and (table_unit or "," in m_num.group("num") or "." in m_num.group("num")):
            return "currency", val, hints.col_unit or table_unit

        return "numeric", val, hints.col_unit

    # 10. Fallback text
    return "text", None, None


def _validate_table_bbox(bbox: Any) -> tuple[float, float, float, float] | None:
    """Validate a 4-number bounding box ``[tx0, ty0, tx1, ty1]`` with positive area."""
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return None
    vals: list[float] = []
    for v in bbox:
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            return None
        fv = float(v)
        if not math.isfinite(fv):
            return None
        vals.append(fv)
    tx0, ty0, tx1, ty1 = vals
    if tx1 <= tx0 or ty1 <= ty0:
        return None
    return tx0, ty0, tx1, ty1


def _visual_text_width(text: str) -> float:
    """Estimate single-line visual width of cell text (CJK/Fullwidth=2, ASCII=1)."""
    if not text:
        return 0.0
    best = 0.0
    for line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        s = line.strip()
        if not s:
            continue
        w = 0.0
        for ch in s:
            w += 2.0 if unicodedata.east_asian_width(ch) in ("W", "F") else 1.0
        if w > best:
            best = w
    return best


def _cell_line_count(text: str) -> int:
    """Count non-empty visual lines inside a cell (minimum 1)."""
    if not text:
        return 1
    lines = [ln for ln in text.replace("\r\n", "\n").replace("\r", "\n").split("\n") if ln.strip()]
    return max(1, min(12, len(lines)))


def _build_grid_edges(start: float, end: float, fracs: list[float]) -> list[float]:
    """Build strictly monotonic grid boundary coordinates within ``[start, end]``."""
    n = len(fracs)
    span = end - start
    raw: list[float] = [start]
    acc = 0.0
    for i in range(n - 1):
        acc += fracs[i]
        raw.append(start + acc * span)
    raw.append(end)

    # Preserve exact bounds containment even when start/end have >2 decimal places
    r_start = round(start, 2)
    e0 = r_start if (start <= r_start < end) else start
    r_end = round(end, 2)
    en = r_end if (e0 < r_end <= end) else end

    edges: list[float] = [e0]
    for i in range(1, n):
        cand = round(raw[i], 2)
        upper = min(raw[i + 1], en)
        if edges[-1] < cand < upper:
            edges.append(cand)
        elif edges[-1] < raw[i] < en:
            edges.append(raw[i])
        else:
            # Degenerate tiny-span fallback: subdivide remaining open interval evenly
            rem = n - i + 1
            edges.append(edges[-1] + (en - edges[-1]) / rem)
    edges.append(en)
    return edges


def project_cell_bboxes(
    table_bbox: Sequence[int | float] | None,
    grid_cells: list[dict[str, Any]],
    num_rows: int,
    num_cols: int,
    *,
    min_col_frac: float = 0.04,
    max_col_frac: float = 0.65,
) -> list[dict[str, Any]]:
    """Project deterministic, span-aware cell bounding boxes inside ``table_bbox``.

    Computes proportional column widths from each column's single-column cell visual text width
    (CJK/fullwidth=2, ASCII=1, clamped to ``[min_col_frac, max_col_frac]`` and normalized to
    ``tx1 - tx0``) and row heights from each row's line count (normalized to ``ty1 - ty0``).

    Cells that already carry a valid 4-number ``bbox`` are preserved untouched.
    All projected boxes satisfy ``tx0 <= cx0 < cx1 <= tx1`` and ``ty0 <= cy0 < cy1 <= ty1``,
    merged cells equal the exact union of their constituent grid slots, and distinct cells have
    zero interior overlap.
    """
    validated = _validate_table_bbox(table_bbox)
    if validated is None or not grid_cells or num_rows <= 0 or num_cols <= 0:
        return grid_cells

    tx0, ty0, tx1, ty1 = validated

    # 1. Column visual widths from single-col cells (fallback to split spanning cells / baseline)
    single_col_widths: list[list[float]] = [[] for _ in range(num_cols)]
    span_col_widths: list[list[float]] = [[] for _ in range(num_cols)]
    row_lines: list[int] = [1] * num_rows

    for cell in grid_cells:
        if not isinstance(cell, dict):
            continue
        r0 = max(0, min(num_rows - 1, int(cell.get("row_idx", 0))))
        c0 = max(0, min(num_cols - 1, int(cell.get("col_idx", 0))))
        rs = max(1, int(cell.get("row_span") or cell.get("rowspan") or 1))
        cs = max(1, int(cell.get("col_span") or cell.get("colspan") or 1))
        txt = str(cell.get("text") or "")

        vw = _visual_text_width(txt)
        if cs == 1:
            if vw > 0.0:
                single_col_widths[c0].append(min(80.0, vw))
        else:
            per_col = min(80.0, vw / cs) if vw > 0.0 else 0.0
            if per_col > 0.0:
                for cc in range(c0, min(num_cols, c0 + cs)):
                    span_col_widths[cc].append(per_col)

        if rs == 1:
            lc = _cell_line_count(txt)
            if lc > row_lines[r0]:
                row_lines[r0] = lc

    col_weights: list[float] = []
    for c in range(num_cols):
        if single_col_widths[c]:
            col_weights.append(max(single_col_widths[c]) + 2.0)
        elif span_col_widths[c]:
            col_weights.append(max(span_col_widths[c]) + 2.0)
        else:
            col_weights.append(4.0)

    if num_cols == 1:
        col_fracs = [1.0]
    else:
        total_cw = sum(col_weights) or float(num_cols)
        raw_cf = [w / total_cw for w in col_weights]
        eff_min = min(max(0.0, float(min_col_frac)), 0.5 / num_cols)
        eff_max = max(float(max_col_frac), 1.0 / num_cols)
        clamped_cf = [max(eff_min, min(eff_max, f)) for f in raw_cf]
        sum_cf = sum(clamped_cf) or 1.0
        col_fracs = [f / sum_cf for f in clamped_cf]

    total_rh = float(sum(row_lines)) or float(num_rows)
    row_fracs = [float(h) / total_rh for h in row_lines]

    col_x = _build_grid_edges(tx0, tx1, col_fracs)
    row_y = _build_grid_edges(ty0, ty1, row_fracs)

    for cell in grid_cells:
        if not isinstance(cell, dict):
            continue
        if _validate_table_bbox(cell.get("bbox")) is not None:
            continue
        r0 = max(0, min(num_rows - 1, int(cell.get("row_idx", 0))))
        c0 = max(0, min(num_cols - 1, int(cell.get("col_idx", 0))))
        rs = max(1, int(cell.get("row_span") or cell.get("rowspan") or 1))
        cs = max(1, int(cell.get("col_span") or cell.get("colspan") or 1))
        r1 = max(r0 + 1, min(num_rows, r0 + rs))
        c1 = max(c0 + 1, min(num_cols, c0 + cs))
        cell["bbox"] = [col_x[c0], row_y[r0], col_x[c1], row_y[r1]]
        cell["bbox_source"] = "projected_grid"

    return grid_cells


def _parse_single_table(
    table_html: str,
    *,
    table_idx: int,
    pre_unit: str | None = None,
    page_idx: int | None = None,
    bbox: Sequence[int | float] | None = None,
    existing_cell_bboxes: dict[tuple[int, int], tuple[list[float], str | None]] | None = None,
) -> dict[str, Any] | None:
    raw_rows, raw_caption = _parse_table_fast(table_html)
    if not raw_rows:
        return None

    num_rows = len(raw_rows)
    caption = _normalize_cell_text(raw_caption)

    # Step 1: Resolve 2D grid coordinates with safe span clamping & collision protection
    occupied: dict[tuple[int, int], int] = {}
    cells: list[dict[str, Any]] = []
    max_col = 0

    for r_idx, raw_row in enumerate(raw_rows):
        c_idx = 0
        for rc in raw_row.cells:
            while (r_idx, c_idx) in occupied:
                c_idx += 1
            r_span = max(1, min(rc.rowspan, num_rows - r_idx))
            c_span = max(1, min(rc.colspan, _MAX_COLSPAN))
            # Prevent horizontal overlap with previously placed rowspans on this row
            actual_c_span = 1
            while actual_c_span < c_span and (r_idx, c_idx + actual_c_span) not in occupied:
                actual_c_span += 1
            c_span = actual_c_span

            cell_id = len(cells)
            text = _normalize_cell_text(rc.raw_text)
            raw_indent = _measure_leading_indent(rc.raw_text, rc.style, rc.css_class)
            cell_obj: dict[str, Any] = {
                "row_idx": r_idx,
                "col_idx": c_idx,
                "row_span": r_span,
                "col_span": c_span,
                "text": text,
                "_tag": rc.tag,
                "_section": rc.section,
                "_raw_indent": raw_indent,
            }
            cells.append(cell_obj)

            for rr in range(r_idx, r_idx + r_span):
                for cc in range(c_idx, c_idx + c_span):
                    if (rr, cc) not in occupied:
                        occupied[(rr, cc)] = cell_id

            if c_idx + c_span > max_col:
                max_col = c_idx + c_span
            c_idx += c_span

    num_cols = max_col
    if num_cols == 0:
        return None

    grid: list[list[dict[str, Any] | None]] = [[None] * num_cols for _ in range(num_rows)]
    for (rr, cc), cid in occupied.items():
        if 0 <= rr < num_rows and 0 <= cc < num_cols:
            grid[rr][cc] = cells[cid]

    # Step 2: Column Header Detection & Per-Column Hierarchical Header Path
    header_row_indices, banner_rows, banner_unit = _detect_header_rows(raw_rows, cells, num_rows, num_cols)
    header_row_set = set(header_row_indices)

    table_unit = banner_unit or _extract_unit_from_label(caption) or pre_unit

    col_headers: list[dict[str, Any]] = []
    col_header_paths: list[list[str]] = []
    col_units: list[str | None] = []

    for c in range(num_cols):
        path: list[str] = []
        seen_ids: set[int] = set()
        for hr in header_row_indices:
            if hr in banner_rows:
                continue
            hcell = grid[hr][c]
            if hcell is None:
                continue
            cid = id(hcell)
            if cid in seen_ids:
                continue
            seen_ids.add(cid)
            htxt = hcell["text"].replace("\n", " ").strip()
            if htxt and (not path or path[-1] != htxt):
                path.append(htxt)
        # Extract most-specific unit from bottom-up along header path
        c_unit: str | None = None
        for seg in reversed(path):
            u = _extract_unit_from_label(seg)
            if u:
                c_unit = u
                break
        col_header_paths.append(path)
        col_units.append(c_unit)
        col_headers.append(
            {
                "col_idx": c,
                "path": path,
                "label": " / ".join(path) if path else f"col_{c}",
                "unit": c_unit,
            }
        )

    # Step 3: Row Header Columns & Row Hierarchy Detection
    row_header_cols, serial_cols = _detect_row_header_cols(grid, num_rows, num_cols, header_row_set, col_header_paths)
    row_header_col_set = set(row_header_cols)

    # Pre-group cells by anchor row for O(1) lookup (eliminates O(rows * cells) scan)
    cells_by_row: list[list[dict[str, Any]]] = [[] for _ in range(num_rows)]
    for cell in cells:
        cells_by_row[cell["row_idx"]].append(cell)

    # Hierarchy stack entries: (rank, raw_indent, is_section, label)
    stack: list[tuple[int, int, bool, str]] = []
    rows_meta: list[dict[str, Any]] = []

    for r in range(num_rows):
        if r in header_row_set:
            rows_meta.append(
                {
                    "row_idx": r,
                    "is_header": True,
                    "is_section_header": False,
                    "is_subtotal": False,
                    "is_total": False,
                    "indent_level": 0,
                    "row_header_path": [],
                }
            )
            continue

        row_anchor_cells = cells_by_row[r]
        non_empty_row = [c for c in row_anchor_cells if c["text"] and not _EMPTY_DASH_RE.match(c["text"])]

        # Extract label from row_header_cols (supporting grouped 2-col rowspans)
        label_parts: list[str] = []
        primary_cell: dict[str, Any] | None = None
        for rhc in row_header_cols:
            rh_cell = grid[r][rhc]
            if rh_cell is not None and rh_cell["text"]:
                t_clean = rh_cell["text"].replace("\n", " ").strip()
                if t_clean and (not label_parts or label_parts[-1] != t_clean):
                    label_parts.append(t_clean)
                primary_cell = rh_cell

        # Check non-row-header cells for emptiness (section header detection)
        value_cells_non_empty = [
            vc
            for cc in range(num_cols)
            if cc not in row_header_col_set
            and cc not in serial_cols
            and (vc := grid[r][cc]) is not None
            and vc["row_idx"] == r
            and vc["text"]
            and not _EMPTY_DASH_RE.match(vc["text"])
        ]

        full_width_merged = (
            len(non_empty_row) == 1
            and non_empty_row[0]["col_span"] == num_cols
            and num_cols >= 2
            and not _looks_like_data_number(non_empty_row[0]["text"])
        )

        primary_label = label_parts[-1] if label_parts else (non_empty_row[0]["text"] if full_width_merged else "")
        raw_indent = primary_cell["_raw_indent"] if primary_cell is not None else 0

        rank, is_breakdown, is_subtotal, is_total = _classify_row_prefix(primary_label)

        is_section_header = False
        if full_width_merged and not is_total and not is_subtotal:
            is_section_header = True
            rank = min(rank, 0)
        elif (
            primary_label
            and not value_cells_non_empty
            and not is_total
            and not is_subtotal
            and not is_breakdown
            and not _looks_like_data_number(primary_label)
            and (num_cols >= 2)
        ):
            is_section_header = True
            if rank >= 40:
                # Plain section title like "流动资产：" or "Current Assets:"
                rank = 0 if (primary_label.endswith(("：", ":")) or raw_indent == 0) else 15

        # Grouped 2-column row headers (e.g. Col 0 = "流动资产", Col 1 = "货币资金")
        if len(row_header_cols) >= 2 and len(label_parts) >= 2 and not is_section_header:
            row_path = list(label_parts)
            indent_level = max(0, len(row_path) - 1)
            if is_breakdown:
                indent_level += 1
        elif not primary_label:
            row_path = []
            indent_level = 0
        elif is_total and rank == 0:
            # Grand total resets stack to root
            stack.clear()
            row_path = [primary_label]
            indent_level = 0
        elif is_subtotal or is_total:
            # Subtotal or section total: attach to active section/parent container if appropriate
            if stack and any(entry[2] for entry in stack):
                # Pop non-section leaf items until nearest active section/major parent
                while stack and not stack[-1][2] and stack[-1][0] > 10:
                    stack.pop()
                # If this is a standalone "合计" / "Total" at root without a matching section name, check scope
                if stack and (
                    is_subtotal
                    or (
                        len(primary_label) > 2
                        and any(
                            primary_label.startswith(re.sub(r"^[一二三四五六七八九十]+[、.．]\s*", "", st[3]).rstrip("：:"))
                            for st in stack
                            if st[3]
                        )
                    )
                    or len(stack) == 1
                    and stack[0][2]
                ):
                    row_path = [st[3] for st in stack] + [primary_label]
                    indent_level = len(row_path) - 1
                    # A section-level "合计" closes that section; a "小计" keeps outer section open
                    if is_total and not is_subtotal:
                        stack.pop()
                else:
                    stack.clear()
                    row_path = [primary_label]
                    indent_level = 0
            else:
                stack.clear()
                row_path = [primary_label]
                indent_level = 0
        elif is_breakdown:
            # Breakdown item ("其中：", "减：", "加："):
            # Pop previous breakdown siblings at same/deeper indent, keep non-breakdown parent on stack
            while stack and stack[-1][0] >= 50 and stack[-1][1] >= raw_indent:
                stack.pop()
            stack.append((50, raw_indent, False, primary_label))
            row_path = [st[3] for st in stack]
            indent_level = len(row_path) - 1
        elif is_section_header:
            # Pop entries of equal or deeper rank (and deeper indent when same rank)
            while stack and (stack[-1][0] > rank or (stack[-1][0] == rank and stack[-1][1] >= raw_indent)):
                stack.pop()
            stack.append((rank, raw_indent, True, primary_label))
            row_path = [st[3] for st in stack]
            indent_level = len(row_path) - 1
        else:
            # Numbered or plain data row
            if rank < 40:
                # Explicitly numbered item (一、 / (一) / 1. / (1))
                while stack and (stack[-1][0] > rank or (stack[-1][0] == rank and stack[-1][1] >= raw_indent)):
                    stack.pop()
                stack.append((rank, raw_indent, rank <= 10, primary_label))
            else:
                # Plain unnumbered data item: respect active section/numbered parent + leading indent
                while stack and (stack[-1][0] > rank or (stack[-1][0] == rank and stack[-1][1] >= raw_indent)):
                    stack.pop()
                stack.append((rank, raw_indent, False, primary_label))
            row_path = [st[3] for st in stack]
            indent_level = len(row_path) - 1

        rows_meta.append(
            {
                "row_idx": r,
                "is_header": False,
                "is_section_header": is_section_header,
                "is_subtotal": is_subtotal,
                "is_total": is_total,
                "indent_level": indent_level,
                "row_header_path": row_path,
            }
        )

    # Step 4: Precompute per-column semantic hints ONCE, then classify every logical cell
    table_unit_is_currency = bool(table_unit is not None and _CURRENCY_COL_KW_RE.search(table_unit))
    col_hints: list[_ColSemanticHints] = []
    for c in range(num_cols):
        c_hdr_text = " ".join(col_header_paths[c])
        c_unit = col_units[c]
        col_hints.append(
            _ColSemanticHints(
                is_note=bool(_NOTE_COL_KW_RE.search(c_hdr_text)),
                is_unit=bool(_UNIT_COL_KW_RE.match(c_hdr_text.strip())),
                is_id=bool((c in serial_cols) or _ID_COL_KW_RE.search(c_hdr_text)),
                is_pct=bool(_PCT_COL_KW_RE.search(c_hdr_text) or c_unit == "%"),
                is_ratio=bool(_RATIO_COL_KW_RE.search(c_hdr_text)),
                is_currency=bool(_CURRENCY_COL_KW_RE.search(c_hdr_text)),
                col_unit=c_unit,
            )
        )
    fallback_hints = _ColSemanticHints(False, False, False, False, False, False, None)

    out_cells: list[dict[str, Any]] = []
    for cell in cells:
        r = cell["row_idx"]
        c = cell["col_idx"]
        txt = cell["text"]
        rm = rows_meta[r]
        c_path = col_header_paths[c] if c < num_cols else []

        if not txt:
            cell_type, parsed_val, unit = "empty", None, None
        elif rm["is_header"]:
            cell_type = "column_header"
            parsed_val = None
            unit = _extract_unit_from_label(txt)
        elif rm["is_section_header"]:
            cell_type, parsed_val, unit = "section_header", None, None
        elif c in row_header_col_set:
            if rm["is_total"] or rm["is_subtotal"]:
                cell_type, parsed_val, unit = "total_label", None, None
            else:
                cell_type, parsed_val, unit = "row_header", None, None
        else:
            cell_type, parsed_val, unit = _classify_data_cell(
                txt,
                hints=col_hints[c] if c < num_cols else fallback_hints,
                table_unit=table_unit,
                table_unit_is_currency=table_unit_is_currency,
            )

        out_cell: dict[str, Any] = {
            "row_idx": r,
            "col_idx": c,
            "row_span": cell["row_span"],
            "col_span": cell["col_span"],
            "text": txt,
            "cell_type": cell_type,
            "parsed_value": parsed_val,
            "unit": unit,
            "col_header_path": c_path,
            "row_header_path": rm["row_header_path"],
            "indent_level": rm["indent_level"],
            "is_header": rm["is_header"],
            "is_section_header": rm["is_section_header"],
            "is_subtotal": rm["is_subtotal"],
            "is_total": rm["is_total"],
        }
        if existing_cell_bboxes and (r, c) in existing_cell_bboxes:
            ex_bb, ex_src = existing_cell_bboxes[(r, c)]
            out_cell["bbox"] = list(ex_bb)
            if ex_src:
                out_cell["bbox_source"] = ex_src
        out_cells.append(out_cell)
        # Attach back to grid lookup for fast row_records construction
        cell["_out"] = out_cell

    # Project cell-level bboxes inside table_bbox for any cell lacking a native bbox
    if _validate_table_bbox(bbox) is not None:
        project_cell_bboxes(bbox, out_cells, num_rows, num_cols)

    # Build disambiguated column keys for row_records.fields
    col_keys: list[str] = []
    seen_key_counts: dict[str, int] = {}
    for ch in col_headers:
        base = ch["label"]
        cnt = seen_key_counts.get(base, 0)
        seen_key_counts[base] = cnt + 1
        col_keys.append(base if cnt == 0 else f"{base}#{ch['col_idx']}")

    # Step 5: Build compact row_records view for downstream RAG / analytics / audit SQL
    row_records: list[dict[str, Any]] = []
    for r in range(num_rows):
        rm = rows_meta[r]
        if rm["is_header"]:
            continue
        values: list[dict[str, Any]] = []
        fields: dict[str, dict[str, Any]] = {}
        seen_cell_ids: set[int] = set()
        for c in range(num_cols):
            if c in row_header_col_set:
                continue
            raw_c = grid[r][c]
            if raw_c is None:
                continue
            if id(raw_c) in seen_cell_ids:
                continue
            seen_cell_ids.add(id(raw_c))
            oc = raw_c["_out"]
            # Skip full-width section banner cell from values list
            if rm["is_section_header"] and oc["col_span"] == num_cols:
                continue
            ckey = col_keys[c]
            val_entry = {
                "col_idx": c,
                "col_header_path": col_header_paths[c],
                "col_key": ckey,
                "text": oc["text"],
                "cell_type": oc["cell_type"],
                "parsed_value": oc["parsed_value"],
                "unit": oc["unit"],
            }
            values.append(val_entry)
            fields[ckey] = {
                "text": oc["text"],
                "parsed_value": oc["parsed_value"],
                "cell_type": oc["cell_type"],
                "unit": oc["unit"],
            }

        row_path = rm["row_header_path"]
        row_records.append(
            {
                "row_idx": r,
                "row_header_path": row_path,
                "row_label": row_path[-1] if row_path else "",
                "indent_level": rm["indent_level"],
                "is_section_header": rm["is_section_header"],
                "is_subtotal": rm["is_subtotal"],
                "is_total": rm["is_total"],
                "values": values,
                "fields": fields,
            }
        )

    result: dict[str, Any] = {
        "table_idx": table_idx,
        "caption": caption,
        "table_unit": table_unit,
        "num_rows": num_rows,
        "num_cols": num_cols,
        "header_row_indices": header_row_indices,
        "row_header_cols": row_header_cols,
        "col_headers": col_headers,
        "rows": rows_meta,
        "cells": out_cells,
        "row_records": row_records,
    }
    if page_idx is not None:
        result["page_idx"] = page_idx
    if bbox is not None:
        result["bbox"] = list(bbox)
    return result


def parse_html_table_semantics(
    table_html: str,
    *,
    table_idx: int = 0,
    pre_unit: str | None = None,
    page_idx: int | None = None,
    table_bbox: Sequence[int | float] | None = None,
    bbox: Sequence[int | float] | None = None,
) -> dict[str, Any] | None:
    """Parse a single HTML ``<table>...</table>`` into structured hierarchy, semantics, and projected cell bboxes.

    When ``table_bbox`` (or ``bbox``) is a valid 4-number box ``[tx0, ty0, tx1, ty1]``, every cell in
    ``result["cells"]`` automatically receives a span-respecting ``bbox`` and ``"bbox_source": "projected_grid"``.
    """
    if not table_html or not isinstance(table_html, str):
        return None
    eff_bbox = table_bbox if table_bbox is not None else bbox
    return _parse_single_table(
        table_html,
        table_idx=table_idx,
        pre_unit=pre_unit,
        page_idx=page_idx,
        bbox=eff_bbox,
    )


def extract_structured_tables(
    md_content: str,
    *,
    page_idx: int | None = None,
    bbox: Sequence[int | float] | None = None,
    table_bbox: Sequence[int | float] | None = None,
) -> list[dict[str, Any]]:
    """Extract every HTML ``<table>...</table>`` block from Markdown/HTML into structured JSON.

    Crash-proof: malformed or truncated HTML tables are parsed leniently and never raise.
    """
    if not md_content or not isinstance(md_content, str):
        return []

    eff_bbox = bbox if bbox is not None else table_bbox
    tables: list[dict[str, Any]] = []
    for table_html, pre_unit in _iter_table_html_blocks(md_content):
        try:
            parsed = _parse_single_table(
                table_html,
                table_idx=len(tables),
                pre_unit=pre_unit,
                page_idx=page_idx,
                bbox=eff_bbox,
            )
            if parsed is not None:
                tables.append(parsed)
        except Exception:
            # Never crash document parsing on pathological HTML
            continue
    return tables


def _collect_existing_cell_bboxes(raw_cells: Any) -> dict[tuple[int, int], tuple[list[float], str | None]]:
    """Index any valid native cell bboxes already present on a table block."""
    out: dict[tuple[int, int], tuple[list[float], str | None]] = {}
    if not isinstance(raw_cells, list):
        return out
    for c in raw_cells:
        if not isinstance(c, dict):
            continue
        bb = _validate_table_bbox(c.get("bbox"))
        if bb is None:
            continue
        r = c.get("row_idx")
        col = c.get("col_idx")
        if isinstance(r, int) and isinstance(col, int):
            src = c.get("bbox_source")
            out[(r, col)] = (list(bb), str(src) if src else None)
    return out


def _compact_cells_for_content_list(cells: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Build compact cell entries (preserving span & bbox) suitable for ``content_list`` table items."""
    out: list[dict[str, Any]] = []
    for c in cells:
        entry: dict[str, Any] = {
            "row_idx": c["row_idx"],
            "col_idx": c["col_idx"],
            "row_span": c["row_span"],
            "col_span": c["col_span"],
            "text": c["text"],
            "is_header": c["is_header"],
        }
        if "bbox" in c and c["bbox"] is not None:
            entry["bbox"] = list(c["bbox"])
        if "bbox_source" in c and c["bbox_source"]:
            entry["bbox_source"] = c["bbox_source"]
        out.append(entry)
    return out


def extract_structured_tables_from_content_list(
    content_list: list[dict[str, Any]],
    *,
    attach_cells: bool = True,
) -> list[dict[str, Any]]:
    """Extract structured tables across a Uzhi-OCR / MinerU ``content_list``, preserving ``page_idx`` & ``bbox``.

    When ``attach_cells=True`` (default), also attaches cell-level ``cells`` (with projected or native
    ``bbox``) onto ``type == "table"`` items in ``content_list`` without overwriting existing native cell bboxes.
    """
    if not content_list:
        return []

    tables: list[dict[str, Any]] = []
    last_unit_hint: str | None = None
    last_unit_page: int | None = None

    for item in content_list:
        if not isinstance(item, dict):
            continue
        itype = str(item.get("type") or "").lower()
        p_idx = item.get("page_idx")
        p_idx_int = int(p_idx) if isinstance(p_idx, int) else None
        raw_bbox = item.get("bbox")
        bbox_list = list(raw_bbox) if isinstance(raw_bbox, (list, tuple)) else None

        if itype == "table":
            body = str(item.get("table_body") or item.get("text") or "")
            if "<table" in body.lower():
                hint = last_unit_hint if last_unit_page == p_idx_int else None
                existing_bboxes = _collect_existing_cell_bboxes(item.get("cells"))
                item_parsed: list[dict[str, Any]] = []
                for table_html, pre_unit in _iter_table_html_blocks(body):
                    try:
                        parsed = _parse_single_table(
                            table_html,
                            table_idx=len(tables),
                            pre_unit=pre_unit or hint,
                            page_idx=p_idx_int,
                            bbox=bbox_list,
                            existing_cell_bboxes=existing_bboxes or None,
                        )
                        if parsed is not None:
                            tables.append(parsed)
                            item_parsed.append(parsed)
                    except Exception:
                        continue
                if attach_cells and len(item_parsed) == 1 and item_parsed[0].get("cells"):
                    # Preserve existing native cell bboxes; fill/attach compact cell list with bboxes
                    if not existing_bboxes or len(existing_bboxes) < len(item_parsed[0]["cells"]):
                        item["cells"] = _compact_cells_for_content_list(item_parsed[0]["cells"])
            last_unit_hint = None
        else:
            txt = str(item.get("text") or "")
            if "<table" in txt.lower():
                for table_html, pre_unit in _iter_table_html_blocks(txt):
                    try:
                        parsed = _parse_single_table(
                            table_html,
                            table_idx=len(tables),
                            pre_unit=pre_unit,
                            page_idx=p_idx_int,
                            bbox=bbox_list,
                        )
                        if parsed is not None:
                            tables.append(parsed)
                    except Exception:
                        continue
            # Remember unit hint from immediately preceding text/caption block on the same page
            if txt:
                tail = txt.strip().splitlines()[-1] if txt.strip() else ""
                m_u = _PRE_TABLE_UNIT_RE.search(tail)
                if m_u:
                    last_unit_hint = (m_u.group(1) or m_u.group(2) or "").strip() or None
                    last_unit_page = p_idx_int
                else:
                    last_unit_hint = None

    return tables


# =============================================================================
# Deterministic Cross-Page Continued Table Merger (100% Content-Agnostic)
# =============================================================================


class _CrossPageHTMLTableParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.rows: list[list[dict[str, Any]]] = []
        self._cur_row: list[dict[str, Any]] | None = None
        self._cur_cell: dict[str, Any] | None = None
        self._buf: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t == "tr":
            self._cur_row = []
        elif t in ("td", "th") and self._cur_row is not None:
            ad = {k.lower(): (v or "") for k, v in attrs}
            rs = max(1, int(ad.get("rowspan", "1") or "1")) if str(ad.get("rowspan", "1")).isdigit() else 1
            cs = max(1, int(ad.get("colspan", "1") or "1")) if str(ad.get("colspan", "1")).isdigit() else 1
            self._cur_cell = {"rowspan": min(rs, _MAX_ROWSPAN), "colspan": min(cs, _MAX_COLSPAN), "is_header": t == "th"}
            self._buf = []

    def handle_data(self, data: str) -> None:
        if self._cur_cell is not None:
            self._buf.append(data)

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in ("td", "th") and self._cur_cell is not None and self._cur_row is not None:
            self._cur_cell["text"] = " ".join("".join(self._buf).split())
            self._cur_row.append(self._cur_cell)
            self._cur_cell = None
            self._buf = []
        elif t == "tr" and self._cur_row is not None:
            if self._cur_row:
                self.rows.append(self._cur_row)
            self._cur_row = None


def _compute_cross_page_logical_cols(rows: list[list[dict[str, Any]]]) -> int:
    if not rows:
        return 0
    occupied: set[tuple[int, int]] = set()
    max_col = 0
    for r_idx, row in enumerate(rows):
        c_idx = 0
        for cell in row:
            while (r_idx, c_idx) in occupied:
                c_idx += 1
            rs = max(1, int(cell.get("rowspan", 1)))
            cs = max(1, int(cell.get("colspan", 1)))
            for dr in range(rs):
                for dc in range(cs):
                    occupied.add((r_idx + dr, c_idx + dc))
            c_idx += cs
            if c_idx > max_col:
                max_col = c_idx
    return max_col


def _cross_page_row_similarity(row_a: list[dict[str, Any]], row_b: list[dict[str, Any]]) -> float:
    sig_a = " | ".join(re.sub(r"\s+", " ", str(c.get("text") or "")).strip().lower() for c in row_a)
    sig_b = " | ".join(re.sub(r"\s+", " ", str(c.get("text") or "")).strip().lower() for c in row_b)
    if not sig_a and not sig_b:
        return 0.0
    if sig_a == sig_b:
        return 1.0
    return float(difflib.SequenceMatcher(None, sig_a, sig_b).ratio())


def _render_cross_page_html(rows: list[list[dict[str, Any]]]) -> str:
    tr_parts: list[str] = []
    for row in rows:
        cell_parts: list[str] = []
        for cell in row:
            tag = "th" if cell.get("is_header") else "td"
            attrs: list[str] = []
            rs = int(cell.get("rowspan", 1))
            cs = int(cell.get("colspan", 1))
            if rs > 1:
                attrs.append(f'rowspan="{rs}"')
            if cs > 1:
                attrs.append(f'colspan="{cs}"')
            attr_s = (" " + " ".join(attrs)) if attrs else ""
            txt = _html.escape(str(cell.get("text") or ""))
            cell_parts.append(f"<{tag}{attr_s}>{txt}</{tag}>")
        tr_parts.append(f"<tr>{''.join(cell_parts)}</tr>")
    return f"<table>{''.join(tr_parts)}</table>"


def _normalize_cross_page_records(pages_tables: Sequence[Any]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if not pages_tables:
        return records
    if isinstance(pages_tables[0], (list, tuple)):
        for p_idx, page_items in enumerate(pages_tables, start=1):
            n_items = len(page_items)
            for t_idx, item in enumerate(page_items):
                if isinstance(item, str):
                    rec: dict[str, Any] = {"page": p_idx, "html": item, "table_index": t_idx}
                elif isinstance(item, dict):
                    rec = dict(item)
                    rec.setdefault("page", p_idx)
                    rec.setdefault("table_index", t_idx)
                else:
                    continue
                rec.setdefault("_page_table_count", n_items)
                records.append(rec)
    else:
        by_page: dict[int, list[dict[str, Any]]] = {}
        for item in pages_tables:
            if not isinstance(item, dict):
                continue
            rec = dict(item)
            pg = int(rec.get("page", 1))
            rec["page"] = pg
            by_page.setdefault(pg, []).append(rec)
        for pg in sorted(by_page.keys()):
            p_recs = by_page[pg]
            for t_idx, rec in enumerate(p_recs):
                rec.setdefault("table_index", t_idx)
                rec["_page_table_count"] = len(p_recs)
                records.append(rec)
    records.sort(key=lambda r: (int(r.get("page", 1)), int(r.get("table_index", 0))))
    return records


def merge_cross_page_tables(
    pages_tables: Sequence[Any],
    *,
    header_similarity_threshold: float = 0.85,
    bottom_y_threshold: float = 0.70,
    top_y_threshold: float = 0.30,
    max_repeated_header_rows: int = 3,
) -> list[dict[str, Any]]:
    """Deterministically merge cross-page continued HTML tables with full provenance tracking."""
    records = _normalize_cross_page_records(pages_tables)
    if not records:
        return []

    def _is_bottom(rec: dict[str, Any]) -> bool:
        if rec.get("has_trailing_blocks") is True:
            return False
        if "is_bottom" in rec and rec["is_bottom"] is not None:
            return bool(rec["is_bottom"])
        bbox = rec.get("bbox")
        if isinstance(bbox, (list, tuple)) and len(bbox) == 4 and float(bbox[3]) <= 1.05:
            return float(bbox[3]) >= bottom_y_threshold
        return int(rec.get("table_index", 0)) == int(rec.get("_page_table_count", 1)) - 1

    def _is_top(rec: dict[str, Any]) -> bool:
        if rec.get("has_leading_blocks") is True:
            return False
        if "is_top" in rec and rec["is_top"] is not None:
            return bool(rec["is_top"])
        bbox = rec.get("bbox")
        if isinstance(bbox, (list, tuple)) and len(bbox) == 4 and float(bbox[1]) <= 1.05:
            return float(bbox[1]) <= top_y_threshold
        return int(rec.get("table_index", 0)) == 0

    parsed_entries: list[dict[str, Any]] = []
    for rec in records:
        html_str = str(rec.get("html") or "")
        p = _CrossPageHTMLTableParser()
        p.feed(html_str)
        parsed_entries.append(
            {"rec": rec, "html": html_str, "rows": p.rows, "num_cols": _compute_cross_page_logical_cols(p.rows)}
        )

    merged_out: list[dict[str, Any]] = []
    idx = 0
    while idx < len(parsed_entries):
        cur = parsed_entries[idx]
        cur_rec = cur["rec"]
        cur_rows = [list(r) for r in cur["rows"]]
        cur_cols = cur["num_cols"]
        pages = [int(cur_rec["page"])]
        dedup_total = 0
        provenance: list[dict[str, Any]] = [
            {
                "page": int(cur_rec["page"]),
                "table_index": int(cur_rec.get("table_index", 0)),
                "bbox": cur_rec.get("bbox"),
                "row_range": [0, len(cur_rows)],
                "header_deduplicated_rows": 0,
                "header_similarity": None,
            }
        ]

        head_cnt = 0
        for r in cur_rows[:max_repeated_header_rows]:
            if r and all(bool(c.get("is_header")) for c in r):
                head_cnt += 1
            else:
                break
        if head_cnt == 0 and cur_rows:
            head_cnt = 1
        anchor_headers = cur_rows[:head_cnt]

        last_rec = cur_rec
        nxt_idx = idx + 1
        while nxt_idx < len(parsed_entries):
            nxt = parsed_entries[nxt_idx]
            nxt_rec = nxt["rec"]
            nxt_rows = nxt["rows"]
            if not (
                int(nxt_rec["page"]) == int(last_rec["page"]) + 1
                and cur_cols >= 2
                and nxt["num_cols"] == cur_cols
                and _is_bottom(last_rec)
                and _is_top(nxt_rec)
                and cur_rows
                and nxt_rows
            ):
                break

            drop_k = 0
            best_sim = 0.0
            if anchor_headers:
                k_max = min(len(anchor_headers), len(nxt_rows))
                matched: list[float] = []
                for k in range(k_max):
                    sim = _cross_page_row_similarity(anchor_headers[k], nxt_rows[k])
                    if sim >= header_similarity_threshold:
                        matched.append(sim)
                    else:
                        break
                if matched:
                    drop_k = len(matched)
                    best_sim = sum(matched) / float(len(matched))
                else:
                    best_sim = _cross_page_row_similarity(anchor_headers[0], nxt_rows[0])

            row_start = len(cur_rows)
            cur_rows.extend(list(r) for r in nxt_rows[drop_k:])
            row_end = len(cur_rows)
            dedup_total += drop_k
            pages.append(int(nxt_rec["page"]))
            provenance.append(
                {
                    "page": int(nxt_rec["page"]),
                    "table_index": int(nxt_rec.get("table_index", 0)),
                    "bbox": nxt_rec.get("bbox"),
                    "row_range": [row_start, row_end],
                    "header_deduplicated_rows": drop_k,
                    "header_similarity": round(best_sim, 4),
                }
            )
            last_rec = nxt_rec
            nxt_idx += 1

        is_merged = len(pages) > 1
        merged_out.append(
            {
                "html": _render_cross_page_html(cur_rows) if is_merged else cur["html"],
                "pages": pages,
                "merged": is_merged,
                "num_cols": cur_cols,
                "num_rows": len(cur_rows),
                "deduplicated_header_rows": dedup_total,
                "provenance": provenance,
            }
        )
        idx = nxt_idx

    return merged_out
