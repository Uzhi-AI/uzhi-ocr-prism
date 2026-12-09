"""Lossless and lenient OTSL (Optimized Table Structure Language) <-> HTML table converter.

Supports:
1. Deterministic OTSL -> HTML conversion preserving `rowspan`, `colspan`, `<th>`, and `<td>`.
2. Resilient lenient conversion for truncated or mildly irregular long financial/newspaper tables,
   with degenerate row/column caps (300x64) to prevent pathological HTML explosion.
"""

from __future__ import annotations

import re
from html import escape, unescape
from html.parser import HTMLParser

_OTSL_TOKEN_RE = re.compile(r"(<fcel>|<ecel>|<lcel>|<ucel>|<xcel>|<ched>|<nl>)")
_CELL_TOKENS = frozenset({"<fcel>", "<ecel>", "<lcel>", "<ucel>", "<xcel>", "<ched>"})


def _parse_span(raw: str | None) -> int:
    if raw and raw.strip().isdigit():
        return max(1, min(200, int(raw.strip())))
    return 1


class _HTMLGridExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.cells: list[tuple[int, int, int, int, str, bool]] = []
        self.occupied: set[tuple[int, int]] = set()
        self.in_table = False
        self.in_head = False
        self.in_row = False
        self.row = -1
        self.active: tuple[int, int, int, int, bool, list[str]] | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        if tag == "table":
            self.in_table = True
        elif not self.in_table:
            return
        elif tag == "thead":
            self.in_head = True
        elif tag == "tr":
            self.in_row = True
            self.row += 1
        elif tag in ("td", "th") and self.in_row:
            attr_map = dict(attrs)
            rowspan = _parse_span(attr_map.get("rowspan"))
            colspan = _parse_span(attr_map.get("colspan"))
            col = 0
            while (self.row, col) in self.occupied:
                col += 1
            for r in range(self.row, self.row + rowspan):
                for c in range(col, col + colspan):
                    self.occupied.add((r, c))
            is_header = self.in_head or tag == "th"
            self.active = (self.row, col, rowspan, colspan, is_header, [])
        elif tag in ("br", "p", "div") and self.active is not None:
            self.active[5].append(" ")

    def handle_data(self, data: str) -> None:
        if self.active is not None:
            self.active[5].append(data)

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag == "table":
            self.in_table = False
        elif tag == "thead":
            self.in_head = False
        elif tag == "tr":
            self.in_row = False
        elif tag in ("td", "th") and self.active is not None:
            r, c, rs, cs, is_header, buf = self.active
            text = " ".join("".join(buf).split())
            self.cells.append((r, c, rs, cs, text, is_header))
            self.active = None


def html_to_otsl(html: str, *, preserve_header_tags: bool = True) -> str:
    """Encode an HTML table into compact OTSL tokens."""
    parser = _HTMLGridExtractor()
    parser.feed(html or "")
    parser.close()
    if not parser.cells:
        raise ValueError("No valid table cells found in HTML")

    n_rows = max(r + rs for r, _, rs, _, _, _ in parser.cells)
    n_cols = max(c + cs for _, c, _, cs, _, _ in parser.cells)
    tokens = [["<ecel>" for _ in range(n_cols)] for _ in range(n_rows)]
    texts = [["" for _ in range(n_cols)] for _ in range(n_rows)]

    for r, c, rs, cs, text, is_header in parser.cells:
        for dr in range(rs):
            for dc in range(cs):
                rr, cc = r + dr, c + dc
                if dr == 0 and dc == 0:
                    tokens[rr][cc] = "<ched>" if (is_header and preserve_header_tags) else ("<fcel>" if text else "<ecel>")
                    texts[rr][cc] = text
                elif dr == 0 and dc > 0:
                    tokens[rr][cc] = "<lcel>"
                elif dr > 0 and dc == 0:
                    tokens[rr][cc] = "<ucel>"
                else:
                    tokens[rr][cc] = "<xcel>"

    out: list[str] = []
    for r in range(n_rows):
        for c in range(n_cols):
            tok = tokens[r][c]
            out.append(tok)
            if tok in ("<fcel>", "<ched>") and texts[r][c]:
                out.append(texts[r][c])
        out.append("<nl>")
    return "".join(out)


def _tokenize_otsl(otsl: str) -> list[list[tuple[str, str]]]:
    stripped = (otsl or "").strip()
    if not stripped:
        raise ValueError("Empty OTSL sequence")
    parts = _OTSL_TOKEN_RE.split(stripped)
    rows: list[list[tuple[str, str]]] = []
    current_row: list[tuple[str, str]] = []
    idx = 0
    while idx < len(parts):
        chunk = parts[idx]
        idx += 1
        if not chunk:
            continue
        if chunk == "<nl>":
            if current_row:
                rows.append(current_row)
                current_row = []
        elif chunk in _CELL_TOKENS:
            val = ""
            if idx < len(parts) and parts[idx] not in _CELL_TOKENS and parts[idx] != "<nl>":
                val = " ".join(unescape(parts[idx]).split())
                idx += 1
            current_row.append((chunk, val))
        elif chunk.strip():
            raise ValueError(f"Unbound text in OTSL sequence: {chunk[:32]!r}")
    if current_row:
        rows.append(current_row)
    if not rows:
        raise ValueError("OTSL sequence contains no rows")
    return rows


def validate_otsl(otsl: str) -> tuple[bool, str]:
    """Validate rectangular grid and merge-token invariants for an OTSL sequence."""
    try:
        rows = _tokenize_otsl(otsl)
    except ValueError as exc:
        return False, str(exc)

    width = len(rows[0])
    if width == 0:
        return False, "empty row"
    for r_idx, row in enumerate(rows):
        if len(row) != width:
            return False, f"row {r_idx} width {len(row)} != {width}"
        for c_idx, (tok, _) in enumerate(row):
            if tok == "<lcel>" and c_idx == 0:
                return False, f"row {r_idx} col 0 cannot be <lcel>"
            if tok == "<ucel>" and r_idx == 0:
                return False, f"row 0 col {c_idx} cannot be <ucel>"
            if tok == "<xcel>" and (r_idx == 0 or c_idx == 0):
                return False, f"boundary ({r_idx},{c_idx}) cannot be <xcel>"
    return True, "ok"


def _rows_to_html(rows: list[list[tuple[str, str]]]) -> str:
    n_rows = len(rows)
    n_cols = len(rows[0])
    visited = [[False for _ in range(n_cols)] for _ in range(n_rows)]
    html_rows: list[str] = []

    for r in range(n_rows):
        cells_html: list[str] = []
        for c in range(n_cols):
            if visited[r][c]:
                continue
            tok, val = rows[r][c]
            if tok in ("<lcel>", "<ucel>", "<xcel>"):
                visited[r][c] = True
                continue
            colspan = 1
            while c + colspan < n_cols and rows[r][c + colspan][0] == "<lcel>":
                colspan += 1
            rowspan = 1
            while r + rowspan < n_rows and rows[r + rowspan][c][0] == "<ucel>":
                if colspan > 1 and not all(rows[r + rowspan][c + dc][0] == "<xcel>" for dc in range(1, colspan)):
                    break
                rowspan += 1
            for dr in range(rowspan):
                for dc in range(colspan):
                    visited[r + dr][c + dc] = True
            tag = "th" if tok == "<ched>" else "td"
            attrs = ""
            if rowspan > 1:
                attrs += f' rowspan="{rowspan}"'
            if colspan > 1:
                attrs += f' colspan="{colspan}"'
            cells_html.append(f"<{tag}{attrs}>{escape(val)}</{tag}>")
        html_rows.append("<tr>" + "".join(cells_html) + "</tr>")
    return "<table>" + "".join(html_rows) + "</table>"


def otsl_to_html(otsl: str) -> str:
    """Strictly convert a valid OTSL sequence to standard HTML table markup."""
    ok, reason = validate_otsl(otsl)
    if not ok:
        raise ValueError(f"Invalid OTSL sequence: {reason}")
    return _rows_to_html(_tokenize_otsl(otsl))


def otsl_to_html_lenient(otsl: str) -> str:
    """Lenient OTSL -> HTML converter resilient to truncated rows and minor width drift."""
    s = (otsl or "").strip()
    m = _OTSL_TOKEN_RE.search(s)
    if not m:
        raise ValueError("OTSL sequence contains no structure tokens")
    s = re.sub(r"<[a-zA-Z0-9_]*$", "", s[m.start() :]).strip()
    rows = _tokenize_otsl(s)
    if len(rows) > 300:
        rows = rows[:300]
    row_lens = sorted(len(r) for r in rows if r)
    if not row_lens:
        raise ValueError("Empty OTSL table")
    med_cols = row_lens[len(row_lens) // 2]
    max_cols = min(max(row_lens), max(med_cols * 2, 32), 64)
    if max_cols <= 0:
        raise ValueError("Empty OTSL table")
    fixed_rows: list[list[tuple[str, str]]] = []
    for r_idx, row in enumerate(rows):
        padded = list(row[:max_cols])
        if len(padded) < max_cols:
            padded.extend([("<ecel>", "")] * (max_cols - len(padded)))
        cleaned_row: list[tuple[str, str]] = []
        for c_idx, (tok, val) in enumerate(padded):
            if tok == "<lcel>" and c_idx == 0:
                tok = "<ecel>"
            elif tok == "<ucel>" and r_idx == 0:
                tok = "<ecel>"
            elif tok == "<xcel>" and (r_idx == 0 or c_idx == 0):
                tok = "<ecel>"
            cleaned_row.append((tok, val))
        fixed_rows.append(cleaned_row)
    return _rows_to_html(fixed_rows)
