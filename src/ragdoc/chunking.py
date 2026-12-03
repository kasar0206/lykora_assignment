"""Structure-aware chunking for reStructuredText (Python docs) and Markdown (Pydantic, FastAPI).

Reference documentation is not prose, so the splitter works on document structure first and
on size only second:

* Function / class / attribute entries (`.. method::` and friends) are one chunk each, with the
  signature on top, and the entry's "Changed in version" notes stay inside it. An entry larger
  than `max_chars` is split at paragraph boundaries and the signature is repeated on every part.
* Tables (rst grid tables, rst simple tables, Markdown tables) become their own chunks. The header
  row and the paragraph introducing the table are repeated on every part, rows are never cut, and
  each row can also be indexed on its own (a "row view") while still pointing at its table chunk.
* Everything else is split by heading section. Code and literal blocks are never cut in the middle.

Every chunk carries the metadata needed to cite it: document, section, anchor, url and version notes.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from .config import ChunkingConfig, CorpusSet
from .textnorm import slugify

SENTINEL = "\u0001"  # stands in for blank lines inside code so paragraph splitting cannot cut a code block

ENTRY_RE = re.compile(
    r"^(?P<indent> *)\.\. (?P<dtype>method|classmethod|staticmethod|function|class|decorator|"
    r"decoratormethod|exception|attribute|data|const|property)::\s*(?P<sig>.*?)\s*$"
)
DIRECTIVE_RE = re.compile(r"^(?P<indent> *)\.\. (?P<name>[\w:-]+)::\s*(?P<arg>.*?)\s*$")
LABEL_RE = re.compile(r"^\.\. _(?P<label>[^:`]+):\s*$")
FOOTNOTE_DEF_RE = re.compile(r"^(?P<indent> *)\.\. \[(?P<n>\d+|#)\]\s*(?P<rest>.*)$")
UNDERLINE_RE = re.compile(r"^([=\-~^\"'`#*+<>.:_])\1{2,}\s*$")
GRID_BORDER_RE = re.compile(r"^\s*\+[-=+]+\+\s*$")
SIMPLE_BORDER_RE = re.compile(r"^\s*=+(?:\s+=+)+\s*$")
OPTION_RE = re.compile(r"^\s*:[\w-]+:(\s.*)?$")
VERSION_RE = re.compile(
    r"^\s*\.\. (?P<type>versionchanged|versionadded|versionremoved|deprecated-removed|deprecated)::\s*"
    r"(?P<version>[\d.]+)?(?:\s+(?P<version2>[\d.]+))?\s*$"
)
ROLE_RE = re.compile(r":(?:[\w+.-]+:)+`([^`]+)`")
FENCE_RE = re.compile(r"^\s*(```|~~~)")
MD_HEADING_RE = re.compile(r"^(?P<hashes>#{1,6})\s+(?P<title>.*?)\s*$")
MD_ANCHOR_RE = re.compile(r"\s*\{\s*#(?P<anchor>[\w.-]+)\s*\}\s*$")
MD_TAG_RE = re.compile(r"</?(?:abbr|dfn|br|span|a|code|div|img|sup|sub|b|i|em|strong|kbd)\b[^>]*>")

DIRECTIVE_LABELS = {
    "versionchanged": "Changed in version {arg}:",
    "versionadded": "New in version {arg}:",
    "versionremoved": "Removed in version {arg}:",
    "deprecated": "Deprecated since version {arg}:",
    "deprecated-removed": "Deprecated since version {arg}:",
    "note": "Note:",
    "warning": "Warning:",
    "tip": "Tip:",
    "important": "Important:",
    "caution": "Caution:",
    "attention": "Attention:",
    "seealso": "See also:",
    "impl-detail": "CPython implementation detail:",
    "availability": "Availability: {arg}",
}
LITERAL_DIRECTIVES = {"code-block", "sourcecode", "doctest", "testcode", "testoutput", "code"}


@dataclass
class Chunk:
    chunk_id: str
    doc: str
    doc_set: str
    version: str
    section: str
    anchor: str
    url: str
    kind: str  # prose | function | class | attribute | table
    text: str
    version_notes: list[dict[str, str]] = field(default_factory=list)
    start_line: int = 0
    end_line: int = 0
    views: list[str] = field(default_factory=list)  # extra search texts (table rows) pointing at this chunk
    doc_title: str = ""


@dataclass
class TableData:
    header: list[str] | None
    rows: list[list[str]]


@dataclass
class _Piece:
    """A raw slice of a document before cleaning: prose lines, an entry, or a table."""

    kind: str  # prose | entry | table
    lines: list[str]
    start: int
    section_path: list[str]
    anchor: str
    sigs: list[str] = field(default_factory=list)
    dtype: str = ""
    table: TableData | None = None
    intro: str = ""


# --------------------------------------------------------------------------------------
# inline cleaning
# --------------------------------------------------------------------------------------
def _resolve_role(match: re.Match[str]) -> str:
    target = match.group(1)
    explicit = re.match(r"^(.*?)\s*<[^>]+>$", target, flags=re.DOTALL)
    if explicit and explicit.group(1):
        return explicit.group(1).strip()
    target = target.lstrip("!")
    if target.startswith("~"):
        return target[1:].lstrip(".").split(".")[-1]
    return target.lstrip(".")


def clean_inline(text: str) -> str:
    """Resolve rst roles and strip emphasis, leaving inline code in single backticks."""
    text = ROLE_RE.sub(_resolve_role, text)
    text = re.sub(r"``([^`]+)``", r"`\1`", text)
    text = re.sub(r"\[(\d+|#)\]_", r"[\1]", text)
    text = text.replace("\\ ", "")
    text = re.sub(r"\\(?=[()])", "", text)
    parts = re.split(r"(`[^`]*`)", text)
    for i in range(0, len(parts), 2):
        part = re.sub(r"\*\*([^*\n]+)\*\*", r"\1", parts[i])
        part = re.sub(r"(?<![\w*])\*([^*\s][^*\n]*?)(?<!\s)\*(?![\w*])", r"\1", part)
        parts[i] = part
    return "".join(parts)


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip(" "))


# --------------------------------------------------------------------------------------
# tables
# --------------------------------------------------------------------------------------
def _clean_cell(lines: list[str]) -> str:
    return clean_inline(re.sub(r"\s+", " ", " ".join(x.strip() for x in lines if x.strip())).strip())


def parse_grid_table(block: list[str]) -> TableData:
    bounds = [m.start() for m in re.finditer(r"\+", block[0])]
    ncol = len(bounds) - 1
    header_rows: list[list[str]] = []
    body_rows: list[list[str]] = []
    cells: list[list[str]] = [[] for _ in range(ncol)]
    has = False
    seen_header_border = False
    for line in block:
        if GRID_BORDER_RE.match(line):
            if has:
                row = [_clean_cell(c) for c in cells]
                (body_rows if seen_header_border else header_rows).append(row)
            if "=" in line:
                seen_header_border = True
                body_rows, header_rows = [], header_rows + body_rows
            cells, has = [[] for _ in range(ncol)], False
            continue
        for c in range(ncol):
            piece = line[bounds[c] + 1 : bounds[c + 1]].strip().lstrip("|").strip()
            if piece:
                cells[c].append(piece)
                has = True
    if seen_header_border:
        header = header_rows[-1] if header_rows else None
        return TableData(header, body_rows)
    return TableData(None, header_rows + body_rows)


def parse_simple_table(block: list[str]) -> TableData | None:
    borders = [i for i, line in enumerate(block) if SIMPLE_BORDER_RE.match(line)]
    if len(borders) < 2:
        return None
    runs = [(m.start(), m.end()) for m in re.finditer(r"=+", block[borders[0]])]
    starts = [s for s, _ in runs]

    def split(line: str) -> list[str]:
        out = []
        for c, s in enumerate(starts):
            end = starts[c + 1] if c + 1 < len(starts) else len(line)
            out.append(line[s:end].strip())
        return out

    def rows_between(lo: int, hi: int) -> list[list[str]]:
        rows: list[list[str]] = []
        for line in block[lo + 1 : hi]:
            cells = split(line)
            if rows and not cells[0]:  # continuation line of the previous row
                for c, text in enumerate(cells):
                    if text:
                        rows[-1][c] = (rows[-1][c] + " " + text).strip()
            else:
                rows.append(cells)
        return [[clean_inline(c) for c in r] for r in rows]

    if len(borders) >= 3:
        header_rows = rows_between(borders[0], borders[1])
        return TableData(header_rows[0] if header_rows else None, rows_between(borders[1], borders[2]))
    return TableData(None, rows_between(borders[0], borders[1]))


def parse_markdown_table(block: list[str]) -> TableData:
    def cells(line: str) -> list[str]:
        inner = line.strip().strip("|")
        return [c.strip() for c in re.split(r"(?<!\\)\|", inner)]

    rows = [cells(x) for x in block]
    sep = next((i for i, r in enumerate(rows) if all(re.fullmatch(r":?-{2,}:?", c) or not c for c in r)), None)
    if sep is None:
        return TableData(None, rows)
    header = rows[sep - 1] if sep >= 1 else None
    return TableData(header, rows[sep + 1 :])


def extract_rst_tables(lines: list[str], base: int) -> list[tuple[str, list[str], int, TableData | None]]:
    """Split lines into ('text', lines, start, None) and ('table', raw, start, TableData) runs."""
    out: list[tuple[str, list[str], int, TableData | None]] = []
    text: list[str] = []
    text_start = 0
    i = 0
    while i < len(lines):
        line = lines[i]
        table: TableData | None = None
        j = i
        if GRID_BORDER_RE.match(line):
            while j < len(lines) and lines[j].strip().startswith(("+", "|")):
                j += 1
            table = parse_grid_table(lines[i:j])
        elif SIMPLE_BORDER_RE.match(line):
            while j < len(lines) and lines[j].strip():
                j += 1
            table = parse_simple_table(lines[i:j])
        if table is not None and table.rows:
            if text:
                out.append(("text", text, base + text_start, None))
                text = []
            out.append(("table", lines[i:j], base + i, table))
            i = j
            text_start = i
            continue
        if not text:
            text_start = i
        text.append(line)
        i += 1
    if text:
        out.append(("text", text, base + text_start, None))
    return out


# --------------------------------------------------------------------------------------
# reStructuredText -> clean text
# --------------------------------------------------------------------------------------
def clean_rst(lines: list[str]) -> str:
    """Convert a slice of an rst document to readable plain text (code blocks kept intact)."""
    nonblank = [x for x in lines if x.strip()]
    if not nonblank:
        return ""
    base = min(_indent(x) for x in nonblank)
    lines = [x[base:] if x.strip() else "" for x in lines]
    out: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        if not stripped:
            out.append("")
            i += 1
            continue
        if LABEL_RE.match(stripped):
            i += 1
            continue
        fn = FOOTNOTE_DEF_RE.match(line)
        if fn:
            out.append(clean_inline(f"[{fn.group('n')}] {fn.group('rest')}".strip()))
            i += 1
            continue
        d = DIRECTIVE_RE.match(line)
        if d:
            name, arg = d.group("name"), d.group("arg")
            own = _indent(line)
            if name in LITERAL_DIRECTIVES:
                i += 1
                while i < len(lines) and (OPTION_RE.match(lines[i]) and lines[i].strip()):
                    i += 1
                i = _take_literal(lines, i, own, out)
                continue
            label = DIRECTIVE_LABELS.get(name)
            if label is not None:
                text = label.format(arg=arg).strip()
                out.append(clean_inline(text))
            elif name == "rubric" and arg:
                out.append(clean_inline(arg))
            i += 1
            continue
        if stripped.startswith(".. "):  # comment or unknown construct
            i += 1
            continue
        if stripped.startswith(">>>"):
            j = i
            block: list[str] = []
            while j < len(lines) and lines[j].strip():
                block.append(lines[j])
                j += 1
            out.extend(block)
            i = j
            continue
        if stripped.endswith("::"):
            own = _indent(line)
            text = stripped[:-2].rstrip()
            if text:
                out.append(clean_inline(text) + ":")
            i = _take_literal(lines, i + 1, own, out)
            continue
        out.append(clean_inline(stripped))
        i += 1
    text = "\n".join(out)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return text


def _take_literal(lines: list[str], i: int, own_indent: int, out: list[str]) -> int:
    """Consume an indented literal block starting at i; blank lines inside become SENTINEL."""
    block: list[str] = []
    j = i
    while j < len(lines):
        if lines[j].strip() == "" or _indent(lines[j]) > own_indent:
            block.append(lines[j])
            j += 1
        else:
            break
    while block and not block[-1].strip():
        block.pop()
        j -= 1
    while block and not block[0].strip():
        block.pop(0)
    nonblank = [x for x in block if x.strip()]
    if nonblank:
        cut = min(_indent(x) for x in nonblank)
        out.append("")
        out.extend(x[cut:] if x.strip() else SENTINEL for x in block)
    return j


def extract_version_notes(raw_lines: list[str]) -> list[dict[str, str]]:
    notes: list[dict[str, str]] = []
    for idx, line in enumerate(raw_lines):
        m = VERSION_RE.match(line)
        if not m:
            continue
        body: list[str] = []
        base = _indent(line)
        for nxt in raw_lines[idx + 1 : idx + 8]:
            if nxt.strip() and _indent(nxt) <= base:
                break
            if nxt.strip():
                body.append(nxt.strip())
        version = m.group("version") or ""
        if m.group("version2"):
            version += f" (removed in {m.group('version2')})"
        notes.append({"type": m.group("type"), "version": version, "note": clean_inline(" ".join(body))[:240]})
    return notes


# --------------------------------------------------------------------------------------
# splitting by size
# --------------------------------------------------------------------------------------
def split_body(header: str, body: str, max_chars: int) -> list[str]:
    """Split body into parts of at most max_chars (header repeated on each); never cut a paragraph if avoidable."""
    prefix = header + "\n\n" if header else ""
    budget = max(200, max_chars - len(prefix))
    if len(body) <= budget:
        return [prefix + body]
    paragraphs = [p for p in body.split("\n\n") if p.strip()]
    glued: list[str] = []
    for p in paragraphs:
        if glued and glued[-1].rstrip().endswith(":"):
            glued[-1] = glued[-1] + "\n\n" + p
        else:
            glued.append(p)
    parts: list[str] = []
    current = ""
    for p in glued:
        if len(p) > budget:
            if current:
                parts.append(current)
                current = ""
            parts.extend(_hard_split(p, budget))
            continue
        if current and len(current) + 2 + len(p) > budget:
            parts.append(current)
            current = p
        else:
            current = f"{current}\n\n{p}" if current else p
    if current:
        parts.append(current)
    return [prefix + part for part in parts]


def _hard_split(paragraph: str, budget: int) -> list[str]:
    parts: list[str] = []
    current = ""
    for line in paragraph.split("\n"):
        if len(line) > budget:
            if current:
                parts.append(current)
                current = ""
            parts.extend(line[k : k + budget] for k in range(0, len(line), budget))
            continue
        if current and len(current) + 1 + len(line) > budget:
            parts.append(current)
            current = line
        else:
            current = f"{current}\n{line}" if current else line
    if current:
        parts.append(current)
    return parts


def _tail_at_word(text: str, limit: int) -> str:
    text = text.strip()
    if len(text) <= limit:
        return text
    cut = text[-limit:]
    space = cut.find(" ")
    return cut[space + 1 :].strip() if space != -1 else cut


def table_chunks(table: TableData, intro: str, cfg: ChunkingConfig) -> list[tuple[str, list[list[str]]]]:
    """Render a table as text parts (header + intro repeated, whole rows only)."""
    intro = _tail_at_word(intro, cfg.table_intro_max_chars) if intro else ""
    header_line = " | ".join(table.header) if table.header else ""
    top = "\n".join(x for x in (intro, header_line) if x)
    parts: list[tuple[str, list[list[str]]]] = []
    rows: list[list[str]] = []
    size = len(top)
    for row in table.rows:
        line = " | ".join(row)
        if rows and (len(rows) >= cfg.table_max_rows_per_chunk or size + len(line) + 1 > cfg.max_chars):
            parts.append((_render_table(top, rows), rows))
            rows, size = [], len(top)
        rows.append(row)
        size += len(line) + 1
    if rows:
        parts.append((_render_table(top, rows), rows))
    return parts


def _render_table(top: str, rows: list[list[str]]) -> str:
    return "\n".join([top] + [" | ".join(r).rstrip(" |").rstrip() if not r[-1] else " | ".join(r) for r in rows]).strip()


def row_view(row: list[str], header: list[str] | None, section: str) -> str:
    if header and len(header) == len(row):
        body = "; ".join(f"{h}: {c}" for h, c in zip(header, row) if c)
    else:
        body = "; ".join(c for c in row if c)
    return f"{section}. {body}".replace("`", "")


# --------------------------------------------------------------------------------------
# document drivers
# --------------------------------------------------------------------------------------
class _Builder:
    def __init__(self, doc: str, cset: CorpusSet, cfg: ChunkingConfig, url: str) -> None:
        self.doc, self.cset, self.cfg, self.url = doc, cset, cfg, url
        self.stem = Path(doc).stem
        self.chunks: list[Chunk] = []
        self.title = ""

    def _new(self, **kw: object) -> Chunk:
        chunk = Chunk(
            chunk_id=f"{self.cset.name}.{self.stem}.{len(self.chunks):03d}",
            doc=self.doc, doc_set=self.cset.name, version=self.cset.version,
            doc_title=self.title, **kw,  # type: ignore[arg-type]
        )
        self.chunks.append(chunk)
        return chunk

    def _url(self, anchor: str) -> str:
        return f"{self.url}#{anchor}" if anchor else self.url

    def add_text(self, kind: str, section: str, anchor: str, header: str, body: str,
                 notes: list[dict[str, str]], start: int) -> None:
        body = body.strip()
        if len(re.sub(r"\s+", "", body)) < self.cfg.min_chars:
            return
        for part in split_body(header, body, self.cfg.max_chars):
            self._new(section=section, anchor=anchor, url=self._url(anchor), kind=kind,
                      text=part.replace(SENTINEL, ""), version_notes=notes, start_line=start)

    def add_table(self, table: TableData, intro: str, section: str, anchor: str, start: int) -> None:
        for text, rows in table_chunks(table, intro, self.cfg):
            chunk = self._new(section=section, anchor=anchor, url=self._url(anchor), kind="table",
                              text=text, start_line=start)
            if self.cfg.index_table_rows:
                chunk.views = [row_view(r, table.header, section) for r in rows]


def chunk_rst(path: Path, doc: str, cset: CorpusSet, cfg: ChunkingConfig, url: str) -> list[Chunk]:
    lines = path.read_text(encoding="utf-8").splitlines()
    builder = _Builder(doc, cset, cfg, url)
    module = ""
    for line in lines:
        m = re.match(r"^\.\. module:: (\S+)", line)
        if m:
            module = m.group(1)
            break
    levels: dict[str, int] = {}
    stack: list[tuple[int, str, str]] = []
    pending_label = ""
    buffer: list[str] = []
    buffer_start = 0
    current_class: tuple[str, int] | None = None

    def path_titles() -> list[str]:
        return [t for _, t, _ in stack]

    def flush(buf: list[str], start: int) -> None:
        if not any(x.strip() for x in buf):
            return
        section = " > ".join(path_titles()) or module
        anchor = stack[-1][2] if stack else ""
        run_intro = ""
        for kind, raw, st, table in extract_rst_tables(buf, start):
            if kind == "table" and table is not None:
                builder.add_table(table, run_intro, section, anchor, st)
                continue
            body = clean_rst(raw)
            paras = [p for p in body.split("\n\n") if p.strip()]
            run_intro = paras[-1] if paras else ""
            builder.add_text("prose", section, anchor, f"{section}", body, extract_version_notes(raw), st)

    i, n = 0, len(lines)
    while i < n:
        line = lines[i]
        lm = LABEL_RE.match(line)
        if lm:
            pending_label = lm.group("label").strip()
            i += 1
            continue
        if re.match(r"^\.\. (module|currentmodule)::", line):
            i += 1
            continue
        heading = None
        if line.strip() and not line.startswith(" ") and i + 1 < n and UNDERLINE_RE.match(lines[i + 1]) \
                and not UNDERLINE_RE.match(line) and len(lines[i + 1].rstrip()) >= len(line.rstrip()):
            heading = (clean_inline(line.strip()), lines[i + 1][0], 2)
        elif UNDERLINE_RE.match(line) and i + 2 < n and lines[i + 1].strip() and UNDERLINE_RE.match(lines[i + 2]):
            heading = (clean_inline(lines[i + 1].strip()), line[0] + "o", 3)
        if heading:
            flush(buffer, buffer_start)
            buffer, buffer_start = [], i
            title, char, consumed = heading
            level = levels.setdefault(char, len(levels))
            while stack and stack[-1][0] >= level:
                stack.pop()
            anchor = pending_label or slugify(title)
            stack.append((level, title, anchor))
            if not builder.title:
                builder.title = title
            pending_label = ""
            current_class = None
            i += consumed
            buffer_start = i
            continue
        em = ENTRY_RE.match(line)
        if em:
            flush(buffer, buffer_start)
            buffer, buffer_start = [], i
            indent = len(em.group("indent"))
            sigs: list[str] = []
            dtype = em.group("dtype")
            start = i
            while True:
                sig = em.group("sig")
                while sig.endswith("\\") and i + 1 < n:
                    i += 1
                    sig = sig[:-1].rstrip() + " " + lines[i].strip()
                sigs.append(sig)
                j = i + 1
                while j < n and (not lines[j].strip() or OPTION_RE.match(lines[j])):
                    j += 1
                nxt = ENTRY_RE.match(lines[j]) if j < n else None
                if nxt and len(nxt.group("indent")) == indent and not any(
                        x.strip() and not OPTION_RE.match(x) for x in lines[i + 1 : j]):
                    em = nxt
                    i = j
                    continue
                break
            i += 1
            body: list[str] = []
            while i < n:
                ln = lines[i]
                if ln.strip():
                    if ENTRY_RE.match(ln) or _indent(ln) <= indent:
                        break
                body.append(ln)
                i += 1
            while body and OPTION_RE.match(body[0]) and body[0].strip():
                body.pop(0)
            name = sigs[0].split("(")[0].strip()
            if dtype == "class":
                current_class = (name, indent)
            elif current_class and indent <= current_class[1]:
                current_class = None
            if "." in name or not module:
                qualified = f"{module}.{name}" if module else name
            elif current_class and indent > current_class[1]:
                qualified = f"{module}.{current_class[0]}.{name}"
            else:
                qualified = f"{module}.{name}"
            kind = "class" if dtype in ("class", "exception") else (
                "attribute" if dtype in ("attribute", "data", "const", "property") else "function")
            header_lines = []
            for s in sigs:
                args = s[len(s.split("(")[0]):] if "(" in s else ""
                prefix = "@" if dtype in ("decorator", "decoratormethod") else ("class " if kind == "class" else "")
                header_lines.append(f"{prefix}{qualified if s is sigs[0] else (module + '.' + s.split('(')[0].strip())}{args}")
            header = "\n".join(header_lines)
            section_label = qualified + ("()" if kind == "function" else "")
            for runkind, raw, st, table in extract_rst_tables(body, start + 1):
                if runkind == "table" and table is not None:
                    builder.add_table(table, "", section_label, qualified, st)
                else:
                    builder.add_text(kind, section_label, qualified, header, clean_rst(raw),
                                     extract_version_notes(raw), start)
            buffer_start = i
            continue
        if not buffer:
            buffer_start = i
        buffer.append(line)
        i += 1
    flush(buffer, buffer_start)
    return builder.chunks


def chunk_markdown(path: Path, doc: str, cset: CorpusSet, cfg: ChunkingConfig, url: str) -> list[Chunk]:
    raw_lines = path.read_text(encoding="utf-8").splitlines()
    builder = _Builder(doc, cset, cfg, url)
    stack: list[tuple[int, str, str]] = []
    sections: list[tuple[list[str], str, list[str], int]] = []  # (titles, anchor, lines, start)
    current: list[str] = []
    cur_start = 0
    in_fence = False
    skip_indent_block = False
    for idx, line in enumerate(raw_lines):
        if FENCE_RE.match(line):
            in_fence = not in_fence
            current.append(line)
            continue
        if in_fence:
            current.append(re.sub(r"\s*#\s*\(\d+\)!\s*$", "", line) if line.strip() else SENTINEL)
            continue
        if skip_indent_block:
            if line.strip() == "" or line.startswith("    "):
                continue
            skip_indent_block = False
        if line.startswith("??? "):
            skip_indent_block = True
            continue
        if re.match(r"^\{\*.*\*\}\s*$", line) or re.match(r"^\[\]\(\)\{#.*\}\s*$", line):
            continue
        adm = re.match(r"^///\s*(\w+)?", line)
        if adm:
            if adm.group(1):
                current.append(f"{adm.group(1).capitalize()}:")
            continue
        bang = re.match(r'^!!!\s+(\w+)(?:\s+"([^"]*)")?\s*$', line)
        if bang:
            current.append(f"{bang.group(1).capitalize()}: {bang.group(2) or ''}".rstrip(": ") + ":")
            continue
        hm = MD_HEADING_RE.match(line)
        if hm:
            if current or stack:
                sections.append(([t for _, t, _ in stack], stack[-1][2] if stack else "", current, cur_start))
            title = hm.group("title")
            am = MD_ANCHOR_RE.search(title)
            anchor = am.group("anchor") if am else ""
            title = clean_inline(MD_ANCHOR_RE.sub("", title)).replace("`", "")
            title = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", title)
            level = len(hm.group("hashes"))
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, title, anchor or slugify(title)))
            if not builder.title:
                builder.title = title
            current, cur_start = [], idx + 1
            continue
        current.append(line)
    sections.append(([t for _, t, _ in stack], stack[-1][2] if stack else "", current, cur_start))

    for titles, anchor, lines, start in sections:
        if not any(x.strip() for x in lines):
            continue
        section = " > ".join(titles) if titles else builder.title
        runs = _md_runs(lines)
        intro = ""
        for kind, chunk_lines, table in runs:
            if kind == "table" and table is not None:
                builder.add_table(table, intro, section, anchor, start)
                continue
            text = _clean_md("\n".join(chunk_lines))
            paras = [p for p in text.split("\n\n") if p.strip()]
            intro = paras[-1] if paras else ""
            builder.add_text("prose", section, anchor, "", text, [], start)
    return builder.chunks


def _md_runs(lines: list[str]) -> list[tuple[str, list[str], TableData | None]]:
    runs: list[tuple[str, list[str], TableData | None]] = []
    text: list[str] = []
    in_fence = False
    i = 0
    while i < len(lines):
        line = lines[i]
        if FENCE_RE.match(line):
            in_fence = not in_fence
        if not in_fence and line.lstrip().startswith("|") and i + 1 < len(lines) \
                and re.match(r"^\s*\|[\s:|-]+\|\s*$", lines[i + 1]):
            j = i
            while j < len(lines) and lines[j].lstrip().startswith("|"):
                j += 1
            if text:
                runs.append(("text", text, None))
                text = []
            table = parse_markdown_table(lines[i:j])
            table.header = [_clean_md(c) for c in table.header] if table.header else None
            table.rows = [[_clean_md(c) for c in r] for r in table.rows]
            runs.append(("table", lines[i:j], table))
            i = j
            continue
        text.append(line)
        i += 1
    if text:
        runs.append(("text", text, None))
    return runs


def _clean_md(text: str) -> str:
    out: list[str] = []
    in_fence = False
    for line in text.split("\n"):
        if FENCE_RE.match(line):
            in_fence = not in_fence
            out.append(line)
            continue
        if in_fence:
            out.append(line)
            continue
        line = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", line)
        line = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", line)
        line = re.sub(r"\[([^\]]*)\]\[[^\]]*\]", r"\1", line)
        line = MD_TAG_RE.sub("", line)
        out.append(line.rstrip())
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip()


def chunk_document(path: Path, doc: str, cset: CorpusSet, cfg: ChunkingConfig) -> list[Chunk]:
    stem = path.stem
    url = cset.url_overrides.get(stem) or cset.url_template.format(stem=stem)
    if path.suffix == ".rst":
        return chunk_rst(path, doc, cset, cfg, url)
    if path.suffix == ".md":
        return chunk_markdown(path, doc, cset, cfg, url)
    raise ValueError(f"unsupported document type: {path}")
