"""
Convert .doc / .docx exam files to markdown.

.doc  → LibreOffice HTML → parse → markdown
.docx → python-docx extract text, tables, images → markdown

Images are saved to the specified media_dir and referenced as ./media/ in output.
"""

import os
import re
import shutil
import subprocess
import tempfile
import uuid
from html.parser import HTMLParser
import urllib.parse
import zipfile

import docx


# Ensure LibreOffice is on PATH (required for .doc conversion)
_soffice_dir = r"C:\Program Files\LibreOffice\program"
if os.path.isdir(_soffice_dir) and _soffice_dir not in os.environ["PATH"]:
    os.environ["PATH"] = _soffice_dir + os.pathsep + os.environ["PATH"]


# ---------------------------------------------------------------------------
# .doc support — LibreOffice → HTML → markdown
# (adapted from split_exam.py)
# ---------------------------------------------------------------------------

def _convert_doc_to_html(doc_path: str, work_dir: str) -> str:
    result = subprocess.run(
        ["soffice", "--headless", "--convert-to", "html",
         "--outdir", work_dir, doc_path],
        capture_output=True, text=True, timeout=120
    )
    if result.returncode != 0:
        raise RuntimeError(f"LibreOffice conversion failed: {result.stderr}")
    html_files = [f for f in os.listdir(work_dir) if f.endswith('.html')]
    if not html_files:
        raise RuntimeError("No HTML output from LibreOffice")
    return os.path.join(work_dir, html_files[0])


class _DocHTMLParser(HTMLParser):
    """Parse HTML, producing markdown-friendly blocks.

    Handles colspan and rowspan for merged table cells.
    Tables with merged cells are stored as 3-element tuples:
    ('table', rows, cell_attrs) where cell_attrs[row][col] is a dict
    with 'colspan'/'rowspan' keys for spanning cells, or None for cells
    skipped due to colspan/rowspan from another cell.
    Tables without merged cells use the plain 2-element ('table', rows) format.
    """

    def __init__(self):
        super().__init__()
        self.blocks: list[tuple] = []
        self._text = []
        self._in_cell = False
        self._cell_text: list[str] = []
        self._row: list[str] = []
        self._row_attrs: list[dict | None] = []
        self._rows: list[list[str]] = []
        self._cell_attrs: list[list[dict | None]] = []
        self._skip = 0
        self._table_has_spans = False
        # Track pending rowspan cells: for each column, list of (remaining_rows, text)
        self._pending_rowspan: dict[int, list[tuple[int, str]]] = {}
        # Underline / fill-in-the-blank support
        self._in_u = False
        # Ordered-list support: buffer items so we know if multi-item
        self._ol_depth = 0
        self._ol_items: list[tuple[int, str]] = []  # (li_number, text_content)
        self._li_counter = 0
        self._in_li = False
        self._li_text: list[str] = []
        # Standalone number paragraph merging
        self._pending_number: str | None = None

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        t = tag.lower()
        if t in ('script', 'style', 'meta', 'link', 'title', 'head'):
            self._skip += 1
        elif t == 'img':
            self._flush_text()
            src = a.get('src', '')
            fname = urllib.parse.unquote(os.path.basename(src))
            ext = os.path.splitext(fname)[1].lower()
            if ext in ('.gif', '.wmf', '.emf'):
                label = '公式'
            elif ext == '.png':
                label = '图片'
            else:
                label = '图片'
            img_md = f'![{label}](./media/{fname})'
            if self._in_li:
                self._li_text.append(img_md)
            else:
                self.blocks.append(('image', src))
        elif t in ('td', 'th'):
            self._in_cell = True
            self._cell_text = []
            self._colspan = int(a.get('colspan', 1))
            self._rowspan = int(a.get('rowspan', 1))
            if self._colspan > 1 or self._rowspan > 1:
                self._table_has_spans = True
        elif t == 'tr':
            self._row = []
            self._row_attrs = []
            self._col_idx = 0
        elif t == 'table':
            self._rows = []
            self._cell_attrs = []
            self._table_has_spans = False
            self._pending_rowspan = {}
        elif t == 'u':
            self._in_u = True
            if self._in_li:
                self._li_text.append('<u>')
            else:
                self._text.append('<u>')
        elif t == 'ol':
            self._ol_depth += 1
            self._ol_items = []
            self._li_counter = 0
        elif t == 'li':
            if self._ol_depth > 0:
                self._in_li = True
                self._li_text = []
                val = int(a.get('value', 0))
                if val:
                    self._li_counter = val
                else:
                    self._li_counter += 1
        elif t in ('p', 'br', 'h1', 'h2', 'h3', 'h4', 'h5', 'h6'):
            self._flush_text()

    def handle_endtag(self, tag):
        t = tag.lower()
        if t in ('script', 'style', 'meta', 'link', 'title', 'head'):
            self._skip -= 1
        elif t in ('td', 'th'):
            self._in_cell = False
            cell_text = ''.join(self._cell_text).strip()
            colspan = getattr(self, '_colspan', 1)
            rowspan = getattr(self, '_rowspan', 1)

            # Skip columns occupied by rowspan cells from previous rows
            col = getattr(self, '_col_idx', 0)
            while col in self._pending_rowspan:
                pending = self._pending_rowspan[col]
                remaining, rs_text = pending.pop(0)
                if not pending:
                    del self._pending_rowspan[col]
                # Placeholder: cell covered by rowspan from above
                self._row.append(rs_text)
                self._row_attrs.append(None)  # None = skip when generating HTML
                if remaining > 1:
                    self._pending_rowspan.setdefault(col, []).append((remaining - 1, rs_text))
                col += 1

            # attr: None=skip (covered by span), {} =normal cell, dict with colspan/rowspan=spanning
            if colspan == 1 and rowspan == 1:
                attr = {}  # normal cell
            else:
                cell_attr = {}
                if colspan > 1:
                    cell_attr['colspan'] = colspan
                if rowspan > 1:
                    cell_attr['rowspan'] = rowspan
                attr = cell_attr

            self._row.append(cell_text)
            self._row_attrs.append(attr)
            # For colspan > 1, add empty continuation cells with None (skip)
            for c in range(1, colspan):
                self._row.append('')
                self._row_attrs.append(None)

            # Register rowspan for future rows
            if rowspan > 1:
                self._pending_rowspan[col + colspan - 1] = [(rowspan - 1, cell_text)]

            self._col_idx = col + colspan
        elif t == 'tr':
            # Flush remaining rowspan cells for this row
            col = getattr(self, '_col_idx', len(self._row))
            while col in self._pending_rowspan:
                pending = self._pending_rowspan[col]
                remaining, rs_text = pending.pop(0)
                if not pending:
                    del self._pending_rowspan[col]
                self._row.append(rs_text)
                self._row_attrs.append(None)
                if remaining > 1:
                    self._pending_rowspan.setdefault(col, []).append((remaining - 1, rs_text))
                col += 1

            if self._row:
                self._rows.append(self._row)
                self._cell_attrs.append(self._row_attrs)
        elif t == 'table':
            self._flush_text()
            if self._rows:
                if self._table_has_spans:
                    self.blocks.append(('table', self._rows, self._cell_attrs))
                else:
                    self.blocks.append(('table', self._rows))
            self._rows = []
            self._cell_attrs = []
            self._pending_rowspan = {}
        elif t in ('p', 'div', 'h1', 'h2', 'h3', 'h4', 'h5', 'h6'):
            self._flush_text()
        elif t == 'u':
            self._in_u = False
            if self._in_li:
                self._li_text.append('</u>')
            else:
                self._text.append('</u>')
        elif t == 'li':
            if self._ol_depth > 0:
                self._in_li = False
                self._ol_items.append((self._li_counter, ''.join(self._li_text).strip()))
                self._li_text = []
        elif t == 'ol':
            if self._ol_depth > 0:
                self._ol_depth -= 1
                if len(self._ol_items) > 1:
                    # Multi-item ordered list: emit each item numbered
                    for num, text in self._ol_items:
                        if text:
                            self.blocks.append(('text', f'{num}、{text}'))
                else:
                    # Single-item <ol>: could be section header hack or real question
                    for num, text in self._ol_items:
                        if text:
                            # Short bold text = section header; long text = real question
                            if len(text) >= 20:
                                self.blocks.append(('text', f'{num}、{text}'))
                            else:
                                self.blocks.append(('text', text))
                self._ol_items = []

    def handle_data(self, data):
        if self._skip > 0:
            return
        if self._in_cell:
            self._cell_text.append(data)
        elif self._in_u:
            if self._in_li:
                self._li_text.append(data)
            else:
                self._text.append(data)
        elif self._in_li:
            self._li_text.append(data)
        elif data.strip():
            self._text.append(data)

    def _flush_text(self):
        text = ''.join(self._text).strip()
        self._text = []
        if not text:
            return
        # Merge "N\n text" → "N、text" (number and body in same <p> but split by newline)
        text = re.sub(r'^(\d{1,2})\s*\n\s*', r'\1、', text)
        # Merge standalone number paragraph (e.g. "<p><b>6</b></p>") with next text block
        if re.match(r'^\d{1,2}$', text) and not self._in_li:
            self._pending_number = text
            return
        if self._pending_number:
            text = self._pending_number + '、' + text
            self._pending_number = None
        self.blocks.append(('text', text))

    def get_blocks(self):
        self._flush_text()
        return self.blocks


def _blocks_to_markdown(blocks: list[tuple], media_dir: str = "") -> str:
    lines: list[str] = []
    for block in blocks:
        btype = block[0]
        if btype == 'text':
            lines.append(block[1])
        elif btype == 'image':
            content = block[1]
            fname = urllib.parse.unquote(os.path.basename(content))
            ext = os.path.splitext(fname)[1].lower()
            # Classify: GIF/WMF/EMF always formula; PNG by dimensions; rest image
            if ext in ('.gif', '.wmf', '.emf'):
                label = '公式'
                # Substitute WMF/EMF/GIF with browser-renderable PNG
                if media_dir:
                    if ext in ('.wmf', '.emf'):
                        png_name = os.path.splitext(fname)[0] + '.png'
                        if os.path.exists(os.path.join(media_dir, png_name)):
                            fname = png_name
                    elif ext == '.gif':
                        trimmed = os.path.splitext(fname)[0] + '_trim.png'
                        if os.path.exists(os.path.join(media_dir, trimmed)):
                            fname = trimmed
            elif ext == '.png' and media_dir:
                label = _classify_png_by_dims(media_dir, fname)
            else:
                label = '图片'
            lines.append(f'![{label}](./media/{fname})')
        elif btype == 'table':
            rows = block[1]
            cell_attrs = block[2] if len(block) > 2 else None
            if cell_attrs:
                # Has merged cells — output HTML table with colspan/rowspan
                lines.append("")
                lines.append('<table class="md-table">')
                for ri, row in enumerate(rows):
                    lines.append("<tr>")
                    for ci, cell_text in enumerate(row):
                        attr = cell_attrs[ri][ci] if ri < len(cell_attrs) and ci < len(cell_attrs[ri]) else {}
                        if attr is None:
                            continue  # covered by colspan or rowspan
                        cell_text = cell_text.replace("|", "\\|").replace("\n", " ")
                        tag = "th" if ri == 0 else "td"
                        attrs_str = ""
                        if attr.get('colspan', 1) > 1:
                            attrs_str += f' colspan="{attr["colspan"]}"'
                        if attr.get('rowspan', 1) > 1:
                            attrs_str += f' rowspan="{attr["rowspan"]}"'
                        lines.append(f"<{tag}{attrs_str}>{cell_text}</{tag}>")
                    lines.append("</tr>")
                lines.append("</table>")
                lines.append("")
            else:
                # Plain table — markdown pipe format
                lines.append("")
                for ri, row in enumerate(rows):
                    cells = [c.replace("|", "\\|").replace("\n", " ") for c in row]
                    lines.append("| " + " | ".join(cells) + " |")
                    if ri == 0:
                        lines.append("| " + " | ".join(["---"] * len(cells)) + " |")
                lines.append("")
    return "\n".join(lines)


def convert_doc(file_path: str, media_dir: str | None = None) -> str:
    """Convert a .doc file to markdown string, saving images to media_dir."""
    if media_dir is None:
        media_dir = os.path.join(tempfile.gettempdir(), f"doc_media_{uuid.uuid4().hex[:8]}")
    os.makedirs(media_dir, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmpdir:
        html_path = _convert_doc_to_html(file_path, tmpdir)

        # Copy all image files from tempdir to persistent media_dir
        for fname in sorted(os.listdir(tmpdir)):
            src = os.path.join(tmpdir, fname)
            ext = os.path.splitext(fname)[1].lower()
            if os.path.isfile(src) and ext in ('.gif', '.jpg', '.jpeg', '.png',
                                                '.bmp', '.svg', '.wmf', '.emf', '.webp'):
                dst = os.path.join(media_dir, fname)
                if not os.path.exists(dst):
                    shutil.copy2(src, dst)

        # Convert WMF/EMF to PNG for browser rendering
        _convert_formulas_to_png(media_dir)

        with open(html_path, 'r', encoding='utf-8', errors='replace') as f:
            html = f.read()
        parser = _DocHTMLParser()
        parser.feed(html)
        parser.close()
        return _blocks_to_markdown(parser.get_blocks(), media_dir)


# ---------------------------------------------------------------------------
# .docx support — python-docx extraction
# ---------------------------------------------------------------------------


def _classify_png_by_dims(media_dir: str, fname: str) -> str:
    """Classify a PNG file by reading its IHDR dimensions.
    Small height (<100px) or high aspect ratio (>5:1) → formula."""
    filepath = os.path.join(media_dir, fname)
    try:
        with open(filepath, 'rb') as f:
            f.read(8)
            while True:
                length = int.from_bytes(f.read(4), 'big')
                chunk_type = f.read(4)
                if chunk_type == b'IHDR':
                    w = int.from_bytes(f.read(4), 'big')
                    h = int.from_bytes(f.read(4), 'big')
                    if h < 100 or (h > 0 and w / h > 5):
                        return '公式'
                    return '图片'
                f.read(length + 4)
    except Exception:
        pass
    return '图片'


def _classify_image(media_dir: str, fname: str) -> str:
    """Classify an image as '公式' or '图片'."""
    ext = os.path.splitext(fname)[1].lower()

    if ext in ('.gif', '.wmf', '.emf'):
        return '公式'

    if ext in ('.jpeg', '.jpg', '.bmp'):
        return '图片'

    if ext == '.png':
        # Check if PNG is a WMF→PNG conversion
        base = os.path.splitext(fname)[0]
        if os.path.exists(os.path.join(media_dir, base + '.wmf')):
            return '公式'
        return _classify_png_by_dims(media_dir, fname)

    return '图片'


def _build_image_mapping(doc: docx.Document, docx_path: str, media_dir: str) -> dict[str, str]:
    """
    Build a mapping from rId OR original filename to extracted filename.
    Extracts ALL images from the docx zip, including WMF formulas embedded
    via <w:object> which don't have relationship IDs.
    """
    mapping: dict[str, str] = {}
    os.makedirs(media_dir, exist_ok=True)

    # First pass: map rId → original filename from relationships
    rId_to_orig: dict[str, str] = {}
    for rel in doc.part.rels.values():
        if "image" not in str(rel.reltype):
            continue
        target = rel.target_ref
        orig_name = os.path.basename(target) if target else ""
        rId_to_orig[rel.rId] = orig_name

    # Second pass: extract ALL media files from zip, mapping by both rId and basename
    with zipfile.ZipFile(docx_path, 'r') as z:
        for name in z.namelist():
            if not name.startswith('word/media/'):
                continue
            basename = os.path.basename(name)
            ext = os.path.splitext(basename)[1].lower()
            new_name = f"{uuid.uuid4().hex[:12]}{ext}"
            dst = os.path.join(media_dir, new_name)
            with z.open(name) as src, open(dst, 'wb') as dst_f:
                dst_f.write(src.read())

            # Map by rId
            for rid, orig in rId_to_orig.items():
                if orig == basename:
                    mapping[rid] = new_name
                    break

            # Also map by original basename (for <v:imagedata> direct src refs)
            if basename not in mapping:
                mapping[basename] = new_name

    # Convert WMF/EMF formula files to PNG for browser rendering
    _convert_formulas_to_png(media_dir)

    # Update mapping: WMF/GIF entries should point to trimmed PNG versions
    for key in list(mapping.keys()):
        fname = mapping[key]
        ext = os.path.splitext(fname)[1].lower()
        if ext in ('.wmf', '.emf'):
            png_name = os.path.splitext(fname)[0] + '.png'
            png_path = os.path.join(media_dir, png_name)
            if os.path.exists(png_path):
                mapping[key] = png_name
        elif ext == '.gif':
            trimmed = os.path.splitext(fname)[0] + '_trim.png'
            trimmed_path = os.path.join(media_dir, trimmed)
            if os.path.exists(trimmed_path):
                mapping[key] = trimmed

    return mapping


def _convert_formulas_to_png(media_dir: str) -> None:
    """Convert WMF/EMF to PNG using LibreOffice for high-quality rendering.
    Trims GIF formula images using Pillow.

    LibreOffice renders MathType equations as large GIFs with vast
    transparent padding. Trimming removes the padding so formulas
    display at proper text-relative size.
    """
    from PIL import Image

    # ── WMF/EMF → PNG via LibreOffice (batch conversion) ──
    _convert_via_libreoffice(media_dir)

    # ── GIF trimming via Pillow ──
    for fname in os.listdir(media_dir):
        if os.path.splitext(fname)[1].lower() != '.gif':
            continue
        src = os.path.join(media_dir, fname)
        trimmed_name = os.path.splitext(fname)[0] + '_trim.png'
        dst = os.path.join(media_dir, trimmed_name)
        if os.path.exists(dst):
            continue
        try:
            img = Image.open(src)
            bbox = img.getbbox()
            if bbox:
                trimmed = img.crop(bbox)
                trimmed.save(dst, 'PNG')
        except Exception:
            pass


def _convert_via_libreoffice(media_dir: str) -> None:
    """Batch-convert WMF/EMF files to PNG using LibreOffice Draw.

    LibreOffice renders metafiles at native vector quality (far better than
    Pillow's 72-DPI rasterization).
    """
    import tempfile

    # Collect files needing conversion
    pending: list[str] = []
    for fname in os.listdir(media_dir):
        ext = os.path.splitext(fname)[1].lower()
        if ext not in ('.wmf', '.emf'):
            continue
        png_name = os.path.splitext(fname)[0] + '.png'
        if os.path.exists(os.path.join(media_dir, png_name)):
            continue
        pending.append(fname)

    if not pending:
        return

    with tempfile.TemporaryDirectory(prefix='wmf_conv_') as tmpdir:
        # Copy files into temp dir (LibreOffice needs them in one place)
        for fname in pending:
            shutil.copy2(os.path.join(media_dir, fname),
                         os.path.join(tmpdir, fname))
        try:
            subprocess.run(
                ['soffice', '--headless', '--convert-to', 'png',
                 '--outdir', tmpdir] + pending,
                cwd=tmpdir, capture_output=True, timeout=120,
            )
        except Exception:
            pass  # fall through to Pillow fallback

        # Move generated PNGs back and trim white margins
        # (LibreOffice renders to a full page, so formulas are tiny on
        # a 992x1403 canvas. Trimming crops to the actual content.)
        from PIL import Image, ImageChops
        for fname in pending:
            png_name = os.path.splitext(fname)[0] + '.png'
            src_png = os.path.join(tmpdir, png_name)
            dst_png = os.path.join(media_dir, png_name)
            if not os.path.exists(src_png):
                continue
            try:
                img = Image.open(src_png)
                if img.mode != 'RGB':
                    img = img.convert('RGB')
                # Trim white background to content bounding box
                bg = Image.new('RGB', img.size, (255, 255, 255))
                diff = ImageChops.difference(img, bg)
                bbox = diff.getbbox()
                if bbox:
                    img = img.crop(bbox)
                img.save(dst_png, 'PNG')
            except Exception:
                shutil.move(src_png, dst_png)

    # ── Pillow fallback for any WMF/EMF still without PNG ──
    for fname in pending:
        png_name = os.path.splitext(fname)[0] + '.png'
        dst = os.path.join(media_dir, png_name)
        if os.path.exists(dst):
            continue
        src = os.path.join(media_dir, fname)
        try:
            from PIL import Image
            img = Image.open(src)
            if img.mode in ('RGBA', 'LA', 'P'):
                img = img.convert('RGBA')
                bg = Image.new('RGBA', img.size, (255, 255, 255, 255))
                img = Image.alpha_composite(bg, img).convert('RGB')
            elif img.mode != 'RGB':
                img = img.convert('RGB')
            img.save(dst, 'PNG')
        except Exception:
            pass


WML_NS = 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'
DRAWING_NS = 'http://schemas.openxmlformats.org/drawingml/2006/main'
REL_NS = 'http://schemas.openxmlformats.org/officeDocument/2006/relationships'
VML_NS = 'urn:schemas-microsoft-com:vml'
OMML_NS = 'http://schemas.openxmlformats.org/officeDocument/2006/math'


def _extract_omml_text(elem) -> str:
    """Recursively extract plain-text from an OMML math element tree."""
    return _omath_elem_text(elem)


def _omath_elem_text(elem) -> str:
    """Recursively extract text from a single OMML element."""
    tag = elem.tag.split('}')[-1] if '}' in elem.tag else elem.tag

    # Skip properties / control elements (no visible text)
    if tag in ('oMathPr', 'oMathParaPr', 'rPr', 'ctrlPr', 'fPr', 'dPr',
               'naryPr', 'radPr', 'sSubPr', 'sSupPr', 'sSubSupPr',
               'accPr', 'groupChrPr', 'boxPr', 'eqArrPr', 'limLoc',
               'begChr', 'endChr', 'vertJc', 'opEmu', 'subHide', 'supHide',
               'degHide', 'sty', 'sz', 'szCs', 'color', 'rFonts', 'b'):
        return ''

    # Text node
    if tag == 't':
        return elem.text or ''

    # Character (arrow, operator, bracket, etc.)
    if tag == 'chr':
        val = elem.get('val', '')
        return val if val else ''

    # Math run — skip run properties, extract text
    if tag == 'r':
        return _concat_omath(elem)

    # Fraction: num / den
    if tag == 'f':
        num = _child_by_tag(elem, 'num')
        den = _child_by_tag(elem, 'den')
        return f'{num}/{den}'

    # Square root
    if tag == 'rad':
        deg = _child_by_tag(elem, 'deg')
        base = _child_by_tag(elem, 'e')
        if deg and deg not in ('', '2'):
            return f'({deg})√{base}'
        return f'√{base}'

    # Subscript: base_sub
    if tag == 'sSub':
        base = _child_by_tag(elem, 'e')
        sub = _child_by_tag(elem, 'sub')
        return f'{base}_{sub}'

    # Superscript: base^sup
    if tag == 'sSup':
        base = _child_by_tag(elem, 'e')
        sup = _child_by_tag(elem, 'sup')
        return f'{base}^{sup}'

    # Subscript + superscript: base_sub^sup
    if tag == 'sSubSup':
        base = _child_by_tag(elem, 'e')
        sub = _child_by_tag(elem, 'sub')
        sup = _child_by_tag(elem, 'sup')
        return f'{base}_{sub}^{sup}'

    # Accent (overbar, hat, dot, arrow)
    if tag == 'acc':
        base = _child_by_tag(elem, 'e')
        chr_val = _prop_chr(elem, 'accPr')
        if not chr_val:
            # Empty chr = stretchy overbar (negative Miller indices)
            return ''.join(c + '̅' for c in base)
        return f'{base}{chr_val}'

    # N-ary operator (∑, ∏, ∫)
    if tag == 'nary':
        sub = _child_by_tag(elem, 'sub')
        sup = _child_by_tag(elem, 'sup')
        base = _child_by_tag(elem, 'e')
        chr_val = _prop_chr(elem, 'naryPr')
        if not chr_val:
            chr_val = '∑'  # ∑
        result = chr_val
        if sub:
            result += f'_{sub}'
        if sup:
            result += f'^{sup}'
        return result + base

    # Delimiter: [content] or (content)
    if tag == 'd':
        beg, end = _delim_chars(elem)
        base = _child_by_tag(elem, 'e')
        return f'{beg}{base}{end}'

    # Group character (stretchy arrow or overbar)
    if tag == 'groupChr':
        base = _child_by_tag(elem, 'e')
        chr_val = _prop_chr(elem, 'groupChrPr')
        if not chr_val:
            return f'→{base}'  # →
        return f'{chr_val}{base}'

    # Box
    if tag == 'box':
        return _child_by_tag(elem, 'e')

    # Equation array (rows separated by ;)
    if tag == 'eqArr':
        rows = []
        for child in elem:
            ctag = child.tag.split('}')[-1] if '}' in child.tag else child.tag
            if ctag == 'e':
                rows.append(_concat_omath(child))
        return ' ; '.join(rows)

    # Limit (below)
    if tag == 'limLow':
        base = _child_by_tag(elem, 'e')
        lim = _child_by_tag(elem, 'lim')
        return f'{base}_{lim}'

    # Limit (above)
    if tag == 'limUpp':
        base = _child_by_tag(elem, 'e')
        lim = _child_by_tag(elem, 'lim')
        return f'{base}^{lim}'

    # Matrix
    if tag == 'm':
        rows = []
        for child in elem:
            ctag = child.tag.split('}')[-1] if '}' in child.tag else child.tag
            if ctag == 'mr':
                cells = []
                for c in child:
                    if c.tag.split('}')[-1] == 'e':
                        cells.append(_concat_omath(c))
                rows.append(' , '.join(cells))
        return ' ; '.join(rows)

    # Default: concatenate children
    return _concat_omath(elem)


def _concat_omath(elem) -> str:
    """Concatenate text from all child elements in document order."""
    parts: list[str] = []
    for child in elem:
        parts.append(_omath_elem_text(child))
    return ''.join(parts)


def _child_by_tag(elem, tag_name: str) -> str:
    """Extract text from the first direct child with the given tag name."""
    for child in elem:
        child_tag = child.tag.split('}')[-1] if '}' in child.tag else child.tag
        if child_tag == tag_name:
            return _concat_omath(child)
    return ''


def _prop_chr(elem, props_tag: str) -> str:
    """Get the m:chr m:val attribute from a properties child element."""
    for child in elem:
        child_tag = child.tag.split('}')[-1] if '}' in child.tag else child.tag
        if child_tag == props_tag:
            for pc in child:
                ptag = pc.tag.split('}')[-1] if '}' in pc.tag else pc.tag
                if ptag == 'chr':
                    return pc.get('val', '')
    return ''


def _delim_chars(elem) -> tuple[str, str]:
    """Get opening/closing delimiter characters from m:dPr."""
    beg = '('
    end = ')'
    for child in elem:
        child_tag = child.tag.split('}')[-1] if '}' in child.tag else child.tag
        if child_tag == 'dPr':
            for dc in child:
                dtag = dc.tag.split('}')[-1] if '}' in dc.tag else dc.tag
                if dtag == 'begChr':
                    v = dc.get('val', '')
                    if v: beg = v
                elif dtag == 'endChr':
                    v = dc.get('val', '')
                    if v: end = v
    return beg, end


def _para_text(para, rid_to_img: dict[str, str], media_dir: str = "") -> str | None:
    """Extract text from a paragraph, inserting image placeholders for both
    inline drawings (<a:blip>), embedded OLE formula objects (<v:imagedata>),
    and OMML math equations."""
    parts: list[str] = []

    # Build a dict mapping element id → Run for quick lookup
    run_by_elem: dict[int, object] = {}
    for run in para.runs:
        run_by_elem[id(run._r)] = run

    # Iterate paragraph children in document order so OMML math and runs
    # are interleaved correctly.
    for child in para._element:
        tag = child.tag.split('}')[-1] if '}' in child.tag else child.tag

        if tag == 'r':
            run = run_by_elem.get(id(child))
            if run is not None:
                run_elem = run._r

                # Inline drawings (regular images via <a:blip>)
                for blip in run_elem.findall(f'.//{{{DRAWING_NS}}}blip'):
                    embed = blip.get(f'{{{REL_NS}}}embed')
                    if embed and embed in rid_to_img:
                        fname = rid_to_img[embed]
                        label = _classify_image(media_dir, fname)
                        parts.append(f'![{label}](./media/{fname})')

                # Embedded OLE objects (formulas as WMF via <v:imagedata>)
                for imgdata in run_elem.findall(f'.//{{{VML_NS}}}imagedata'):
                    rid = (imgdata.get(f'{{{REL_NS}}}id', '') or
                           imgdata.get('src', ''))
                    if not rid:
                        continue
                    if rid.startswith('rId'):
                        fname = rid_to_img.get(rid, '')
                    else:
                        basename = os.path.basename(rid)
                        fname = rid_to_img.get(basename, basename)
                    if fname:
                        label = _classify_image(media_dir, fname)
                        parts.append(f'![{label}](./media/{fname})')

                # Regular text
                if run.text:
                    parts.append(run.text)

        elif tag in ('oMath', 'oMathPara'):
            omml_text = _extract_omml_text(child)
            if omml_text.strip():
                parts.append(omml_text)

    return "".join(parts) if parts else None


def _table_to_md(table, rid_to_img: dict[str, str], media_dir: str = "") -> str:
    """Convert a python-docx Table to markdown table."""
    out: list[str] = [""]
    for ri, row in enumerate(table.rows):
        cells: list[str] = []
        for cell in row.cells:
            cell_parts: list[str] = []
            for para in cell.paragraphs:
                t = _para_text(para, rid_to_img, media_dir)
                if t:
                    cell_parts.append(t)
            cells.append(" ".join(cell_parts).replace("|", "\\|").replace("\n", " "))
        out.append("| " + " | ".join(cells) + " |")
        if ri == 0:
            out.append("| " + " | ".join(["---"] * len(cells)) + " |")
    out.append("")
    return "\n".join(out)


def _docx_has_omml(file_path: str) -> bool:
    """Check whether a .docx contains OMML math equations (m:oMath elements)."""
    try:
        with zipfile.ZipFile(file_path, 'r') as z:
            xml = z.read('word/document.xml').decode('utf-8', errors='replace')
            return '<m:oMath' in xml
    except Exception:
        return False


def convert_docx(file_path: str, media_dir: str | None = None) -> str:
    """Convert a .docx file to markdown string, saving images to media_dir.

    OMML math equations are extracted as Unicode text (Greek letters, arrows, etc.).
    Images embedded via <a:blip> or <v:imagedata> are saved to media_dir.
    """
    if media_dir is None:
        media_dir = os.path.join(tempfile.gettempdir(), f"docx_media_{uuid.uuid4().hex[:8]}")

    doc = docx.Document(file_path)
    rid_to_img = _build_image_mapping(doc, file_path, media_dir)

    # Build paragraph list indexed by element id (avoids O(n²) lookup)
    para_by_element: dict[int, object] = {}
    for p in doc.paragraphs:
        para_by_element[id(p._element)] = p

    # Iterate body children in document order, interleaving paragraphs and tables
    lines: list[str] = []
    para_iter = iter(doc.paragraphs)
    table_iter = iter(doc.tables)

    for child in doc.element.body:
        tag = child.tag.split('}')[-1] if '}' in child.tag else child.tag

        if tag == 'p':
            # Find the paragraph object matching this element
            para = para_by_element.get(id(child))
            if para:
                text = _para_text(para, rid_to_img, media_dir)
                if text:
                    lines.append(text)

        elif tag == 'tbl':
            try:
                table = next(table_iter)
                lines.append(_table_to_md(table, rid_to_img, media_dir))
            except StopIteration:
                pass

    return "\n".join(lines)


def _convert_docx_via_libreoffice(file_path: str, media_dir: str) -> str:
    """Convert a docx to markdown by first rendering through LibreOffice HTML.

    This path handles OMML math equations and other complex formatting that
    python-docx cannot extract.
    """
    os.makedirs(media_dir, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmpdir:
        result = subprocess.run(
            ['soffice', '--headless', '--convert-to', 'html',
             '--outdir', tmpdir, file_path],
            capture_output=True, text=True, timeout=120,
        )
        if result.returncode != 0:
            raise RuntimeError(f"LibreOffice conversion failed: {result.stderr}")

        html_files = [f for f in os.listdir(tmpdir) if f.endswith('.html')]
        if not html_files:
            raise RuntimeError("No HTML output from LibreOffice")
        html_path = os.path.join(tmpdir, html_files[0])

        # Copy extracted images to media_dir
        for fname in sorted(os.listdir(tmpdir)):
            src = os.path.join(tmpdir, fname)
            ext = os.path.splitext(fname)[1].lower()
            if os.path.isfile(src) and ext in ('.gif', '.jpg', '.jpeg', '.png',
                                                '.bmp', '.svg', '.wmf', '.emf', '.webp'):
                dst = os.path.join(media_dir, fname)
                if not os.path.exists(dst):
                    shutil.copy2(src, dst)

        # Convert WMF/EMF/GIF to PNG for browser rendering
        _convert_formulas_to_png(media_dir)

        with open(html_path, 'r', encoding='utf-8', errors='replace') as f:
            html = f.read()
        parser = _DocHTMLParser()
        parser.feed(html)
        parser.close()
        return _blocks_to_markdown(parser.get_blocks(), media_dir)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def convert_to_markdown(file_path: str, media_dir: str | None = None) -> str:
    """Convert a .doc or .docx file to a markdown string.

    Args:
        file_path: Path to the .doc or .docx file
        media_dir: Directory to save extracted images. If None, uses a temp dir.

    Returns:
        Markdown string with image references as ./media/filename
    """
    ext = os.path.splitext(file_path)[1].lower()
    if ext == '.doc':
        return convert_doc(file_path, media_dir)
    elif ext == '.docx':
        return convert_docx(file_path, media_dir)
    else:
        raise ValueError(f"Unsupported file type: {ext}. Supported: .doc, .docx")
