"""
Build an Excel workbook from Q&A pairs with embedded images.

Two columns: 题干 (A) | 答案 (B)
Images referenced via ![label](./media/filename) are extracted from media_dir
and anchored to the corresponding cell.
"""

import os
import re

# Register WMF/EMF with openpyxl's own MimeTypes instance (Python 3.12 compat)
def _register_image_mimetypes():
    import openpyxl.packaging.manifest as mf
    mf.mimetypes.add_type('image/wmf', '.wmf')
    # .emf already registered in manifest.py but ensure it's there
    if '.emf' not in mf.mimetypes.types_map[True]:
        mf.mimetypes.add_type('image/x-emf', '.emf')
_register_image_mimetypes()

from openpyxl import Workbook
from openpyxl.drawing.image import Image as XLImage
from openpyxl.styles import Alignment
from openpyxl.utils import get_column_letter

BASE_ROW_HEIGHT = 20
IMG_HEIGHT_PX = 100  # scaled image height
EMU_PER_PX = 9525  # 1 px = 9 525 EMU at 96 DPI
SKIP_EXTENSIONS = {'.gif'}  # GIF not supported by openpyxl


def _insert_row_images(fnames: list[str], col: int, row: int, ws, media_dir: str) -> int:
    """Insert images into a worksheet column. Returns count."""
    count = 0
    for fname in fnames:
        ext = os.path.splitext(fname)[1].lower()
        if ext in SKIP_EXTENSIONS:
            continue
        img_path = os.path.join(media_dir, fname)
        if not os.path.exists(img_path):
            continue
        try:
            img = XLImage(img_path)
            img.width = min(img.width, 280)
            img.height = min(img.height, IMG_HEIGHT_PX)
            img.anchor = f'{get_column_letter(col + 1)}{row}'
            ws.add_image(img)
            count += 1
        except Exception:
            pass
    return count


def _extract_images(text: str) -> list[str]:
    return re.findall(r'!\[(?:公式|图片)\]\(\.\/media\/([^)]+)\)', text)


def _strip_image_markdown(text: str) -> str:
    return re.sub(r'!\[(?:公式|图片)\]\([^)]+\)', '[图片]', text)


def build_excel(
    qa_pairs: list[dict],
    media_dir: str,
    output_path: str,
) -> str:
    wb = Workbook()
    ws = wb.active
    ws.title = "考试题目"

    ws.column_dimensions["A"].width = 60
    ws.column_dimensions["B"].width = 40
    ws.column_dimensions["C"].width = 40

    ws["A1"] = "题干"
    ws["B1"] = "选项"
    ws["C1"] = "答案"

    for idx, pair in enumerate(qa_pairs):
        row = idx + 2

        question_raw = pair.get("question", "")
        options_raw = pair.get("options", "")
        answer_raw = pair.get("answer", "")

        q_images = _extract_images(question_raw)
        o_images = _extract_images(options_raw)
        a_images = _extract_images(answer_raw)

        q_text = _strip_image_markdown(question_raw)
        o_text = _strip_image_markdown(options_raw)
        a_text = _strip_image_markdown(answer_raw)

        ws.cell(row=row, column=1, value=q_text)
        ws.cell(row=row, column=2, value=o_text)
        ws.cell(row=row, column=3, value=a_text)
        for col in (1, 2, 3):
            ws.cell(row=row, column=col).alignment = Alignment(wrap_text=True, vertical="top")

        # Embed images
        n_q = _insert_row_images(q_images, 0, row, ws, media_dir)
        n_o = _insert_row_images(o_images, 1, row, ws, media_dir)
        n_a = _insert_row_images(a_images, 2, row, ws, media_dir)

        # Row height proportional to images
        max_images = max(n_q, n_o, n_a)
        text_lines = max(q_text.count('\n'), o_text.count('\n'), a_text.count('\n')) + 1
        row_height = max(BASE_ROW_HEIGHT, text_lines * 15) + max_images * (IMG_HEIGHT_PX + 20)
        ws.row_dimensions[row].height = row_height

    wb.save(output_path)
    return output_path
