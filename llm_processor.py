"""
Batch LLM processing for exam conversion.

Chunks question + answer markdown into batches (~30 questions each),
processes each batch through Qwen-Max, deduplicates, returns structured Q&A pairs.
Supports documents exceeding LLM context by splitting into independent chunks,
each containing both questions and their corresponding answers.
"""

import re
import json
import time
from typing import Callable

from openai import OpenAI


class CancelledError(Exception):
    pass


DEEPSEEK_API_KEY = "sk-7810e94ddba2422facc9c591a08cbda0"
DEEPSEEK_BASE_URL = "https://api.deepseek.com"
DEEPSEEK_MODEL = "deepseek-chat"

# ── Chunk sizes ──────────────────────────────────────────────────────────

Q_CHUNK_CHARS = 4000   # keep chapters intact when possible for better answer matching
A_WINDOW_RATIO = 0.50  # answer window as fraction of answer doc

# ── Batch LLM prompt ────────────────────────────────────────────────────

BATCH_SYSTEM = """你是一个考试题目解析专家。请从题目片段中识别每道题，从答案片段中找到对应答案，输出格式化的题干和答案。

## 输出格式
对每道题，严格按以下格式输出（题号是题目自带的编号，如6、7、8）：

【题号】6
【题干】
（题目的完整文字，选择题需包含 A/B/C/D 所有选项，题干中的图片/公式标记必须原样保留）
【答案】
（选择题只写单个字母如 A；判断题写"对"或"错"可加简短解释；问答题完整保留原文答案一字不删，答案中的图片/公式标记也必须原样保留）

然后紧接着下一道题：
【题号】7
【题干】
...
【答案】
...

## 规则
- **只识别主标题编号**：仅识别 "1."、"1、"、"1．" 这类数字+点号的题号，以及 "一、" 这种中文数字题号
- **不要拆分小题**：遇到 "1)" "(1)" "①" 这类小题编号时，**不要**将其拆分为独立题目，它们属于上一道大题的一部分，题干应完整包含所有小题
- **题干和答案必须逐字完整**：无论小题有多少（如1)到9)），题干和答案的每个字、每张图片、每个公式都必须完整保留，绝对禁止截断、省略或缩写
- 跳过章节标题、分隔图片
- 选择题答案只写一个字母
- 问答题答案完整保留原文
- 找不到答案写"（未找到答案）"
- **必须逐字保留所有图片/公式标记**，例如 ![公式](./media/abc123.png) 或 ![图片](./media/def456.png)，绝对不要删除、改写或省略它们
- 只输出题目块，不要输出其他解释"""

BATCH_TEMPLATE = """## 题目片段（从中识别每道题）
{questions}

## 预解析答案（已逐题展开，直接按题号匹配）
{preparsed_answers}

请输出每道题的题干和答案："""


# ── DeepSeek API ──────────────────────────────────────────────────────────

def _call_deepseek(system_prompt: str, user_message: str, max_tokens: int = 8192) -> str:
    client = OpenAI(api_key=DEEPSEEK_API_KEY, base_url=DEEPSEEK_BASE_URL)
    result_text = ""
    stream = client.chat.completions.create(
        model=DEEPSEEK_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ],
        max_tokens=max_tokens,
        temperature=0.1,
        stream=True,
    )
    for chunk in stream:
        delta = chunk.choices[0].delta
        if delta.content:
            result_text += delta.content
    return result_text.strip()


def _split_stem_options(question_text: str) -> tuple[str, str]:
    """Split question text into (stem, options) for multiple choice questions.

    Detects option markers: A. / A、/ A) / A） / (A) / （a） / a） / bare A
    Case-insensitive, anywhere inline or newline.
    Returns (original, '') for non-MC questions.
    """
    # Option letter A/a with optional left bracket, then optional delimiter/right bracket
    m = re.search(
        r'(?:^|[\s。？）\)\n])'
        r'[（(]?\s*[Aa]\s*[）)]?'
        r'(?:[:：\.、．)）])?'
        r'\s*\S',
        question_text,
    )
    if not m:
        return question_text, ''

    # Options start right after the separator character before the option marker
    opt_pos = m.start() + 1
    rest = question_text[opt_pos:]

    # Verify it really looks like options: need at least a B/b marker too
    if not re.search(r'(?:^|\s)[（(]?\s*[Bb]\s*[）)]?(?:[:：\.、．)）])?', rest):
        return question_text, ''

    stem = question_text[:opt_pos].strip()
    options = question_text[opt_pos:].strip()
    return stem, options


def _parse_batch_response(text: str) -> list[dict]:
    """Parse LLM batch output into list of {question, answer} dicts."""
    results = []
    # Pattern: 【题号】N 【题干】... 【答案】...
    pattern = re.compile(
        r'【题号】\s*(\d+)\s*【题干】\s*(.+?)\s*【答案】\s*(.+?)(?=【题号】|\Z)',
        re.DOTALL,
    )
    for m in pattern.finditer(text):
        answer = m.group(3).strip()
        # Strip only trailing lines that start with a question number
        # (e.g. "7. next question..." bleeding into this answer).
        # Must be at line start, so it won't touch "附图2.1" inside answer text.
        answer = re.sub(r'\n\s*\d+[\.、．)]\s*.+$', '', answer, flags=re.DOTALL)
        results.append({
            "question": m.group(2).strip(),
            "answer": answer,
            "question_id": m.group(1),
        })
    return results


def _elapsed(start: float) -> str:
    sec = int(time.time() - start)
    return f"{sec // 60}:{sec % 60:02d}"


# ── Chapter detection ──────────────────────────────────────────────────────

# Standalone image line: likely a chapter/section separator
_CHAPTER_IMAGE_RE = re.compile(
    r'^\s*!\[(?:图片|公式)\]\([^)]+\)\s*$',
    re.MULTILINE,
)

# Section headers that should NOT be treated as questions
_SECTION_HEADER_RE = re.compile(
    r'^\s*'
    r'(?:第[一二三四五六七八九十\d]+章\s*)?'  # optional "第X章" prefix
    r'[一二三四五六七八九十\d]*'
    r'[、．\.)\s]*'
    r'(?:选择题|判断题|问答题|简答题|综合题|简答|问答|填空(?:题)?|参考答案)',
    re.MULTILINE,
)

# Chapter header text
_SUB_ITEM_RE = re.compile(r'^(?:\(\d+\)|\d+[)）])\s*', re.MULTILINE)
_BARE_NUM_HEADER_RE = re.compile(r'^\d+[\.、．]\s*')  # "1．", "2." etc — potential sub-header
_SUB_SEQ_LEAD_RE = re.compile(r'^1\s*[\.、．]\s*\S')  # "1、xxx" — first in a sub-numbering sequence
_SUB_SEQ_FOLL_RE = re.compile(r'^(\d+)\s*[\.、．]\s*\S')  # "2、xxx" — follower in sub-numbering sequence
_STRIP_MARKUP_RE = re.compile(r'!\[.*?\]\(.*?\)|\$\$.*?\$\$|<[^>]+>')  # images, formulas, HTML


def _fingerprint(text: str, length: int = 100) -> str:
    """Strip markup/images and return first `length` chars for dedup comparison."""
    return _STRIP_MARKUP_RE.sub('', text).strip()[:length]


def _extract_leading_number(item: str) -> int | None:
    """Extract the leading Arabic question number from an item. Returns None if no number."""
    first_line = item.strip().split('\n')[0]
    m = re.match(r'^\(?(\d+)\)?\s*[、．.：:\s]', first_line)
    if m:
        return int(m.group(1))
    return None


def _merge_sub_items(items: list[str]) -> list[str]:
    """Merge sub-items like (1), (2), 1), 1）back into their parent question.

    Also merges sub-questions that restart numbering from 1 within a parent
    question (e.g. parent Q1 followed by sub-Qs also numbered 1, 2, 3...).
    Empty strings act as section-boundary sentinels that reset merging state.
    """
    # Pass 1: merge explicit sub-item markers — (1), 1), 1）and empty-number headers
    merged: list[str] = []
    for item in items:
        if item == '':
            # Section boundary — close current merge group
            merged.append('')
            continue
        first_line = item.strip().split('\n')[0]
        if merged and merged[-1] != '' and _SUB_ITEM_RE.match(first_line):
            merged[-1] = merged[-1] + '\n' + item
        elif merged and merged[-1] != '' and _BARE_NUM_HEADER_RE.match(first_line):
            text_only = _STRIP_MARKUP_RE.sub('', item).strip()
            if not text_only or len(text_only) < 10:
                merged[-1] = merged[-1] + '\n' + item
            else:
                merged.append(item)
        else:
            merged.append(item)

    # Pass 2: merge sub-questions that restart numbering from 1 within a parent.
    # After detecting restart at 1, merge items while their numbers increase
    # monotonically (forming a sub-sequence).  Stop when the number decreases
    # or stays the same — that starts the next parent question.
    # Section sentinels ('') reset the merging state.
    if len(merged) < 2:
        return [x for x in merged if x != '']

    result: list[str] = []
    i = 0
    while i < len(merged):
        if merged[i] == '':
            i += 1
            continue
        result.append(merged[i])
        parent_num = _extract_leading_number(merged[i])
        if parent_num is not None and parent_num > 0:
            j = i + 1
            if j < len(merged) and merged[j] != '':
                next_num = _extract_leading_number(merged[j])
                if next_num == 1:
                    # Sub-sequence detected — merge while numbers increase
                    sub_parts: list[str] = []
                    prev_sub_num = 0
                    while j < len(merged):
                        if merged[j] == '':
                            break
                        j_num = _extract_leading_number(merged[j])
                        if j_num is None or j_num <= prev_sub_num:
                            break  # number stalled or reset — next parent
                        prev_sub_num = j_num
                        sub_parts.append(merged[j])
                        j += 1
                    if sub_parts:
                        result[-1] = result[-1] + '\n' + '\n'.join(sub_parts)
                    i = j
                    continue
                elif next_num == parent_num:
                    # Duplicate number — a sub-item continuation (e.g. Q2's "2、Y)")
                    # Merge just this one item, then move on.
                    result[-1] = result[-1] + '\n' + merged[j]
                    i = j + 1
                    continue
                elif next_num > 1 and next_num < parent_num:
                    # Small number after large parent — likely sub-sequence where
                    # Pass 1 already consumed the "1)" marker.  E.g. Q5 has "1)"
                    # merged by Pass 1, then "2、" appears as next item.
                    # Only merge this single item (not a monotonic sequence —
                    # real questions follow with large numbers like 6, 7, 8).
                    if _SUB_ITEM_RE.search(result[-1]):
                        result[-1] = result[-1] + '\n' + merged[j]
                        i = j + 1
                        continue
        i += 1

    return result


_CHAPTER_TEXT_RE = re.compile(
    r'(?:^|\n)\s*第[一二三四五六七八九十\d]+章',
    re.MULTILINE,
)


def _find_chapter_by_name(chapters: list[str], keyword: str) -> int | None:
    """Find the index of a chapter whose content contains the given keyword near the start."""
    for i, ch in enumerate(chapters):
        if keyword in ch.strip()[:150]:
            return i
    return None


def _find_chapter_boundaries(text: str) -> list[int]:
    """Find chapter boundaries where question numbering resets.

    A real chapter boundary occurs when:
    - A standalone image line is followed by question number 1 (reset)
    - OR a text chapter header like "第X章" is found

    Inline formula/figure images inside questions are NOT chapter boundaries
    because they are followed by higher question numbers, not a reset to 1.
    """
    boundaries = [0]

    # Standalone images: only treat as chapter boundary if followed by question 1
    for m in _CHAPTER_IMAGE_RE.finditer(text):
        pos = m.start()
        after = text[m.end():m.end() + 80]  # 80-char window — real boundaries have "1." nearby
        # Question numbering reset: followed by "1." / "1、" not "1)" (sub-questions)
        m1 = re.search(r'(?:^|\n)\s*1\s*[\.、．]\s*\S', after)
        if m1:
            # Verify no other question numbers appear before this "1."
            before = after[:m1.start()]
            if not re.search(r'(?:^|\n)\s*\d+\s*[\.、．]\s*\S', before):
                boundaries.append(pos)

    # Text-based chapter headers
    for m in _CHAPTER_TEXT_RE.finditer(text):
        boundaries.append(m.start())

    boundaries = sorted(set(boundaries))
    # Classify boundaries: text-based (第X章) vs image-based
    text_boundaries = set()
    for m in _CHAPTER_TEXT_RE.finditer(text):
        text_boundaries.add(m.start())

    # Filter: keep all text-based boundaries; keep image-based boundaries
    # only if they are not very close to a text-based boundary
    merged: list[int] = []
    for b in boundaries:
        if b in text_boundaries:
            merged.append(b)
        else:
            # Image boundary: only keep if it's far enough from any text boundary
            too_close = any(abs(b - tb) < 200 for tb in text_boundaries)
            if not too_close:
                merged.append(b)
    return merged


def _split_into_chapters(text: str) -> list[str]:
    boundaries = _find_chapter_boundaries(text)
    if len(boundaries) <= 1:
        return [text.strip()] if text.strip() else []

    chapters = []
    for i, start in enumerate(boundaries):
        end = boundaries[i + 1] if i + 1 < len(boundaries) else len(text)
        ch = text[start:end].strip()
        if ch:
            chapters.append(ch)
    return chapters


# ── Chunking ─────────────────────────────────────────────────────────────

# Patterns for question-number starts: "6.", "(6)", "6、", "6．", "6）", "六、", etc.
_Q_NUM_RE = re.compile(
    r'(?:^|\n)(?='
    r'(?:\(\d+\)\s*\S)|'             # (1) (2)
    r'(?:\d+[\.、．)）：]\s*\S)|'    # 1. 1、 1． 1) 1） 1： 1:
    r'(?:\d+\s{2,}\S)|'              # 1  (bare number + 2+ spaces)
    r'(?:[一二三四五六七八九十]+[、．\.)]\s*\S)'  # 一、 二.
    r')',
    re.MULTILINE,
)


def _split_by_questions(text: str) -> list[str]:
    """Split text at question boundaries, filtering section headers."""
    matches = list(_Q_NUM_RE.finditer(text))
    if len(matches) < 2:
        items = [text.strip()] if text.strip() else []
        return _merge_sub_items([x for x in items if not _SECTION_HEADER_RE.match(x.strip().split('\n')[0])])

    questions = []
    # Capture text before the first match (e.g. unnumbered fill-in-the-blank
    # sections at the start of a chapter)
    pre_text = text[:matches[0].start()].strip()
    if pre_text and len(pre_text) > 20:
        questions.append(pre_text)

    last_section_boundary = False
    for i, m in enumerate(matches):
        start = m.start()
        if i > 0 and text[start] == '\n':
            start += 1
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        q = text[start:end].strip()
        if not q:
            continue
        first_line = q.split('\n')[0].strip()
        if _SECTION_HEADER_RE.match(first_line):
            # Insert a sentinel to prevent cross-section merging
            if questions and not last_section_boundary:
                questions.append('')
                last_section_boundary = True
            continue
        last_section_boundary = False
        questions.append(q)
    return _merge_sub_items(questions)


def _chunk_text(text: str, chunk_size: int) -> list[str]:
    """Split text into chunks at question boundaries, respecting max size.

    Each question stays intact; when the accumulated size reaches chunk_size,
    the current group is emitted and a new group starts.  No overlap is needed
    because questions are never split across chunks.
    """
    questions = _split_by_questions(text)
    if not questions:
        return []

    chunks = []
    buf: list[str] = []
    buf_len = 0

    for q in questions:
        q_len = len(q) + 1  # +1 for the joining newline
        if buf and buf_len + q_len > chunk_size:
            chunks.append('\n'.join(buf))
            buf = []
            buf_len = 0
        buf.append(q)
        buf_len += q_len

    if buf:
        chunks.append('\n'.join(buf))

    return chunks


# ── Answer pre-parsing ────────────────────────────────────────────────────

# Matches section headers
_SECTION_RE = re.compile(
    r'(?:^|\n)'
    r'(?:第[一二三四五六七八九十\d]+章\s*)?'  # optional "第X章" prefix
    r'([一二三四五六七八九十\d]+)?'             # group 1: optional section number
    r'[、．.\s]*'
    # Short-form keywords (简答, 问答) must be at end of line to avoid
    # matching inline answer text like "2、简答：异类原子..."
    r'(选择题|判断题|问答题|简答题|综合题|参考答案|填空'
    r'|(?:简答|问答)(?=\s*\n|\s*$))',        # group 2: section type
    re.MULTILINE,
)
# Matches ranged answer lines: "1-10. ABC BAAACBB" or "31-40 CBADCADACB"
_RANGE_RE = re.compile(
    r'(?:^|\n)\s*(\d+)\s*[-–—]\s*(\d+)\s*[\.、．)\s]\s*([^\n]+)',
    re.MULTILINE,
)
# Matches single question answer: "1.  ..." or "1、" at the start
_SINGLE_Q_RE = re.compile(
    # fullwidth/comma always safe; ASCII "." only if not a decimal number
    # (e.g. "13.860℃" is Q13 with answer starting "860℃", not decimal 13.860)
    # Also matches bare number + 2+ spaces (e.g. "2  表面" in answer docs)
    r'(?:^|\n)\s*(\d+)'
    r'(?:'
    r'\s*[、．：]'
    r'|\s*\.(?!\d+(?:\.\d+)?(?:[eE][+-]?\d+)?(?:[\s,;，；。、）\)%℃°]|$))'
    r'|\s{2,}'
    r')',
    re.MULTILINE,
)
# Matches answer headers in 问答/简答 sections: "1、<u>解答：</u>" or "2、解答："
_Q_ANSWER_HEADER_RE = re.compile(
    r'(?:^|\n)\s*(\d+)\s*[、．.：]\s*(?:<u>)?(?:解答|简答)[：:](?:</u>)?',
    re.MULTILINE,
)


def _parse_mc_answers(text: str, start: int, end: int) -> dict[int, str]:
    """Parse compressed answer text like 'ABC BAAACBB' or 'B B A A B C' into {qnum: letter}."""
    # Remove spaces, commas, Chinese punctuation
    cleaned = re.sub(r'[\s,，、]+', '', text)
    # Keep only A-D letters (case insensitive)
    letters = re.findall(r'[A-Da-d]', cleaned)
    result: dict[int, str] = {}
    for i, letter in enumerate(letters):
        q_num = start + i
        if q_num > end:
            break
        result[q_num] = letter.upper()
    return result


def _parse_tf_answers(text: str, start: int, end: int) -> dict[int, str]:
    """Parse compressed true/false answer text like '错，错，对，错' into {qnum: 对/错}."""
    items = re.split(r'[,，、\s]+', text.strip())
    items = [x for x in items if x in ('对', '错', '√', '×', 'T', 'F')]
    result: dict[int, str] = {}
    for i, item in enumerate(items):
        q_num = start + i
        if q_num > end:
            break
        result[q_num] = item
    return result


def _preparse_answer_doc(answer_md: str) -> dict[str, dict[int, str]]:
    """Pre-parse answer document into structured {section: {qnum: answer}}.

    Handles:
      - Compressed choice ranges:  "1-10. ABC BAAACBB"
      - Compressed TF ranges:      "1-10. 错，错，对，..."
      - Essay questions with full text

    Returns a dict keyed by section name (选择题/判断题/问答题), each value is
    {question_number: answer_text}.  Question numbers start from 1 within each
    section (matching how they appear in the question document).
    """
    if not answer_md or not answer_md.strip():
        return {}

    # Locate sections
    sections: list[tuple[str, int, int]] = []  # (section_type, start_pos, end_pos)
    sec_matches = list(_SECTION_RE.finditer(answer_md))
    for i, m in enumerate(sec_matches):
        s_type = m.group(2)
        if s_type in ('简答', '简答题', '问答', '问答题', '综合题', '参考答案'):
            s_type = '问答题'
        s_start = m.end()
        # Use the start of the next section header as boundary (no nl backup —
        # that would cut off content before the final newline of this section)
        s_end = sec_matches[i + 1].start() if i + 1 < len(sec_matches) else len(answer_md)
        sections.append((s_type, s_start, s_end))

    result: dict[str, dict[int, str]] = {}

    # Capture unstructured text before the first section header
    # (e.g. fill-in-the-blank or numbered answers at the start of a chapter)
    if sec_matches:
        pre_text = answer_md[:sec_matches[0].start()].strip()
        if pre_text and len(pre_text) > 20:
            # Try splitting by question numbers (e.g. "1、", "2、")
            single_matches = list(_SINGLE_Q_RE.finditer(pre_text))
            if len(single_matches) >= 2:
                result['预习题'] = {}
                for j, sm in enumerate(single_matches):
                    q_num = int(sm.group(1))
                    if q_num == 0:
                        continue
                    q_start = sm.end()
                    q_end = single_matches[j + 1].start() if j + 1 < len(single_matches) else len(pre_text)
                    q_text = pre_text[q_start:q_end].strip()
                    if q_text:
                        result['预习题'][q_num] = q_text
            else:
                result['预习题'] = {1: pre_text}

    if not sections:
        # Fallback: no section headers found, treat entire text as 问答题
        result['问答题'] = {}
        single_matches = list(_SINGLE_Q_RE.finditer(answer_md))
        for j, sm in enumerate(single_matches):
            q_num = int(sm.group(1))
            if q_num == 0:
                continue
            q_start = sm.end()
            q_end = single_matches[j + 1].start() if j + 1 < len(single_matches) else len(answer_md)
            q_text = answer_md[q_start:q_end].strip()
            result['问答题'][q_num] = q_text
        return result

    offset_map: dict[str, int] = {}  # tracks per-section question numbering

    for s_type, s_start, s_end in sections:
        section_text = answer_md[s_start:s_end]

        if s_type == '填空':
            # 填空 section: extract sub-items (1), 2), etc.) individually
            if '填空题' not in result:
                result['填空题'] = {}
            sms = list(_SINGLE_Q_RE.finditer(section_text))
            for j, sm in enumerate(sms):
                q_num = int(sm.group(1))
                if q_num == 0:
                    continue
                q_end = sms[j + 1].start() if j + 1 < len(sms) else len(section_text)
                item_text = section_text[sm.end():q_end].strip()
                result['填空题'][q_num] = item_text
            continue

        if s_type not in result:
            result[s_type] = {}
            offset_map[s_type] = 1  # start from 1 within each section

        section_text = answer_md[s_start:s_end]

        # Try ranged patterns first
        range_matches = list(_RANGE_RE.finditer(section_text))
        if range_matches:
            for rm in range_matches:
                r_start = int(rm.group(1))
                r_end = int(rm.group(2))
                tail = rm.group(3).strip()
                if s_type == '选择题':
                    parsed = _parse_mc_answers(tail, r_start, r_end)
                elif s_type == '判断题':
                    parsed = _parse_tf_answers(tail, r_start, r_end)
                else:
                    parsed = {}
                result[s_type].update(parsed)
        else:
            # Single-question format (essay questions)
            # For 问答/简答, use answer-header markers ("解答：") to avoid
            # splitting on sub-item numbers like "2）" or "2、" inside answers.
            if s_type == '问答题':
                section_text = re.sub(r'</?u>', '', section_text)
                header_matches = list(_Q_ANSWER_HEADER_RE.finditer(section_text))
                if header_matches:
                    for j, sm in enumerate(header_matches):
                        q_num = int(sm.group(1))
                        q_start = sm.end()
                        q_end = header_matches[j + 1].start() if j + 1 < len(header_matches) else len(section_text)
                        q_text = section_text[q_start:q_end].strip()
                        result[s_type][q_num] = q_text
                else:
                    # Fallback: no 解答 markers, use standard splitting
                    single_matches = list(_SINGLE_Q_RE.finditer(section_text))
                    for j, sm in enumerate(single_matches):
                        q_num = int(sm.group(1))
                        if q_num == 0:
                            continue
                        q_start = sm.end()
                        q_end = single_matches[j + 1].start() if j + 1 < len(single_matches) else len(section_text)
                        q_text = section_text[q_start:q_end].strip()
                        result[s_type][q_num] = q_text
            else:
                single_matches = list(_SINGLE_Q_RE.finditer(section_text))
                for j, sm in enumerate(single_matches):
                    q_num = int(sm.group(1))
                    if q_num == 0:
                        continue  # skip "0." matches within decimal numbers like "0.4"
                    q_start = sm.end()
                    q_end = single_matches[j + 1].start() if j + 1 < len(single_matches) else len(section_text)
                    q_text = section_text[q_start:q_end].strip()
                    result[s_type][q_num] = q_text

    return result


def _format_preparsed_answers(parsed: dict[str, dict[int, str]]) -> str:
    """Format pre-parsed answers into a compact string for the LLM prompt."""
    lines: list[str] = []
    section_order = ['选择题', '判断题', '填空题', '问答题', '预习题']
    for s_type in section_order:
        if s_type not in parsed:
            continue
        lines.append(f"## {s_type}答案（已逐题展开）")
        for q_num in sorted(parsed[s_type].keys()):
            ans = parsed[s_type][q_num]
            lines.append(f"{q_num}. {ans}")
        lines.append("")
    return "\n".join(lines).strip()


def _get_answer_chunk(answer_md: str, q_chunks: list[str], idx: int) -> str:
    """Return a proportional window of the answer document for a question chunk.

    The window is centered on the proportional position of this chunk within
    the question document. Edge chunks (first/last) are expanded to cover
    the start/end of the answer document to avoid missing answers.
    """
    if not answer_md.strip():
        return "（无参考答案）"

    a_len = len(answer_md)
    total_q = len(q_chunks)

    if total_q == 1:
        return answer_md.strip()

    # First chunk: start at 0; last chunk: end at a_len
    if idx == 0:
        start = 0
        end = min(a_len, int(a_len * (idx + 1) / total_q + a_len * A_WINDOW_RATIO / 2))
    elif idx == total_q - 1:
        end = a_len
        start = max(0, int(a_len * idx / total_q - a_len * A_WINDOW_RATIO / 2))
    else:
        center = int(a_len * idx / max(total_q, 1))
        half = int(a_len * A_WINDOW_RATIO / 2)
        start = max(0, center - half)
        end = min(a_len, center + half)

    # Snap to newlines
    if start > 0:
        nl = answer_md.rfind('\n', 0, start)
        if nl > 0:
            start = nl + 1
    if end < a_len:
        nl = answer_md.find('\n', end)
        if nl > 0:
            end = nl

    return answer_md[start:end].strip()


# ── main entry point ─────────────────────────────────────────────────────

def _process_one_chapter(
    question_md: str,
    answer_md: str,
    chapter_idx: int,
    total_chapters: int,
    cancel_check,
    log: list[str],
    progress_callback,
    result_callback,
    t0: float,
    batch_offset: int,
    total_batches: int,
) -> tuple[list[dict], int]:
    """Process one chapter: pre-parse its answers, chunk its questions, call LLM.
    Returns (llm_results, batch_count, parsed_answers)."""
    ch_label = f"第{chapter_idx+1}章" if total_chapters > 1 else ""
    if ch_label:
        log.append(f"[{_elapsed(t0)}] {ch_label} 预解析答案...")
    parsed_answers = _preparse_answer_doc(answer_md)
    preparsed_str = _format_preparsed_answers(parsed_answers)
    if parsed_answers:
        log.append(f"[{_elapsed(t0)}]   答案: {' '.join(f'{k}{len(v)}题' for k, v in parsed_answers.items())}")

    q_chunks = _chunk_text(question_md, Q_CHUNK_CHARS)
    chapter_batches = len(q_chunks)
    n_questions = len(_split_by_questions(question_md))
    if ch_label:
        log.append(f"[{_elapsed(t0)}]   题目: {n_questions} 道题，{chapter_batches} 个批次")

    results: list[dict] = []
    seen: set[str] = set()

    for idx, q_chunk in enumerate(q_chunks):
        if cancel_check and cancel_check():
            raise CancelledError("用户取消转换")

        current = batch_offset + idx + 1
        nq = len(_split_by_questions(q_chunk))
        if total_chapters > 1:
            log.append(f"[{_elapsed(t0)}] 批次 {current}/{total_batches}（{ch_label}，~{nq} 题）...")
        else:
            log.append(f"[{_elapsed(t0)}] 批次 {current}/{total_batches}（{len(q_chunk)} 字符，~{nq} 题）...")

        if progress_callback:
            progress_callback(current, total_batches)

        user_msg = BATCH_TEMPLATE.format(
            questions=q_chunk,
            preparsed_answers=preparsed_str if preparsed_str else "（无参考答案）",
        )

        try:
            raw = _call_deepseek(BATCH_SYSTEM, user_msg, max_tokens=8192)
            batch_results = _parse_batch_response(raw)
            for pair in batch_results:
                stem, opts = _split_stem_options(pair["question"])
                pair["question"] = stem
                pair["options"] = opts
                key = pair["question"][:60]
                if key not in seen:
                    seen.add(key)
                    results.append(pair)
                    if result_callback:
                        result_callback(pair)
            log.append(f"[{_elapsed(t0)}]   识别到 {len(batch_results)} 道题")
        except Exception as e:
            log.append(f"[{_elapsed(t0)}]   LLM 失败: {e}")

    return results, chapter_batches, parsed_answers


def _post_process_chapter(
    results: list[dict], question_md: str,
    parsed_answers: dict[str, dict[int, str]] | None = None,
) -> list[dict]:
    """Align LLM results with source questions, replace text, fill missing.

    Strategy:
    1. Ground-truth by number (gt_by_num): primary source — pre-parsed from
       the A doc. Used when available and the number is not flagged for drift
       or collision.
    2. Drift detection: if the LLM assigned gt_by_num[q]'s answer text to a
       different question number, gt_by_num[q] is skipped (likely shifted).
    3. LLM positional fallback: for questions where gt_by_num is missing or
       flagged, use the LLM's answer at the matching position.
    """
    # Build ground truth: by number and by text fingerprint
    gt_by_num: dict[int, str] = {}
    gt_by_text: dict[str, str] = {}  # fingerprint (stripped, first 100 chars) → full answer text
    if parsed_answers:
        seq = 1
        # Explicit section order matching document structure
        for s_type in ('预习题', '选择题', '判断题', '填空题', '问答题'):
            section_answers = parsed_answers.get(s_type)
            if section_answers:
                for qnum in sorted(section_answers.keys()):
                    answer_text = section_answers[qnum]
                    gt_by_num[seq] = answer_text
                    gt_by_text[_fingerprint(answer_text)] = answer_text
                    seq += 1

    # Build LLM answer map: question_id → answer text
    llm_map: dict[int, str] = {}
    for pair in results:
        qid = int(pair.get("question_id", 0))
        if qid > 0:
            llm_map[qid] = pair.get("answer", "")

    # Detect numbering drift: answers in gt_by_num that the LLM assigned
    # to a DIFFERENT question number. Only trust the reassignment if ALL
    # claiming questions' own gt entries are ALSO drifted (bidirectional
    # consistent shift), forming a closed reassignment chain.
    drift_keys: set[int] = set()
    drift_candidates: dict[int, list[int]] = {}  # gt_qn → [claiming llm_qn]
    for llm_qn, llm_answer in llm_map.items():
        llm_key = _fingerprint(llm_answer)
        if llm_key in gt_by_text:
            for gt_qn, gt_answer in gt_by_num.items():
                if _fingerprint(gt_answer) == llm_key and gt_qn != llm_qn:
                    drift_candidates.setdefault(gt_qn, []).append(llm_qn)

    # Fixpoint: keep only candidates where every claiming question that HAS
    # its own gt entry ALSO lost it (is also a drift candidate).
    drift_keys = set(drift_candidates.keys())
    changed = True
    while changed:
        changed = False
        for gt_qn in list(drift_keys):
            for c in drift_candidates[gt_qn]:
                if c in gt_by_num and c not in drift_keys:
                    drift_keys.discard(gt_qn)
                    changed = True
                    break

    # Detect answer collisions: same gt answer text claimed by LLM for
    # multiple source questions, where one has a different gt entry.
    # This happens when A-doc numbering skips questions, causing a false
    # match at the same number for a different question.
    collision_keys: set[int] = set()
    for gt_qn, gt_answer in gt_by_num.items():
        gt_key = _fingerprint(gt_answer)
        claimants = [q for q, a in llm_map.items() if _fingerprint(a) == gt_key]
        if len(claimants) > 1:
            # Same answer given to multiple questions — check for conflict
            for c in claimants:
                if c != gt_qn and c in gt_by_num and _fingerprint(gt_by_num[c]) != gt_key:
                    collision_keys.add(gt_qn)

    source_qs = _split_by_questions(question_md)

    # Collect confident LLM answers by position
    confident_by_pos: dict[int, str] = {}
    for i, r in enumerate(results):
        ans = r.get("answer", "").strip()
        if ans and ans != "（未找到答案）":
            confident_by_pos[i] = ans

    chapter_results: list[dict] = []
    for i, src_q in enumerate(source_qs):
        qn = i + 1
        stem, opts = _split_stem_options(src_q)
        answer = "（未找到答案）"

        # Primary: ground-truth by number (pre-parsed from A doc).
        # When the A doc is parsed correctly, gt_by_num is the most reliable.
        gt = gt_by_num.get(qn)
        if gt and qn not in drift_keys and qn not in collision_keys:
            answer = gt

        # Fallback: LLM positional result (handles numbering gaps / extra questions)
        if answer == "（未找到答案）" and i in confident_by_pos:
            answer = confident_by_pos[i]

        chapter_results.append({
            "question": stem,
            "options": opts,
            "answer": answer,
            "question_id": str(qn),
        })

    return chapter_results


def process_chapter(
    question_md: str,
    answer_md: str,
    chapter_idx: int = 0,
    total_chapters: int = 1,
    cancel_check: Callable[[], bool] | None = None,
    log: list[str] | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
    result_callback: Callable[[dict], None] | None = None,
) -> list[dict]:
    """Process a single chapter end-to-end and return structured Q&A pairs.

    Handles answer pre-parsing, LLM chunking/calling, source-text replacement,
    question_id assignment, and missing-answer filling.  Test scripts and
    single-chapter uploads should use this entry point.
    """
    if log is None:
        log = []

    t0 = time.time()

    results, _, parsed_answers = _process_one_chapter(
        question_md, answer_md, chapter_idx, total_chapters,
        cancel_check, log, progress_callback, result_callback,
        t0, 0, 1,
    )

    return _post_process_chapter(results, question_md, parsed_answers)


def process_exam(
    question_md: str,
    answer_md: str,
    cancel_check: Callable[[], bool] | None = None,
    log: list[str] | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
    result_callback: Callable[[dict], None] | None = None,
) -> tuple[list[dict], list[str]]:
    if log is None:
        log = []

    t0 = time.time()

    # Detect chapter boundaries from standalone images and text headers
    q_chapters = _split_into_chapters(question_md)
    a_chapters = _split_into_chapters(answer_md) if answer_md.strip() else []
    n_chapters = max(len(q_chapters), len(a_chapters), 1)

    if n_chapters > 1:
        log.append(f"[{_elapsed(t0)}] 检测到 {n_chapters} 个章节（通过分隔图片/标题），逐章匹配处理")

    # Calculate total batches across all chapters
    total_batches = 0
    for q_ch in q_chapters:
        total_batches += len(_chunk_text(q_ch, Q_CHUNK_CHARS))

    if total_batches == 0:
        log.append(f"[{_elapsed(t0)}] 未识别到任何题目")
        return [], log

    total_questions = sum(len(_split_by_questions(q)) for q in q_chapters)
    log.append(f"[{_elapsed(t0)}] 共 {total_questions} 道题，分 {total_batches} 个批次处理")

    all_results: list[dict] = []
    batch_offset = 0

    for ch_idx, q_ch in enumerate(q_chapters):
        if cancel_check and cancel_check():
            log.append(f"[{_elapsed(t0)}] 用户取消")
            raise CancelledError("用户取消转换")

        # Match A chapter by name (first-line keyword), fall back to index
        a_ch = a_chapters[ch_idx] if ch_idx < len(a_chapters) else answer_md
        if a_chapters:
            # Extract chapter number keyword like "第一章" or "第十章"
            q_first = q_ch.strip().split('\n')[0]
            ch_match = re.search(r'第[一二三四五六七八九十]+章', q_first)
            if ch_match:
                match_idx = _find_chapter_by_name(a_chapters, ch_match.group())
                if match_idx is not None:
                    a_ch = a_chapters[match_idx]

        results, batches, parsed_answers = _process_one_chapter(
            q_ch, a_ch, ch_idx, n_chapters,
            cancel_check, log, progress_callback, result_callback,
            t0, batch_offset, total_batches,
        )
        chapter_results = _post_process_chapter(results, q_ch, parsed_answers)
        all_results.extend(chapter_results)
        batch_offset += batches

    if progress_callback:
        progress_callback(total_batches, total_batches)

    log.append(f"[{_elapsed(t0)}] 全部完成，共 {len(all_results)} 道题，总耗时 {time.time()-t0:.0f}s")
    return all_results, log


def process_combined(
    full_md: str,
    cancel_check: Callable[[], bool] | None = None,
    log: list[str] | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
    result_callback: Callable[[dict], None] | None = None,
) -> tuple[list[dict], list[str]]:
    if log is None:
        log = []

    t0 = time.time()
    log.append(f"[{_elapsed(t0)}] 开始处理合并文档，总长 {len(full_md)} 字符")

    answer_match = re.search(r'(?:第[一二三四五六七八九十]+章\s*)?参\s*考\s*答\s*案', full_md)
    if not answer_match:
        log.append(f"[{_elapsed(t0)}] 未找到「参考答案」标记")
        q_chunks = _chunk_text(full_md, Q_CHUNK_CHARS)
        total_batches = len(q_chunks)
        all_results = []
        for idx, qc in enumerate(q_chunks):
            if cancel_check and cancel_check():
                raise CancelledError("用户取消转换")
            current = idx + 1
            log.append(f"[{_elapsed(t0)}] 批次 {current}/{total_batches}（{len(qc)} 字符）...")
            if progress_callback:
                progress_callback(current, total_batches)
            raw = _call_deepseek(BATCH_SYSTEM, BATCH_TEMPLATE.format(questions=qc, preparsed_answers="（无参考答案）"), max_tokens=8192)
            batch_results = _parse_batch_response(raw)
            for pair in batch_results:
                stem, opts = _split_stem_options(pair["question"])
                pair["question"] = stem
                pair["options"] = opts
                all_results.append(pair)
                if result_callback:
                    result_callback(pair)
            log.append(f"[{_elapsed(t0)}]   识别到 {len(batch_results)} 道题")
        if progress_callback:
            progress_callback(total_batches, total_batches)
        log.append(f"[{_elapsed(t0)}] 完成，共 {len(all_results)} 道题")
        return all_results, log

    split_pos = answer_match.start()
    line_start = full_md.rfind('\n', 0, split_pos)
    split_pos = line_start + 1 if line_start >= 0 else 0

    return process_exam(
        full_md[:split_pos].strip(),
        full_md[split_pos:].strip(),
        cancel_check, log, progress_callback, result_callback,
    )


# ── Interleaved Q&A parsing (题后附答案) ──────────────────────────────────

_IL_SECTION_RE = re.compile(
    r'(?:^|\n)([一二三四五六七八九十]+)、\s*'
    r'([^\n]+)\n'
)

_Q_NUM_RE = re.compile(r'(?:^|\n)\s*(\d+)[．.、]\s*')

_ANSWER_MARKER_RE = re.compile(r'【答案(?:解析)?】[：:]?|\n?答[：:]|\n?解答[：:]|(?:^|\n)解[：:]')


# Strip trailing metadata markers from options (【考查重点】, 【考点】, etc.)
_META_MARKER_RE = re.compile(r'【(?:考查重点|考点|详解|点评|说明|注|分析|解析)】[：:]?[\s\S]*$')


def _parse_question_body(text: str) -> tuple[str, str, str]:
    """Split a single question block into (question, answer, options).

    Detects answer via 【答案】 or 答： markers.
    Options (A．B．C．D．) are split from the question text.
    """
    m = _ANSWER_MARKER_RE.search(text)
    if not m:
        return text, "", ""

    q_part = text[:m.start()].strip()
    a_part = text[m.end():].strip()

    stem, opts = _split_stem_options(q_part)
    # Clean trailing metadata sections from options
    opts = _META_MARKER_RE.sub('', opts).strip()
    stem = _META_MARKER_RE.sub('', stem).strip()
    return stem, a_part, opts


def _split_section_questions(section_text: str) -> list[str]:
    """Split a section into individual question blocks by question number."""
    matches = list(_Q_NUM_RE.finditer(section_text))
    if not matches:
        return [section_text] if section_text.strip() else []

    parts = []
    # Preserve leading text before the first numbered item (e.g. main question stem)
    leading_end = matches[0].start()
    if leading_end > 0:
        leading = section_text[:leading_end].strip()
        if leading:
            parts.append(leading)
    for i, m in enumerate(matches):
        start = m.start()
        next_start = matches[i + 1].start() if i + 1 < len(matches) else len(section_text)
        parts.append(section_text[start:next_start].strip())
    return parts


def process_interleaved(
    md_text: str,
    cancel_check: Callable[[], bool] | None = None,
    log: list[str] | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
    result_callback: Callable[[dict], None] | None = None,
) -> tuple[list[dict], str | None]:
    """Process a document where each question is immediately followed by its answer.

    Detects section headers (一、选择题, 二、填空题, etc.) and parses
    individual Q&A pairs using 【答案】 / 答： markers. No LLM calls.
    """
    # Split by section headers
    section_matches = list(_IL_SECTION_RE.finditer(md_text))

    if not section_matches:
        # Try as a single section
        sections = [("题目", md_text)]
    else:
        sections = []
        for i, m in enumerate(section_matches):
            sec_type = m.group(2)
            start = m.end()
            end = section_matches[i + 1].start() if i + 1 < len(section_matches) else len(md_text)
            sections.append((sec_type, md_text[start:end].strip()))

    total_sections = len(sections)
    if log:
        log.append(f"检测到 {total_sections} 个题型区域")

    all_pairs: list[dict] = []
    display_count = 0

    for sec_idx, (sec_type, sec_text) in enumerate(sections):
        if cancel_check and cancel_check():
            raise CancelledError()

        if log:
            log.append(f"正在解析{sec_type}...")

        questions = _split_section_questions(sec_text)
        if log:
            log.append(f"  发现 {len(questions)} 道题")

        chinese_num = ['一', '二', '三', '四', '五', '六', '七', '八', '九', '十'][sec_idx] if sec_idx < 10 else str(sec_idx + 1)

        # Handle sections where multiple sub-questions share a single answer block.
        # Use 【答案】 specifically - 答：/解答： can appear in question prompts like "试回答："
        ans_blocks_in_sec = list(re.finditer(r'【答案', sec_text))
        if len(ans_blocks_in_sec) == 1 and len(questions) > 1:
            # Grouped: merge all sub-questions with the shared answer
            m = ans_blocks_in_sec[0]
            # Find the full marker extent (【答案...】[：:]?)
            full_m = _ANSWER_MARKER_RE.search(sec_text, m.start())
            if full_m:
                a_part = sec_text[full_m.end():].strip()
                q_part = sec_text[:full_m.start()].strip()
            else:
                a_part = sec_text[m.end():].strip()
                q_part = sec_text[:m.start()].strip()
            sub_qs = _split_section_questions(q_part) if q_part else questions
            sub_q_texts = []
            main_stem = ""
            sub_opts = ""
            for q in sub_qs:
                starts_with_num = bool(_Q_NUM_RE.match(q))
                q_text = _Q_NUM_RE.sub('', q, count=1).strip()
                stem, opts = _split_stem_options(q_text)
                if opts:
                    sub_opts = opts
                    q_text = stem
                q_text = _META_MARKER_RE.sub('', q_text).strip()
                if not q_text:
                    continue
                if starts_with_num:
                    sub_q_texts.append(f"({len(sub_q_texts) + 1}) {q_text}")
                else:
                    main_stem = q_text

            if main_stem and sub_q_texts:
                sub_q_texts.insert(0, main_stem)
            elif main_stem and not sub_q_texts:
                sub_q_texts.append(main_stem)

            if sub_q_texts:
                display_count += 1
                pair = {
                    "question": "\n".join(sub_q_texts),
                    "answer": a_part,
                    "options": sub_opts,
                    "question_id": f"{chinese_num}-1",
                }
                all_pairs.append(pair)
        else:
            # Standard per-question parsing (each question has its own answer)
            for q_idx, q_block in enumerate(questions):
                if cancel_check and cancel_check():
                    raise CancelledError()

                question_text, answer, options = _parse_question_body(q_block)
                if not question_text.strip():
                    continue

                display_count += 1
                q_text = _Q_NUM_RE.sub('', question_text, count=1).strip()

                pair = {
                    "question": q_text,
                    "answer": answer,
                    "options": options,
                    "question_id": f"{chinese_num}-{q_idx + 1}",
                }
                all_pairs.append(pair)

        if progress_callback:
            progress_callback(sec_idx + 1, total_sections)
        if result_callback:
            for p in all_pairs[-len(questions):] if questions else []:
                if p.get("question") and p.get("answer"):
                    result_callback(p)

    return all_pairs, None
