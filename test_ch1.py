"""Test: process Chapter 2 of 题目3."""
import os, sys, time

soffice_dir = r"C:\Program Files\LibreOffice\program"
if os.path.isdir(soffice_dir) and soffice_dir not in os.environ["PATH"]:
    os.environ["PATH"] = soffice_dir + os.pathsep + os.environ["PATH"]

from converter import convert_to_markdown
from llm_processor import process_exam, _split_into_chapters, _split_by_questions, _chunk_text
from llm_processor import BATCH_SYSTEM, BATCH_TEMPLATE, _call_qwen, _parse_batch_response
from llm_processor import _preparse_answer_doc, _format_preparsed_answers
from excel_builder import build_excel
import db

SESSION_ID = "test-题目3"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs", SESSION_ID)
MEDIA_DIR = os.path.join(OUTPUT_DIR, "media")
os.makedirs(MEDIA_DIR, exist_ok=True)

t0 = time.time()

# Convert and extract Chapter 2
print("1. 转换文档...")
q_md = convert_to_markdown(os.path.join(BASE_DIR, "examples", "题目3.doc"), media_dir=MEDIA_DIR)
a_md = convert_to_markdown(os.path.join(BASE_DIR, "examples", "题目3 - 答案.doc"), media_dir=MEDIA_DIR)

q_chapters = _split_into_chapters(q_md)
a_chapters = _split_into_chapters(a_md)

# After chapter detection fix, Ch2 = idx 1 (both Q and A)
ch2_q = q_chapters[1]
ch2_a = a_chapters[1]

all_questions = _split_by_questions(ch2_q)
ch2_q_text = '\n'.join(all_questions)
print(f"   第2章共 {len(all_questions)} 题: {len(ch2_q_text)} 字符")

# Pre-parse answers
parsed = _preparse_answer_doc(ch2_a)
preparsed_str = _format_preparsed_answers(parsed)
print(f"   预解析答案: { {k: len(v) for k, v in parsed.items()} }")
if parsed:
    for sec, answers in parsed.items():
        for qn in sorted(answers)[:5]:
            print(f"     Q{qn}: {answers[qn][:80]}...")

# Call LLM
print("\n2. LLM 处理...")
user_msg = BATCH_TEMPLATE.format(questions=ch2_q_text, preparsed_answers=preparsed_str)
raw = _call_qwen(BATCH_SYSTEM, user_msg, max_tokens=8192)

print(f"\n3. LLM 原始响应 ({len(raw)} 字符):")
try:
    print(raw)
except UnicodeEncodeError:
    print(raw.encode('utf-8', errors='replace').decode('utf-8', errors='replace'))
print()

qa_pairs = _parse_batch_response(raw)

# Replace LLM question text with original source text (LLM may truncate)
# LLM outputs questions in the same order they appear in the input
for i, pair in enumerate(qa_pairs):
    if i < len(all_questions):
        pair["question"] = all_questions[i]

print(f"4. 解析到 {len(qa_pairs)} 道题:")

for i, pair in enumerate(qa_pairs):
    q_preview = pair["question"][:120].replace("\n", " ")
    a_preview = pair["answer"].replace("\n", "\\n")
    a_imgs = len(__import__('re').findall(r'!\[.*?\]\(.*?\)', pair["answer"]))
    print(f"\n--- 题{i+1} ---")
    print(f"Q: {q_preview}...")
    print(f"A ({len(pair['answer'])} 字符, {a_imgs} 图片): {a_preview[:300]}")

# Append to existing session
print("\n5. 追加到数据库...")
db.init_db()
qa_count_before = len(db.get_qa_pairs(SESSION_ID))
db.insert_qa_pairs(SESSION_ID, qa_pairs)
qa_count_after = len(db.get_qa_pairs(SESSION_ID))
db.update_session_status(SESSION_ID, "completed", qa_count_after)
print(f"   数据库: {qa_count_before} → {qa_count_after} 题")

elapsed = time.time() - t0
print(f"\n=== 完成! {len(qa_pairs)} 题, 耗时 {elapsed:.1f}s ===")
print("http://localhost:8000/exams 查看")