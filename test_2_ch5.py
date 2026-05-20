"""Test: process Chapter 5 of 题目2 (三元合金相图)."""
import os, sys, time, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

soffice_dir = r"C:\Program Files\LibreOffice\program"
if os.path.isdir(soffice_dir) and soffice_dir not in os.environ["PATH"]:
    os.environ["PATH"] = soffice_dir + os.pathsep + os.environ["PATH"]

from converter import convert_to_markdown
from llm_processor import process_chapter, _split_into_chapters, _split_by_questions, _find_chapter_by_name
import db

SESSION_ID = "test-题目2"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs", SESSION_ID)
MEDIA_DIR = os.path.join(OUTPUT_DIR, "media")
os.makedirs(MEDIA_DIR, exist_ok=True)

t0 = time.time()

print("1. 转换文档...")
q_md = convert_to_markdown(os.path.join(BASE_DIR, "examples", "题目2.doc"), media_dir=MEDIA_DIR)
a_md = convert_to_markdown(os.path.join(BASE_DIR, "examples", "题目2-答案.doc"), media_dir=MEDIA_DIR)

q_chapters = _split_into_chapters(q_md)
a_chapters = _split_into_chapters(a_md)

print(f"   Q文档: {len(q_chapters)} 章, A文档: {len(a_chapters)} 章")

# Find Chapter 5 by header text
ch5_q_idx = _find_chapter_by_name(q_chapters, "第五章")
# A doc: find matching chapter
ch5_a_idx = _find_chapter_by_name(a_chapters, "第五章")

if ch5_q_idx is None:
    print("ERROR: 第五章 not found in Q doc!")
    sys.exit(1)
if ch5_a_idx is None:
    print("ERROR: 第五章 not found in A doc!")
    sys.exit(1)

ch5_q = q_chapters[ch5_q_idx]
ch5_a = a_chapters[ch5_a_idx]

all_questions = _split_by_questions(ch5_q)
print(f"   第5章 (Q idx={ch5_q_idx}, A idx={ch5_a_idx}): {len(all_questions)} 题, {len(ch5_q)} 字符")
for i, q in enumerate(all_questions[:5]):
    print(f"   Q{i+1}: {q[:100]}...")

print("\n2. LLM 处理...")
qa_pairs = process_chapter(ch5_q, ch5_a)

print(f"3. 解析到 {len(qa_pairs)} 道题:")
found_count = 0
for i, pair in enumerate(qa_pairs):
    q_preview = pair["question"][:120].replace("\n", " ")
    a_preview = pair["answer"].replace("\n", "\\n")
    has_no_answer = "（未找到答案）" in pair["answer"] or "(未找到答案)" in pair["answer"]
    if not has_no_answer:
        found_count += 1
    status = " ⚠未找到答案" if has_no_answer else ""
    if i < 10 or has_no_answer:
        print(f"\n--- 题{i+1}{status} ---")
        print(f"Q: {q_preview}...")
        print(f"A ({len(pair['answer'])} 字符): {a_preview[:200]}")

print(f"\n4. 追加到数据库...")
db.init_db()
existing = db.get_qa_pairs(SESSION_ID)
max_order_before = max((p.get("display_order", 0) for p in existing), default=0)
print(f"   现有 {len(existing)} 题, max display_order={max_order_before}")

for i, pair in enumerate(qa_pairs):
    pair["display_order"] = max_order_before + i + 1

db.insert_qa_pairs(SESSION_ID, qa_pairs)
qa_count_after = len(db.get_qa_pairs(SESSION_ID))
db.update_session_status(SESSION_ID, "completed", qa_count_after)
print(f"   数据库: {len(existing)} → {qa_count_after} 题")

elapsed = time.time() - t0
print(f"\n=== 完成! {len(qa_pairs)} 题 (有答案: {found_count}), 耗时 {elapsed:.1f}s ===")
print("http://localhost:8000/exams 查看")