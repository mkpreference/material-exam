"""Test: process Chapter 7 of 题目3 (Recrystallization)."""
import os, sys, time, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

soffice_dir = r"C:\Program Files\LibreOffice\program"
if os.path.isdir(soffice_dir) and soffice_dir not in os.environ["PATH"]:
    os.environ["PATH"] = soffice_dir + os.pathsep + os.environ["PATH"]

from converter import convert_to_markdown
from llm_processor import process_chapter, _split_into_chapters, _split_by_questions
import db

SESSION_ID = "test-题目3"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs", SESSION_ID)
MEDIA_DIR = os.path.join(OUTPUT_DIR, "media")
os.makedirs(MEDIA_DIR, exist_ok=True)

t0 = time.time()

print("1. 转换文档...")
q_md = convert_to_markdown(os.path.join(BASE_DIR, "examples", "题目3.doc"), media_dir=MEDIA_DIR)
a_md = convert_to_markdown(os.path.join(BASE_DIR, "examples", "题目3 - 答案.doc"), media_dir=MEDIA_DIR)

q_chapters = _split_into_chapters(q_md)
a_chapters = _split_into_chapters(a_md)

# Chapter 7: Q idx 7 (recrystallization), A idx 5 (recrystallization answers)
ch7_q = q_chapters[7]
ch7_a = a_chapters[5]

all_questions = _split_by_questions(ch7_q)
print(f"   第7章: {len(all_questions)} 题, {len(ch7_q)} 字符")
for i, q in enumerate(all_questions[:5]):
    print(f"   Q{i+1}: {q[:100]}...")

# Process chapter using system code
print("\n2. LLM 处理...")
qa_pairs = process_chapter(ch7_q, ch7_a)

print(f"3. 解析到 {len(qa_pairs)} 道题:")
for i, pair in enumerate(qa_pairs):
    q_preview = pair["question"][:120].replace("\n", " ")
    a_preview = pair["answer"].replace("\n", "\\n")
    has_no_answer = "（未找到答案）" in pair["answer"] or "(未找到答案)" in pair["answer"]
    status = " ⚠未找到答案" if has_no_answer else ""
    print(f"\n--- 题{i+1}{status} ---")
    print(f"Q: {q_preview}...")
    print(f"A ({len(pair['answer'])} 字符): {a_preview[:200]}")

# Determine display_order offset: Ch1-Ch6 total questions
print("\n4. 追加到数据库...")
db.init_db()
existing = db.get_qa_pairs(SESSION_ID)
max_order_before = max((p.get("display_order", 0) for p in existing), default=0)
print(f"   现有 {len(existing)} 题, max display_order={max_order_before}")

# Set display_order starting after existing
for i, pair in enumerate(qa_pairs):
    pair["display_order"] = max_order_before + i + 1

db.insert_qa_pairs(SESSION_ID, qa_pairs)
qa_count_after = len(db.get_qa_pairs(SESSION_ID))
db.update_session_status(SESSION_ID, "completed", qa_count_after)
print(f"   数据库: {len(existing)} → {qa_count_after} 题")

elapsed = time.time() - t0
found = sum(1 for p in qa_pairs if "（未找到答案）" not in p["answer"] and "(未找到答案)" not in p["answer"])
print(f"\n=== 完成! {len(qa_pairs)} 题 (有答案: {found}), 耗时 {elapsed:.1f}s ===")
print("http://localhost:8000/exams 查看")