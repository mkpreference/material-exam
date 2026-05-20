"""Test: process Chapters 2 & 6 of 题目3 into new session test_system."""
import os, sys, time, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

soffice_dir = r"C:\Program Files\LibreOffice\program"
if os.path.isdir(soffice_dir) and soffice_dir not in os.environ["PATH"]:
    os.environ["PATH"] = soffice_dir + os.pathsep + os.environ["PATH"]

from converter import convert_to_markdown
from llm_processor import process_chapter, _split_into_chapters, _split_by_questions
import db

SESSION_ID = "test-system"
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

print(f"   Q文档: {len(q_chapters)} 章, A文档: {len(a_chapters)} 章")

db.init_db()
db.create_session(SESSION_ID, "题目3.doc", "题目3 - 答案.doc", "separate")

# ── Chapter 2: Q idx 1, A idx 1 ──
print("\n" + "="*60)
print("处理第2章 (Q idx 1, A idx 1)...")
ch2_q = q_chapters[1]
ch2_a = a_chapters[1]

all_q2 = _split_by_questions(ch2_q)
print(f"   {len(all_q2)} 题, {len(ch2_q)} 字符")

qa_pairs_2 = process_chapter(ch2_q, ch2_a)
print(f"   解析到 {len(qa_pairs_2)} 道题")

found2 = sum(1 for p in qa_pairs_2 if "（未找到答案）" not in p["answer"] and "(未找到答案)" not in p["answer"])
print(f"   有答案: {found2}, 未找到: {len(qa_pairs_2) - found2}")

for i, pair in enumerate(qa_pairs_2):
    q_preview = pair["question"][:100].replace("\n", " ")
    has_no_answer = "（未找到答案）" in pair["answer"] or "(未找到答案)" in pair["answer"]
    status = " ⚠" if has_no_answer else ""
    print(f"   Q{pair['question_id']}{status}: {q_preview}...")

db.insert_qa_pairs(SESSION_ID, qa_pairs_2)
print(f"   → 数据库: {len(db.get_qa_pairs(SESSION_ID))} 题")

# ── Chapter 6: Q idx 6, A idx 4 ──
print("\n" + "="*60)
print("处理第6章 (Q idx 6, A idx 4)...")
ch6_q = q_chapters[6]
ch6_a = a_chapters[4]

all_q6 = _split_by_questions(ch6_q)
print(f"   {len(all_q6)} 题, {len(ch6_q)} 字符")

qa_pairs_6 = process_chapter(ch6_q, ch6_a)
print(f"   解析到 {len(qa_pairs_6)} 道题")

found6 = sum(1 for p in qa_pairs_6 if "（未找到答案）" not in p["answer"] and "(未找到答案)" not in p["answer"])
print(f"   有答案: {found6}, 未找到: {len(qa_pairs_6) - found6}")

for i, pair in enumerate(qa_pairs_6):
    q_preview = pair["question"][:100].replace("\n", " ")
    has_no_answer = "（未找到答案）" in pair["answer"] or "(未找到答案)" in pair["answer"]
    status = " ⚠" if has_no_answer else ""
    print(f"   Q{pair['question_id']}{status}: {q_preview}...")

db.insert_qa_pairs(SESSION_ID, qa_pairs_6)
total = len(db.get_qa_pairs(SESSION_ID))
db.update_session_status(SESSION_ID, "completed", total)
print(f"   → 数据库: {total} 题")

elapsed = time.time() - t0
print(f"\n=== 完成! {total} 题, 耗时 {elapsed:.1f}s ===")
print("http://localhost:8000/exams 查看")