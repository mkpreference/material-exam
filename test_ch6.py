"""Test: process Chapter 6 of 题目3 (Mechanical Properties)."""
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

# Chapter 6: Q idx 6 (mechanical), A idx 4 (mechanical properties answers)
ch6_q = q_chapters[6]
ch6_a = a_chapters[4]

all_questions = _split_by_questions(ch6_q)
print(f"   第6章: {len(all_questions)} 题, {len(ch6_q)} 字符")
for i, q in enumerate(all_questions[:5]):
    print(f"   Q{i+1}: {q[:100]}...")

# Process chapter using system code
print("\n2. LLM 处理...")
qa_pairs = process_chapter(ch6_q, ch6_a)

print(f"3. 解析到 {len(qa_pairs)} 道题:")
for i, pair in enumerate(qa_pairs):
    q_preview = pair["question"][:120].replace("\n", " ")
    a_preview = pair["answer"].replace("\n", "\\n")
    has_no_answer = "（未找到答案）" in pair["answer"] or "(未找到答案)" in pair["answer"]
    status = " ⚠未找到答案" if has_no_answer else ""
    print(f"\n--- 题{i+1}{status} ---")
    print(f"Q: {q_preview}...")
    print(f"A ({len(pair['answer'])} 字符): {a_preview[:200]}")

# Delete old Ch6 entries before inserting new ones
# Ch1-Ch5 = 99 questions, so Ch6 entries start at display_order >= 100
print("\n4. 清理旧Ch6数据...")
db.init_db()
with db.get_db() as conn:
    cur = conn.execute(
        "DELETE FROM qa_pairs WHERE session_id=? AND display_order >= 100",
        (SESSION_ID,)
    )
    deleted = cur.rowcount
    print(f"   删除了 {deleted} 条旧Ch6记录")

print("\n5. 追加到数据库...")
qa_count_before = len(db.get_qa_pairs(SESSION_ID))
db.insert_qa_pairs(SESSION_ID, qa_pairs)
qa_count_after = len(db.get_qa_pairs(SESSION_ID))
db.update_session_status(SESSION_ID, "completed", qa_count_after)
print(f"   数据库: {qa_count_before} → {qa_count_after} 题")

elapsed = time.time() - t0
found = sum(1 for p in qa_pairs if "（未找到答案）" not in p["answer"] and "(未找到答案)" not in p["answer"])
print(f"\n=== 完成! {len(qa_pairs)} 题 (有答案: {found}), 耗时 {elapsed:.1f}s ===")
print("http://localhost:8000/exams 查看")