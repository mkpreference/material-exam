"""
Parse first 5 questions from 题目1 (multiple choice) and 题目3 (computation).
"""

import sys, os, json, re, shutil
from openai import OpenAI

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import db

QWEN_API_KEY = "sk-be625777f1c6466ca69e5bfb7cfdfc90"
QWEN_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
QWEN_MODEL = "qwen-max"

QUESTION_SYSTEM_MC = """你是一个考试题目解析专家。请从选择题文档中逐题提取每道题的完整内容，并为每道题分配结构化ID。

## 题目ID格式
`ch1-choose-{序号}` (所有题目都是选择题，章节都是第1章测评集)

## 输出格式
```json
[
  {"id": "ch1-choose-1", "question": "题干完整文字...", "options": "A: ...\\nB: ...\\nC: ...\\nD: ..."},
  ...
]
```

## 规则
- 每道选择题的题干和选项分开：题干放入question字段，选项放入options字段
- 保留每个选项前的字母标识(A/B/C/D)和完整的选项文字
- 题干中的【标签】可以去掉
- 必须逐字保留所有图片/公式标记，如 ![公式](./media/xxx.png)
- 只输出 JSON 数组，不要其他文字"""

QUESTION_SYSTEM_COMPUTE = """你是一个考试题目解析专家。请从材料科学基础试题文档中逐题提取每道题的完整内容，并为每道题分配结构化ID。

## 题目ID格式
`ch{章节号}-{题型}-{序号}`

题型缩写：
- `fill` = 填空题
- `essay` = 问答题/简答题
- `calc` = 计算题
- `draw` = 画图题
- `define` = 名词解释

章节号根据文档中的章节标题确定（第一章=1, 第二章=2, ...）
序号在每个 (章节, 题型) 组内从1开始递增。

## 输出格式
```json
[
  {"id": "ch1-calc-1", "question": "题目完整文字，包含所有子问题..."},
  {"id": "ch1-draw-1", "question": "..."},
  ...
]
```

## 规则
- 每道编号题（1. 2. 3. 等）都是一道独立题目，包含其所有子问题
- 章节标题（"第X章"）不算题目
- 必须逐字保留所有图片/公式标记，如 ![公式](./media/xxx.png)
- 只输出 JSON 数组，不要其他文字"""


def call_qwen(system_prompt: str, user_message: str, max_tokens: int = 4096) -> str:
    client = OpenAI(api_key=QWEN_API_KEY, base_url=QWEN_BASE_URL)
    result = ""
    stream = client.chat.completions.create(
        model=QWEN_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ],
        max_tokens=max_tokens,
        temperature=0.1,
        stream=True,
    )
    for chunk in stream:
        if chunk.choices[0].delta.content:
            result += chunk.choices[0].delta.content
    return result


def extract_json(text: str) -> list[dict]:
    match = re.search(r'\[.*\]', text, re.DOTALL)
    if match:
        return json.loads(match.group(0))
    return json.loads(text)


def create_session_and_save(questions: list[dict], session_prefix: str, media_src: str,
                            question_filename: str, upload_type: str):
    """Create DB session, copy media, insert questions."""
    session_id = f"{session_prefix}_{os.urandom(4).hex()}"
    db.create_session(
        session_id=session_id,
        question_filename=question_filename,
        answer_filename="",
        upload_type=upload_type,
    )

    # Copy media
    media_dst = os.path.join(db.OUTPUT_DIR, session_id, "media")
    os.makedirs(media_dst, exist_ok=True)
    if os.path.isdir(media_src):
        count = 0
        for fname in os.listdir(media_src):
            dst = os.path.join(media_dst, fname)
            if not os.path.exists(dst):
                shutil.copy2(os.path.join(media_src, fname), dst)
                count += 1
        # Only copy what's referenced in questions
        print(f"  已复制 {count} 个媒体文件")

    qa_pairs = []
    for q in questions:
        qid = q.get("id", "")
        qtext = q.get("question", "")
        opts = q.get("options", "")
        qa_pairs.append({
            "question_id": qid,
            "question": qtext,
            "options": opts,
            "answer": "",
        })
        print(f"  {qid}: {qtext[:100]}...")
        if opts:
            print(f"    选项: {opts[:80]}...")

    db.insert_qa_pairs(session_id, qa_pairs)
    db.update_session_status(session_id, "completed", len(qa_pairs))
    return session_id, len(qa_pairs)


def main():
    db.init_db()

    # ──── 题目1: Multiple Choice ────
    print("=" * 60)
    print("题目1 (选择题) - 前5道")
    print("=" * 60)
    with open("/tmp/exam1.md", "r", encoding="utf-8") as f:
        text1 = f.read()
    # Take first portion covering ~5 questions
    lines1 = text1.split('\n')
    # Each MCQ takes ~5 lines, so first ~30 lines cover 5 questions
    chunk1 = '\n'.join(lines1[:35])
    print(f"原文 ({len(chunk1)} 字):")
    print(chunk1[:500] + "...\n")

    prompt1 = f"请从以下选择题文档中提取前5道选择题：\n\n{chunk1}"
    print("调用 LLM...")
    resp1 = call_qwen(QUESTION_SYSTEM_MC, prompt1)
    print(f"LLM 响应:\n{resp1[:1500]}\n")

    q1 = extract_json(resp1)
    print(f"提取到 {len(q1)} 道题")

    sid1, n1 = create_session_and_save(
        q1, "exam1", "/tmp/view_exam1_media",
        "题目1.docx (测评集)", "question_only"
    )
    print(f"Session: {sid1}, {n1} 题入库\n")

    # ──── 题目3: Computation ────
    print("=" * 60)
    print("题目3 (计算/问答) - 前5道")
    print("=" * 60)
    with open("/tmp/exam3.md", "r", encoding="utf-8") as f:
        text3 = f.read()
    lines3 = text3.split('\n')
    # Each question ~15 lines, first ~80 lines cover 5 questions
    chunk3 = '\n'.join(lines3[:80])
    print(f"原文 ({len(chunk3)} 字):")
    print(chunk3[:500] + "...\n")

    prompt3 = f"请从以下试题文档中提取前5道题：\n\n{chunk3}"
    print("调用 LLM...")
    resp3 = call_qwen(QUESTION_SYSTEM_COMPUTE, prompt3, max_tokens=4096)
    print(f"LLM 响应:\n{resp3[:1500]}\n")

    q3 = extract_json(resp3)
    print(f"提取到 {len(q3)} 道题")

    sid3, n3 = create_session_and_save(
        q3, "exam3", "/tmp/view_exam3_media",
        "题目3.doc", "question_only"
    )
    print(f"Session: {sid3}, {n3} 题入库\n")

    print("=" * 60)
    print(f"完成！题目1: {n1} 题, 题目3: {n3} 题")
    print("刷新 /exams 查看")


if __name__ == "__main__":
    main()
