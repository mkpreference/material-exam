"""
Parse individual questions from a question-only markdown document.
Assigns structured IDs: ch{chapter}-{type}-{num}
Types: fill, essay, calc, draw, define
"""

import sys, os, json, re, shutil
from openai import OpenAI

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import db

QWEN_API_KEY = "sk-be625777f1c6466ca69e5bfb7cfdfc90"
QWEN_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
QWEN_MODEL = "qwen-max"

QUESTION_SYSTEM = """你是一个考试题目解析专家。请从材料科学基础试题文档中逐题提取每道题的完整内容，并为每道题分配结构化ID。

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
  {"id": "ch1-fill-1", "question": "题目完整文字，空位用______表示..."},
  {"id": "ch1-fill-2", "question": "..."},
  ...
]
```

## 规则
- **每个编号项（1）、2）、1.、2.、①等）都是一道独立题目**，即使相邻的编号项内容很短也必须拆分
- **填空题（填空）部分**：如 "一、填空" 下有 1）2）3）...9）共9项，则输出 ch4-fill-1 到 ch4-fill-9 共9道题
- **每个编号项的完整文字作为一道题的题干**，包括该编号项下的所有图片/公式标记
- **章节开头无分类标签时**：若题目中含大量连续逗号/顿号空位，默认为填空题（fill）
- 问答题/计算题/画图题：每道独立编号的题各算一道
- 章节标题（"第X章"）、分类标签（"一、填空"/"二、问答"等）不算题目，仅用于确定章节号和题型
- 必须逐字保留所有图片/公式标记，如 ![公式](./media/xxx.png)
- 只输出 JSON 数组，不要其他文字"""


def call_qwen(system_prompt: str, user_message: str, max_tokens: int = 8192) -> str:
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


def main():
    # Read question markdown - chapters 1-4 = lines 1-140
    with open("/tmp/question2.md", "r", encoding="utf-8") as f:
        lines = f.readlines()

    chunk = "".join(lines[:140])
    print(f"=== 题目原文 第1-4章 ({len(chunk)} 字) ===")
    print(chunk[:300] + "...\n")

    # Call LLM
    print("正在调用 LLM 提取题目...")
    response = call_qwen(QUESTION_SYSTEM, chunk)
    print("=== LLM 响应 ===")
    print(response[:2000])
    print("...\n")

    # Parse
    questions = extract_json(response)
    print(f"提取到 {len(questions)} 道题")

    # Take all questions from chapters 1-4 (~45 questions)
    questions = questions[:60]

    # Delete previous sessions for 题目2
    for old in ["parse_q2_6cc97223", "q2_c4a1f6da", "q2_493cf27b", "q2_b5499ad5"]:
        try:
            db.delete_session(old)
        except:
            pass

    session_id = f"q2_{os.urandom(4).hex()}"
    db.create_session(
        session_id=session_id,
        question_filename="题目2.doc",
        answer_filename="",
        upload_type="question_only",
    )

    # Copy media files
    media_src = "/tmp/view_question_media2"
    media_dst = os.path.join(db.OUTPUT_DIR, session_id, "media")
    os.makedirs(media_dst, exist_ok=True)
    if os.path.isdir(media_src):
        for fname in os.listdir(media_src):
            shutil.copy2(os.path.join(media_src, fname), os.path.join(media_dst, fname))
        print(f"已复制 {len(os.listdir(media_src))} 个媒体文件")

    # Prepare qa_pairs
    qa_pairs = []
    for q in questions:
        qid = q.get("id", "")
        qtext = q.get("question", "")
        qa_pairs.append({
            "question_id": qid,
            "question": qtext,
            "options": "",
            "answer": "",
        })
        print(f"  {qid}: {qtext[:100]}...")

    # Insert
    db.insert_qa_pairs(session_id, qa_pairs)
    db.update_session_status(session_id, "completed", len(qa_pairs))

    print(f"\nSession: {session_id}, 入库 {len(qa_pairs)} 题")
    print("刷新 /exams 查看")


if __name__ == "__main__":
    main()
