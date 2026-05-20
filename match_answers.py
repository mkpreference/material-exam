"""
Match answers from answer document to questions already in DB.
Uses structured question IDs (ch1-fill-1, etc.) for precise matching.
"""

import sys, os, json, re, shutil
from openai import OpenAI

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import db

QWEN_API_KEY = "sk-be625777f1c6466ca69e5bfb7cfdfc90"
QWEN_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
QWEN_MODEL = "qwen-max"

ANSWER_SYSTEM = """你是一个考试答案解析专家。请根据题目列表（每道题有唯一ID），从答案文档中找到每道题的对应答案，按ID输出。

## 输出格式
```json
[
  {"id": "ch1-fill-1", "answer": "完整答案文字，包含所有公式/图片标记"},
  {"id": "ch1-fill-2", "answer": "..."},
  ...
]
```

## 规则
- 严格按题目ID列表的顺序，在答案文档中依次定位答案
- 答案文档与题目文档结构一致，按章节排列，答案顺序与题目顺序一致
- 填空题答案：填入的词语/数值
- 画图题答案：写"见图X-X"
- 问答题/计算题答案：完整保留原文解答（含"解答："前缀、公式推导、计算结果）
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
    session_id = "q2_2352dc2e"

    # Get questions from DB
    pairs = db.get_qa_pairs(session_id)
    print(f"=== 题库中 {len(pairs)} 道题 ===")
    questions_list = "\n".join(
        f"{p['question_id']}: {p['question'][:300]}" for p in pairs
    )
    for p in pairs:
        print(f"  {p['question_id']}: {p['question'][:80]}...")

    # Read answer markdown (chapters 1-4 cover our 20 questions)
    with open("/tmp/answer2.md", "r", encoding="utf-8") as f:
        answer_lines = f.readlines()

    # Take lines covering chapters 1-4 (line 1 to 187)
    answer_text = "".join(answer_lines[:187])

    print(f"\n=== 答案文档 ({len(answer_text)} 字) ===")
    print(answer_text[:300] + "...\n")

    prompt = f"""## 题目列表（共{len(pairs)}道，请按ID顺序在答案中依次定位）
{questions_list}

## 答案文档（第1-4章）
{answer_text}

请按题目ID顺序，从答案文档中提取每道题对应的答案："""

    print("正在调用 LLM 匹配答案...")
    response = call_qwen(ANSWER_SYSTEM, prompt)
    print("=== LLM 响应 (前2000字) ===")
    print(response[:2000])
    print("...\n")

    answers = extract_json(response)
    print(f"提取到 {len(answers)} 个答案")

    # Build answer map: id -> answer
    answer_map = {}
    for a in answers:
        aid = a.get("id", "")
        text = a.get("answer", "")
        answer_map[aid] = text

    # Copy answer media files
    media_src = "/tmp/view_answer_media2"
    media_dst = os.path.join(db.OUTPUT_DIR, session_id, "media")
    os.makedirs(media_dst, exist_ok=True)
    if os.path.isdir(media_src):
        count = 0
        for fname in os.listdir(media_src):
            dst = os.path.join(media_dst, fname)
            if not os.path.exists(dst):
                shutil.copy2(os.path.join(media_src, fname), dst)
                count += 1
        print(f"已复制 {count} 个答案媒体文件")

    # Update DB by question_id
    updated = 0
    with db.get_db() as conn:
        for p in pairs:
            qid = p["question_id"]
            answer_text = answer_map.get(qid, "")
            if answer_text:
                conn.execute(
                    "UPDATE qa_pairs SET answer=? WHERE session_id=? AND question_id=?",
                    (answer_text, session_id, qid),
                )
                print(f"  {qid}: 答案已更新 ({len(answer_text)} 字)")
                print(f"    预览: {answer_text[:120]}...")
                updated += 1
            else:
                print(f"  {qid}: 未匹配到答案!")

    db.update_session_status(session_id, "completed", len(pairs))
    print(f"\n完成！{updated}/{len(pairs)} 题已匹配答案")
    print("刷新 /exams 查看")


if __name__ == "__main__":
    main()
