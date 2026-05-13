"""
V2 CoT 蒸馏数据转换脚本
把 teacher_data.jsonl 转成 LLaMA Factory 所需的 alpaca 格式

输入：teacher_data.jsonl
输出：v2_cot_train.json（LLaMA Factory 可直接读取）

运行方式：
    python convert_to_llamafactory.py
"""

import json

INPUT_PATH  = "teacher_data.jsonl"
OUTPUT_PATH = "v2_cot_train.json"

SYSTEM_PROMPT = (
    "You are an expert financial analyst. "
    "Read the financial report carefully, reason step by step, "
    "and provide the final answer."
)

def convert():
    results = []
    skipped = 0

    with open(INPUT_PATH, "r", encoding="utf-8") as f:
        for line in f:
            try:
                item = json.loads(line)
            except Exception:
                continue

            question = item.get("question", "").strip()
            cot      = item.get("cot", "").strip()
            answer   = item.get("answer", "").strip()

            # V2 需要 cot + answer，缺一跳过
            if not question or not cot or not answer:
                skipped += 1
                continue

            # output = CoT 推理过程 + 最终答案
            output = f"{cot}\n\nFinal Answer: {answer}"

            results.append({
                "instruction": question,
                "input":       "",
                "output":      output,
                "system":      SYSTEM_PROMPT
            })

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"\n转换完成：")
    print(f"  有效条数：{len(results)}")
    print(f"  跳过条数：{skipped}（缺少 cot 或 answer）")
    print(f"  输出文件：{OUTPUT_PATH}")
    print(f"\n  示例（第1条）：")
    if results:
        ex = results[0]
        print(f"  instruction: {ex['instruction'][:80]}...")
        print(f"  output:      {ex['output'][:120]}...")

if __name__ == "__main__":
    convert()
