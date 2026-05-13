"""
V1 纯答案蒸馏数据转换脚本
output 只包含最终答案，放在 <answer> 标签里
格式与基线评测脚本对齐

运行方式：
    python convert_v1.py
"""

import json

INPUT_PATH  = r"D:\Qwen 2.5 7B\teacher_data.jsonl"
OUTPUT_PATH = r"D:\Qwen 2.5 7B\Qwen 2.5 7Bdata\v1_answer_train.json"

SYSTEM_PROMPT = "你是一个财务专家。请计算并把数字答案放在 <answer> 标签中。"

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
            answer   = item.get("answer", "").strip()

            if not question or not answer:
                skipped += 1
                continue

            # V1：output 只有答案，放在 <answer> 标签里
            output = f"<answer>{answer}</answer>"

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
    print(f"  跳过条数：{skipped}")
    print(f"  输出文件：{OUTPUT_PATH}")
    print(f"\n  示例（第1条）：")
    if results:
        ex = results[0]
        print(f"  instruction: {ex['instruction'][:80]}")
        print(f"  output:      {ex['output']}")

if __name__ == "__main__":
    convert()
