"""
V_GT 传统 Fine-tuning 基线数据转换脚本
output 包含 program 和最终答案，格式与评测脚本对齐

运行方式：
    python convert_v_gt.py
"""

import json

INPUT_PATH  = r"D:\FinQa\train.json"
OUTPUT_PATH = r"D:\Qwen 2.5 7B\Qwen 2.5 7Bdata\v_gt_train.json"

SYSTEM_PROMPT = "你是一个财务专家。请根据给定的上下文和表格，写出计算程序并把数字答案放在 <answer> 标签中。"


def flatten_table(table: list) -> str:
    """将二维 table 列表拍平为 tab 分隔的字符串，与评测脚本保持一致。"""
    return '\n'.join(['\t'.join(str(cell) for cell in row) for row in table])


def normalize_answer(exe_ans) -> str:
    """
    将 exe_ans 规范化为字符串：
    - 浮点数去除末尾多余的 .0（如 3.0 → 3，但 3.5 保留）
    - 字符串类型直接返回（yes/no 等）
    """
    if isinstance(exe_ans, float):
        # 如果是整数值的浮点数，去掉 .0
        if exe_ans == int(exe_ans):
            return str(int(exe_ans))
        return str(exe_ans)
    return str(exe_ans).strip()


def convert():
    results = []
    skipped = 0

    with open(INPUT_PATH, "r", encoding="utf-8") as f:
        raw_data = json.load(f)

    for item in raw_data:
        qa = item.get("qa", {})

        question = qa.get("question", "").strip()
        program  = qa.get("program", "").strip()
        exe_ans  = qa.get("exe_ans")

        # program 或 exe_ans 任一缺失则跳过
        if not question or not program or exe_ans is None:
            skipped += 1
            continue

        # 构造上下文：pre_text + [TABLE] + table + post_text（与评测脚本完全一致）
        table_str = flatten_table(item.get("table", []))
        context   = '\n'.join(
            item.get("pre_text", []) +
            ["[TABLE]", table_str] +
            item.get("post_text", [])
        )

        # V_GT：output 包含 program 和规范化后的答案
        answer_str = normalize_answer(exe_ans)
        output = f"Program: {program}\n<answer>{answer_str}</answer>"

        results.append({
            "instruction": f"Context: {context}\nQuestion: {question}",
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
        print(f"  instruction: {ex['instruction'][:120]}")
        print(f"  output:      {ex['output']}")


if __name__ == "__main__":
    convert()
