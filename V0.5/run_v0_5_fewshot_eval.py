"""
run_v0_5_fewshot_eval.py
========================
V0.5 基线：对 Qwen2.5-7B 原始模型（无 LoRA 微调）进行 Few-shot 提示评测。
"""

import json
import re
import torch
import os
from transformers import AutoModelForCausalLM, AutoTokenizer

# =============================================================================
# 1. 路径设置
# =============================================================================
base_model_path = r"D:\Qwen 2.5 7B\hf_cache"
test_path       = r"D:\FinQa\test.json"
output_file     = r"D:\Qwen 2.5 7B\v0_5_fewshot_results.json"

print("🚀 启动 V0.5 Few-shot 基线评测（含断点续传）...")

# =============================================================================
# 2. Few-shot 例题（来自 train.json 真实数据）
# =============================================================================
FEWSHOT_USER_1 = """Context:
[TABLE]
[无关表格，略]

[TEXT]
text_4: it had net assets of $ 2309.9 million as of may 25 , 2008 and $ 2303.0 million as of may 27 , 2007. this plan is a 401 ( k ) savings plan that includes a number of investment funds and an employee stock ownership plan ( esop ) .

Question: what is the change in net assets from 2007 to 2008?"""

FEWSHOT_ASSISTANT_1 = """Step 1：从文本中找到两个年份的净资产数值：
  - 2008 年净资产（截至 2008-05-25）= $2309.9 million
  - 2007 年净资产（截至 2007-05-27）= $2303.0 million

Step 2：计算变化量（2008 减 2007）：
  2309.9 - 2303.0 = 6.9

<answer>6.9</answer>"""

FEWSHOT_USER_2 = """Context:
[TABLE]
| | number of shares (in thousands) | weighted average grant date fair value (per share) |
| granted | 607 | 18.13 |

[TEXT]
text_15: during the year ended march 31 , 2012 , the company has recorded $ 3.3 million in stock-based compensation expense for equity awards in which the prescribed performance milestones have been achieved or are probable of being achieved .

Question: during the 2012 year , did the equity awards in which the prescribed performance milestones were achieved exceed the equity award compensation expense for equity granted during the year?"""

FEWSHOT_ASSISTANT_2 = """Step 1：计算当年授出股权的总公允价值：
  授出股数 = 607（千股），授出日公允价值 = $18.13/股
  总价值 = 607 × 18.13 = 11,005.91（千美元）= 11,005,910 美元

Step 2：将股权薪酬费用转换为相同单位：
  股权薪酬费用 = $3.3 million = 3,300,000 美元

Step 3：比较两者大小：
  11,005,910 美元 > 3,300,000 美元 → 是的，授出股权总价值超过薪酬费用。

<answer>yes</answer>"""

# =============================================================================
# 3. 加载模型（原始 Qwen2.5-7B，不加载 LoRA）
# =============================================================================
print("📦 加载 base 模型（无 LoRA，V0.5 基线）...")
tokenizer = AutoTokenizer.from_pretrained(base_model_path, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    base_model_path,
    device_map="auto",
    torch_dtype=torch.float16,
    trust_remote_code=True
)
model.eval()
tokenizer.pad_token = tokenizer.eos_token
model.config.pad_token_id = model.config.eos_token_id
print("✅ 模型加载完成")


# =============================================================================
# 4. 答案提取（统一修复版）
# =============================================================================
def extract_answer(text):
    def _parse_raw(raw):
        raw = raw.strip()
        if not raw:
            return None, False
        # 中文污染截断
        cn_match = re.search(r'[\u4e00-\u9fff]', raw)
        if cn_match:
            raw = raw[:cn_match.start()].strip()
        if not raw:
            return None, False
        # null / 无效
        if raw.lower() in {'null', 'none', 'n/a', ''}:
            return None, True
        # 布尔值（含中文）
        if raw.lower() in {'yes', 'no', '是', '否', 'true', 'false'}:
            return raw.lower(), True
        # 含 % → 提取数字后 ÷100，与 gold 小数格式对齐
        if '%' in raw:
            clean = re.sub(r'[^\d.-]', '', raw)
            try:
                return float(clean) / 100 if clean else None, True
            except ValueError:
                return None, True
        # 简单算术表达式（如 2103-2154）
        if re.match(r'^[\d\s\+\-\*\/\.\(\)]+$', raw):
            try:
                return float(eval(raw)), True
            except Exception:
                pass
        # 普通数值
        clean = re.sub(r'[^\d.-]', '', raw)
        try:
            return (float(clean) if clean else None), True
        except ValueError:
            return None, True

    # 优先匹配 <answer> 标签
    matches = re.findall(r'<answer>(.*?)</answer>', text, re.DOTALL)
    if matches:
        value, is_valid = _parse_raw(matches[-1])
        if is_valid:
            return value
    # 兜底：Final Answer（兼容中英文冒号）
    m = re.search(r'Final Answer\s*[：:]\s*([^\n<]+)', text, re.IGNORECASE)
    if m:
        value, _ = _parse_raw(m.group(1))
        return value
    return None


# =============================================================================
# 5. 答案比对（严格版，去除百分比数值容差）
# =============================================================================
def answers_match(pred, gold, tol=0.01):
    if pred is None:
        return False
    if isinstance(gold, str):
        gold_lower = str(gold).strip().lower()
        pred_str   = str(pred).strip().lower()
        yes_set = {'yes', '是', 'true'}
        no_set  = {'no',  '否', 'false'}
        if gold_lower in yes_set: return pred_str in yes_set
        if gold_lower in no_set:  return pred_str in no_set
        return gold_lower == pred_str
    try:
        pv = float(pred)
        gv = float(gold)
    except (ValueError, TypeError):
        return str(pred).strip().lower() == str(gold).strip().lower()
    if gv == 0:
        return abs(pv) < tol
    return abs(pv - gv) / abs(gv) < tol


# =============================================================================
# 6. 构建 Few-shot Prompt
# =============================================================================
def build_prompt(context: str, question: str) -> str:
    messages = [
        {
            "role": "system",
            "content": (
                "你是一名专业的金融数据分析师。"
                "请仔细阅读给定的文本和表格上下文，逐步推理后回答问题。"
                "必须将最终数字或 yes/no 答案放在 <answer> 标签内，"
                "例如：<answer>42.5</answer> 或 <answer>yes</answer>。"
                "不要在 <answer> 标签内包含单位、% 符号或其他文字，只保留纯数字或 yes/no。"
            )
        },
        {"role": "user",      "content": FEWSHOT_USER_1},
        {"role": "assistant", "content": FEWSHOT_ASSISTANT_1},
        {"role": "user",      "content": FEWSHOT_USER_2},
        {"role": "assistant", "content": FEWSHOT_ASSISTANT_2},
        {"role": "user",      "content": f"Context:\n{context}\n\nQuestion: {question}"}
    ]
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )


# =============================================================================
# 7. 加载测试数据
# =============================================================================
with open(test_path, 'r', encoding='utf-8') as f:
    test_data = json.load(f)

num = len(test_data)
all_results   = []
start_index   = 0
correct_count = 0

if os.path.exists(output_file):
    try:
        with open(output_file, 'r', encoding='utf-8') as f:
            checkpoint = json.load(f)
            all_results   = checkpoint.get("details", [])
            start_index   = len(all_results)
            correct_count = sum(1 for r in all_results if r.get("is_correct", False))
        print(f"📈 检测到历史进度，从第 {start_index + 1} 条继续...")
    except Exception as e:
        print(f"⚠️ 读取进度文件失败，从头开始。错误: {e}")
        all_results = []
        start_index = 0
else:
    print("🆕 未发现历史记录，从第一条开始评测...")


# =============================================================================
# 8. 评测主循环
# =============================================================================
for i in range(start_index, num):
    sample = test_data[i]

    raw_gold = sample['qa']['exe_ans']
    try:
        gold = float(str(raw_gold).replace(',', ''))
    except Exception:
        gold = str(raw_gold).strip()

    table_str = '\n'.join(['\t'.join(row) for row in sample['table']])
    context   = '\n'.join(sample['pre_text'] + ['[TABLE]', table_str] + sample['post_text'])
    prompt    = build_prompt(context, sample['qa']['question'])

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=512,
            do_sample=False,
            temperature=0.01,
            pad_token_id=tokenizer.pad_token_id
        )

    generated_text = tokenizer.decode(
        outputs[0][inputs.input_ids.shape[-1]:],
        skip_special_tokens=True
    )
    pred       = extract_answer(generated_text)
    is_correct = answers_match(pred, gold)

    if is_correct:
        correct_count += 1

    all_results.append({
        "index":          i,
        "question":       sample['qa']['question'],
        "gold_answer":    gold,
        "model_output":   generated_text,
        "extracted_pred": pred,
        "is_correct":     is_correct
    })

    if (i + 1) % 10 == 0 or (i + 1) == num:
        current_acc = correct_count / (i + 1)
        print(f"进度: {i+1}/{num} | 当前准确率: {current_acc:.2%}")
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump({
                "model":            "Qwen2.5-7B 原始模型（无微调）Few-shot 2-shot 基线",
                "overall_accuracy": current_acc,
                "processed_count":  i + 1,
                "details":          all_results
            }, f, ensure_ascii=False, indent=4)

print(f"\n✅ 评测完成！最终准确率: {correct_count/num:.2%}")
print(f"完整报告已保存至: {output_file}")
