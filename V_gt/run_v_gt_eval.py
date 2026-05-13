import json
import re
import torch
import os
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

# --- 1. 路径设置 ---
base_model_path  = r"D:\Qwen 2.5 7B\hf_cache"
lora_model_path  = r"D:\Qwen 2.5 7B\output\finqa_v_gt"
test_path        = r"D:\FinQa\test.json"
output_file      = r"D:\Qwen 2.5 7B\v_gt_results.json"

print("🚀 启动 V_GT 传统 Fine-tuning 基线模型评测（含断点续传）...")

# --- 2. 加载模型 ---
print("📦 加载 base 模型...")
tokenizer = AutoTokenizer.from_pretrained(base_model_path)
model = AutoModelForCausalLM.from_pretrained(
    base_model_path,
    device_map="auto",
    torch_dtype=torch.float16,
    trust_remote_code=True
)
print("🔧 加载 LoRA 权重...")
model = PeftModel.from_pretrained(model, lora_model_path)
model.eval()
tokenizer.pad_token = tokenizer.eos_token
model.config.pad_token_id = model.config.eos_token_id
print("✅ 模型加载完成")


# --- 3. 答案提取（统一修复版，保留 V_GT 特有的 Answer: 策略）---
def extract_answer(text):
    """
    提取优先级：
    1. <answer>...</answer> 标签
    2. Answer: xxx 行（V_GT Program/Answer 格式兜底）
    3. Final Answer: xxx（通用兜底，兼容中英文冒号）

    修复内容（与其他版本统一）：
    - 含 % 符号 → 提取数字后 ÷100，与 gold 小数格式对齐
    - 中文污染截断（标签内含中文上下文时只取前段数字）
    - 空标签 / null → 跳过当前策略，继续尝试下一个
    - 简单算术表达式（如 2103-2154）→ eval 求值
    - 布尔值含中文：是/否 归一化为 yes/no
    """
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

    # 策略 1：<answer> 标签
    matches = re.findall(r'<answer>(.*?)</answer>', text, re.DOTALL)
    if matches:
        value, is_valid = _parse_raw(matches[-1])
        if is_valid:
            return value

    # 策略 2：Answer: 行（V_GT 特有，Program/Answer 格式）
    m = re.search(r'(?:^|\n)Answer\s*[：:]\s*([^\n<]+)', text, re.IGNORECASE)
    if m:
        value, is_valid = _parse_raw(m.group(1))
        if is_valid:
            return value

    # 策略 3：Final Answer 兜底（兼容中英文冒号）
    m = re.search(r'Final Answer\s*[：:]\s*([^\n<]+)', text, re.IGNORECASE)
    if m:
        value, _ = _parse_raw(m.group(1))
        return value

    return None


# --- 4. 答案比对（严格版，去除百分比数值容差）---
def answers_match(pred, gold, tol=0.01):
    """
    % 的单位对齐已在 extract_answer 提取阶段完成（÷100），
    此处只保留严格直接比较，不再有 ×100/÷100 容差兜底。
    """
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


# --- 5. 加载数据 ---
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
        all_results  = []
        start_index  = 0
else:
    print("🆕 未发现历史记录，从第一条开始评测...")


# --- 6. 评测循环 ---
for i in range(start_index, num):
    sample = test_data[i]

    raw_gold = sample['qa']['exe_ans']
    try:
        gold = float(str(raw_gold).replace(',', ''))
    except Exception:
        gold = str(raw_gold).strip()

    table_str = '\n'.join(['\t'.join(row) for row in sample['table']])
    context   = '\n'.join(sample['pre_text'] + ['[TABLE]', table_str] + sample['post_text'])
    prompt    = (
        f"System: 你是一个财务专家。请根据给定的上下文和表格，写出计算程序并把数字答案放在 <answer> 标签中。\n"
        f"Context: {context}\n"
        f"Question: {sample['qa']['question']}\n"
        f"Answer: "
    )

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=512,
            do_sample=False,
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
                "model":            "Qwen2.5-7B + LoRA V_GT 传统 Fine-tuning 基线",
                "overall_accuracy": current_acc,
                "processed_count":  i + 1,
                "details":          all_results
            }, f, ensure_ascii=False, indent=4)

print(f"\n✅ 评测完成！最终准确率: {correct_count/num:.2%}")
print(f"完整报告已保存至: {output_file}")
