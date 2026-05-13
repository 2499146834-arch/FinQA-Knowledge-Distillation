"""
FinQA P0 v2 — 修复版
  P0-1: 从 V_GT 原生 Program: 行提取程序 → 确定性执行
  P0-2: Self-Consistency 多次采样投票
修复: 去掉 Few-shot 示例，V_GT 训练时已学会 Program 格式
"""
import json, os, re, sys
from typing import Dict, Optional, List
from collections import Counter

BASE_MODEL_PATH = r"D:\Qwen 2.5 7B\hf_cache"
LORA_PATH       = r"D:\Qwen 2.5 7B\output\finqa_v_gt"
TEST_DATA_PATH  = r"D:\FinQa\test.json"
OUTPUT_DIR      = r"D:\Qwen 2.5 7B\P0"

TEST_MODE          = False   # True=10条测试  False=全量1147
SELF_CONSISTENCY_N = 5
TEMPERATURE        = 0.3
MAX_NEW_TOKENS     = 400
MAX_CONTEXT_CHARS  = 3400

os.makedirs(OUTPUT_DIR, exist_ok=True)
sys.stdout.reconfigure(line_buffering=True) if hasattr(sys.stdout, 'reconfigure') else None

# ============================================================================
# FinQA DSL 程序执行器
# ============================================================================
def execute_program(program_str: str) -> Optional[float]:
    if not program_str or not program_str.strip():
        return None
    # 清理: 去掉 const_100 之类的非法引用
    program_str = re.sub(r'const_(\d+)', r'\1', program_str)
    # 按 ) , 分割操作（逗号在函数调用之间，不是参数内部）
    ops = [op.strip() + ('' if op.strip().endswith(')') else ')')
           for op in re.split(r'\)\s*,\s*', program_str) if op.strip()]
    results = []
    for op in ops:
        match = re.match(r'(\w+)\(([^)]*)\)', op)
        if not match:
            continue
        func = match.group(1).lower()
        args_str = match.group(2)
        args = []
        for a in args_str.split(','):
            a = a.strip()
            if not a: continue
            if a.startswith('#'):
                try:
                    idx = int(a[1:])
                    args.append(results[idx] if idx < len(results) else 0.0)
                except (ValueError, IndexError):
                    args.append(0.0)
            else:
                try:
                    args.append(float(a))
                except ValueError:
                    args.append(0.0)
        if not args: continue
        if len(args) >= 2:
            a, b = args[0], args[1]
            if func == 'add': results.append(a + b)
            elif func == 'subtract': results.append(a - b)
            elif func == 'multiply': results.append(a * b)
            elif func == 'divide': results.append(a / b if abs(b) > 1e-12 else 0.0)
            elif func in ('exp', 'power'): results.append(a ** b)
            else: results.append(a)
        else:
            results.append(args[0])
    return results[-1] if results else None

# ============================================================================
# Program / Answer 提取
# ============================================================================
def extract_program(text: str) -> Optional[str]:
    m = re.search(r'Program\s*[：:]\s*([^\n]+)', text, re.IGNORECASE)
    return m.group(1).strip() if m else None

def _parse_raw(raw: str) -> Optional[float]:
    raw = raw.strip()
    if not raw: return None
    cn = re.search(r'[一-鿿]', raw)
    if cn: raw = raw[:cn.start()].strip()
    if not raw: return None
    if raw.lower() in {'null', 'none', 'n/a', ''}: return None
    if raw.lower() in {'yes', 'no', 'true', 'false'}: return None
    if '%' in raw:
        clean = re.sub(r'[^\d.\-]', '', raw)
        try: return float(clean) / 100.0 if clean else None
        except ValueError: return None
    if re.match(r'^[\d\s+\-*/.()]+$', raw):
        try: return float(eval(raw))
        except Exception: pass
    clean = re.sub(r'[^\d.\-]', '', raw)
    try: return float(clean) if clean else None
    except ValueError: return None

def extract_answer(text: str) -> Optional[float]:
    """优先级: Program+execute → <answer> → Answer: → Final Answer"""
    if not text: return None

    # 策略1: 从 <answer> 标签提取
    matches = re.findall(r'<answer>(.*?)</answer>', text, re.DOTALL)
    if matches:
        val = _parse_raw(matches[-1])
        if val is not None: return val

    # 策略2: Answer: 行
    m = re.search(r'(?:^|\n)Answer\s*[：:]\s*([^\n<]+)', text, re.IGNORECASE)
    if m:
        val = _parse_raw(m.group(1))
        if val is not None: return val

    # 策略3: Final Answer
    m = re.search(r'Final Answer\s*[：:]\s*([^\n<]+)', text, re.IGNORECASE)
    if m:
        val = _parse_raw(m.group(1))
        if val is not None: return val
    return None

def answers_match(pred: Optional[float], gold: str, tol: float = 0.01) -> bool:
    if pred is None: return False
    gs = gold.strip().lower()
    if gs in {'yes', 'true'}: return str(pred).lower() in {'yes', 'true'}
    if gs in {'no', 'false'}: return str(pred).lower() in {'no', 'false'}
    try:
        gv = float(gold.strip().replace(',', '').replace('%', ''))
    except ValueError:
        return str(pred).strip().lower() == gold.strip().lower()
    pv = float(pred)
    if abs(gv) < 1e-12: return abs(pv) < tol
    return abs(pv - gv) / abs(gv) < tol

# ============================================================================
# 数据
# ============================================================================
def render_context(item: Dict) -> str:
    parts = []
    pre = " ".join(item.get("pre_text", []))
    if pre: parts.append(pre)
    table = item.get("table", [])
    if table:
        md = "\n".join("| " + " | ".join(str(c).strip() for c in row) + " |" for row in table)
        parts.append("[Table Start]\n" + md + "\n[Table End]")
    post = " ".join(item.get("post_text", []))
    if post: parts.append(post)
    ctx = "\n\n".join(parts).strip()
    return ctx[:MAX_CONTEXT_CHARS] + ("\n...[truncated]" if len(ctx) > MAX_CONTEXT_CHARS else "")

def get_gold(item):  return str(item.get("qa", {}).get("exe_ans", "")).strip()
def get_question(item): return str(item.get("qa", {}).get("question", "")).strip()
def get_gold_program(item): return str(item.get("qa", {}).get("program", "")).strip()
def count_steps(prog): return len(re.findall(r'\b\w+\s*\(', prog)) if prog else 0

# ============================================================================
# 模型
# ============================================================================
def load_model():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import PeftModel

    print("Loading model (4-bit + V_GT LoRA)...")
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16,
                             bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL_PATH, quantization_config=bnb,
        device_map="auto", trust_remote_code=True, dtype=torch.bfloat16)
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_PATH, trust_remote_code=True)
    model = PeftModel.from_pretrained(model, LORA_PATH).eval()
    print(f"Loaded. GPU: {torch.cuda.memory_allocated()/1024**3:.1f} GB")
    return model, tokenizer

def generate(model, tokenizer, prompt: str, temp: float) -> str:
    import torch
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=4000)
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, temperature=temp,
                             do_sample=(temp > 0.01), top_p=0.95,
                             pad_token_id=tokenizer.eos_token_id)
    new = out[0][inputs['input_ids'].shape[1]:]
    return tokenizer.decode(new, skip_special_tokens=True)

# ============================================================================
# 主流程
# ============================================================================
def run():
    import torch

    with open(TEST_DATA_PATH, "r", encoding="utf-8") as f:
        dataset = json.load(f)
    if TEST_MODE:
        dataset = dataset[:10]
        print(f"[TEST MODE] {len(dataset)} items")
    else:
        print(f"Loaded {len(dataset)} items")

    model, tokenizer = load_model()

    result_path = os.path.join(OUTPUT_DIR, "p0_v2_results.jsonl")
    summary_path = os.path.join(OUTPUT_DIR, "p0_v2_summary.json")
    detail_path  = os.path.join(OUTPUT_DIR, "p0_v2_details.json")

    # 断点
    done_ids = set()
    if os.path.exists(result_path):
        with open(result_path, "r", encoding="utf-8") as f:
            for line in f:
                try: done_ids.add(json.loads(line)["id"])
                except: pass
    if done_ids: print(f"Resume: {len(done_ids)} done")

    results = []
    details = []

    for idx, item in enumerate(dataset):
        did = item.get("id", str(idx))
        if did in done_ids: continue

        q = get_question(item)
        gold = get_gold(item)
        gold_prog = get_gold_program(item)
        steps = count_steps(gold_prog)

        if not q or not gold:
            print(f"  [SKIP] {did}")
            continue

        ctx = render_context(item)

        # ── 极简单 prompt，不用 Few-shot，不加 chat template ──
        prompt = f"""Financial Report:
{ctx}

Question: {q}
Answer:"""

        # ── Self-Consistency ──
        sample_results = []  # [(program, executed_value), ...]

        for s in range(SELF_CONSISTENCY_N):
            temp = TEMPERATURE if SELF_CONSISTENCY_N > 1 else 0.01
            raw = generate(model, tokenizer, prompt, temp)

            # P0-1: 提取 Program → 执行
            prog = extract_program(raw)
            if prog:
                exe_val = execute_program(prog)
                if exe_val is not None:
                    sample_results.append((prog, exe_val))
                    continue

            # Fallback: 从 <answer> 标签提取
            ans_val = extract_answer(raw)
            if ans_val is not None:
                sample_results.append(("(no program)", ans_val))

        # ── 投票 ──
        if sample_results:
            values = [v for _, v in sample_results]
            rounded = [round(v, 6) if abs(v) >= 1e-12 else 0.0 for v in values]
            counter = Counter(rounded)
            best_val, best_count = counter.most_common(1)[0]
            best_prog = next((p for p, v in sample_results if abs(v - best_val) < 1e-9), None)
            final_answer = best_val
            vote_info = f"{best_count}/{len(sample_results)}"
        else:
            final_answer = None
            best_prog = None
            vote_info = "0/0"

        ok = answers_match(final_answer, gold)

        results.append({
            "id": did, "question": q, "gold": gold, "gold_program": gold_prog,
            "steps": steps, "extracted_program": best_prog,
            "executed_answer": final_answer, "vote_info": vote_info,
            "correct": ok, "sample_count": len(sample_results),
        })
        details.append({
            "index": idx, "question": q, "gold_answer": gold,
            "extracted_pred": final_answer, "is_correct": ok,
        })

        status = "OK" if ok else "ERR"
        print(f"  [{status}] {idx+1}/{len(dataset)} {did} steps={steps} "
              f"gold={gold} pred={final_answer} prog={best_prog is not None} vote={vote_info}")

        if len(results) % 10 == 0:
            _save(results, result_path)

    _save(results, result_path)

    # 统计
    total = len(results)
    correct = sum(1 for r in results if r["correct"])
    acc = correct / total if total else 0

    buckets = {"1-step": [], "2-step": [], "3+-step": []}
    for r in results:
        s = r["steps"]
        bk = "1-step" if s <= 1 else ("2-step" if s == 2 else "3+-step")
        buckets[bk].append(r["correct"])

    # 统计 Program 命中率
    with_prog = sum(1 for r in results if r["extracted_program"] and r["extracted_program"] != "(no program)")

    breakdown = {}
    for k, res in buckets.items():
        if res:
            acc_k = sum(res) / len(res)
            breakdown[k] = {"total": len(res), "correct": sum(res),
                           "accuracy": round(acc_k, 4), "accuracy_pct": f"{acc_k*100:.2f}%"}

    summary = {
        "model": "Qwen2.5-7B-Instruct + V_GT LoRA + P0 v2 (原生格式, 无Few-shot)",
        "base_model_path": BASE_MODEL_PATH, "lora_path": LORA_PATH,
        "test_data": TEST_DATA_PATH,
        "p0_methods": [
            "P0-1: Program Executor (parse Program: line → deterministic execution)",
            "P0-2: Self-Consistency (N=5 majority vote on executed values)",
        ],
        "self_consistency_n": SELF_CONSISTENCY_N,
        "temperature": TEMPERATURE,
        "total": total, "correct": correct,
        "overall_accuracy": round(acc, 4),
        "overall_accuracy_pct": f"{acc*100:.2f}%",
        "program_hit_rate": f"{with_prog}/{total} ({with_prog/total*100:.1f}%)",
        "breakdown_by_steps": breakdown,
    }

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    with open(detail_path, "w", encoding="utf-8") as f:
        json.dump(details, f, indent=2, ensure_ascii=False)

    print(f"\n{'='*50}")
    print(f"  P0 v2: {correct}/{total} = {acc*100:.2f}%")
    print(f"  Program hit: {with_prog}/{total} ({with_prog/total*100:.1f}%)")
    for k, v in breakdown.items():
        print(f"  {k:12s} {v['correct']:4d}/{v['total']:4d} = {v['accuracy_pct']}")
    print(f"{'='*50}")


def _save(results, path):
    with open(path, "w", encoding="utf-8") as f:
        for r in results:
            slim = {k: v for k, v in r.items()}
            f.write(json.dumps(slim, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    run()
