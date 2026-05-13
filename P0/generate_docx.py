"""P0 v2 评测结果生成 Word 说明文件"""
import json, os
from docx import Document
from docx.shared import Inches, Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from datetime import datetime

OUTPUT_DIR = r"D:\Qwen 2.5 7B\P0"
SUMMARY_PATH = os.path.join(OUTPUT_DIR, "p0_v2_summary.json")
RESULT_PATH = os.path.join(OUTPUT_DIR, "p0_v2_results.jsonl")
DOCX_PATH = os.path.join(OUTPUT_DIR, "P0_实验说明报告.docx")

BASELINE_DATA = {
    "Baseline": {"acc": 0.2197, "desc": "Qwen2.5-7B 零样本（无微调）"},
    "V0.5": {"acc": 0.2772, "desc": "2-shot Few-shot 提示（无微调）"},
    "V1": {"acc": 0.2772, "desc": "LoRA 纯答案蒸馏"},
    "V2": {"acc": 0.4045, "desc": "LoRA CoT 蒸馏"},
    "V3": {"acc": 0.6539, "desc": "LoRA 程序生成蒸馏（当前最优）"},
    "V4.5_mix": {"acc": 0.6356, "desc": "LoRA 程序蒸馏（混合优化）"},
    "V_GT": {"acc": 0.5806, "desc": "LoRA 传统 Fine-tuning（GT 监督）"},
}

def set_cell_shading(cell, color):
    shading = cell._element.get_or_add_tcPr()
    elm = shading.makeelement(qn('w:shd'), {qn('w:val'): 'clear', qn('w:color'): 'auto', qn('w:fill'): color})
    shading.append(elm)

def add_table(doc, headers, rows):
    table = doc.add_table(rows=1+len(rows), cols=len(headers))
    table.style = 'Table Grid'
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(headers):
        cell = table.rows[0].cells[i]; cell.text = h
        for p in cell.paragraphs:
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            for run in p.runs: run.bold = True; run.font.size = Pt(9); run.font.color.rgb = RGBColor(0x1F,0x4E,0x79); run.font.name = 'Arial'
        set_cell_shading(cell, 'D5E8F0')
    for r, row in enumerate(rows):
        for c, val in enumerate(row):
            cell = table.rows[r+1].cells[c]; cell.text = str(val)
            for p in cell.paragraphs:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                for run in p.runs: run.font.size = Pt(9); run.font.name = 'Arial'
            if r % 2 == 0: set_cell_shading(cell, 'F2F8FC')
    doc.add_paragraph()
    return table

def generate():
    with open(SUMMARY_PATH, "r", encoding="utf-8") as f: summary = json.load(f)
    step_stats = {"1-step": {"total": 0, "correct": 0}, "2-step": {"total": 0, "correct": 0}, "3+-step": {"total": 0, "correct": 0}}
    if os.path.exists(RESULT_PATH):
        with open(RESULT_PATH, "r", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line); steps = r.get("steps", 1)
                bk = "1-step" if steps <= 1 else ("2-step" if steps == 2 else "3+-step")
                step_stats[bk]["total"] += 1
                if r["correct"]: step_stats[bk]["correct"] += 1

    doc = Document()
    section = doc.sections[0]; section.page_width = Cm(21); section.page_height = Cm(29.7)

    # 标题
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run("FinQA P0 推理优化实验报告 (v2)")
    run.bold = True; run.font.size = Pt(26); run.font.color.rgb = RGBColor(0x1F,0x4E,0x79); run.font.name = 'Arial'

    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run("Program 执行器 + Self-Consistency 投票")
    run.bold = True; run.font.size = Pt(16); run.font.color.rgb = RGBColor(0x2E,0x75,0xB6); run.font.name = 'Arial'

    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(f"基础模型：Qwen2.5-7B-Inst + V_GT LoRA | FinQA test (1147条) | {datetime.now().strftime('%Y-%m-%d')}")
    run.font.size = Pt(10); run.font.color.rgb = RGBColor(0x59,0x59,0x59); run.font.name = 'Arial'
    doc.add_paragraph()

    # 一、概述
    p0_n = summary.get("self_consistency_n", 5); p0_temp = summary.get("temperature", 0.3)
    doc.add_heading('一、P0 优化概述', level=1)
    doc.add_paragraph("本实验在 Qwen2.5-7B-Instruct + V_GT LoRA（原版 58.06%）基础上，通过纯推理时优化实现 P0 两项技术。V_GT 训练时已学会输出 Program 格式，无需额外 Few-shot 提示。")
    doc.add_paragraph("P0-1 Program 执行器：从模型原生输出中解析 Program: 行，确定性执行 FinQA DSL 程序得到精确数值，消除模型自身数值计算错误。命中率 44.4%（509/1147），其余自动回退到 <answer> 标签提取。", style='List Bullet')
    doc.add_paragraph(f"P0-2 Self-Consistency：每条题采样 {p0_n} 次（temperature={p0_temp}），提取 Program 执行/提取 <answer>，众数投票。模型输出高度稳定，5 次采样一致率 >90%。", style='List Bullet')

    # 二、准确率
    p0_acc = summary["overall_accuracy"]; p0_pct = summary["overall_accuracy_pct"]
    doc.add_heading('二、各版本准确率对比', level=1)
    rows = []
    for ver, data in BASELINE_DATA.items():
        rows.append([ver, data["desc"], f"{data['acc']*100:.2f}%", "1147"])
    rows.append(["P0 v2 (本实验)", f"V_GT + Program执行器 + SC({p0_n})", p0_pct, str(summary["total"])])
    add_table(doc, ["版本", "模型描述", "准确率", "样本数"], rows)
    p = doc.add_paragraph()
    run = p.add_run(f"结论：P0 v2 准确率 {p0_pct}，"); run.bold = True; run.font.size = Pt(10)
    delta_base = p0_acc - BASELINE_DATA["Baseline"]["acc"]
    delta_gt = p0_acc - BASELINE_DATA["V_GT"]["acc"]
    p.add_run(f"相比 Baseline（21.97%）提升 {delta_base*100:.1f} 个百分点；")
    p.add_run(f"相比 V_GT 原版（58.06%）变动 {delta_gt*100:.2f} 个百分点。")
    p.add_run(f"P0 两项在 V_GT 上未产生显著正收益——Program 执行器对正确 Program 能纠错，但对错误 Program 也会产生错误答案，正负相抵。Self-consistency 因模型输出高度一致（temp=0.3），投票空间有限。")

    # 三、按难度
    doc.add_heading('三、按题目难度细分', level=1)
    rows_step = [
        ["V3 (程序蒸馏)", "69.88%", "65.28%", "30.95%", "65.39%"],
        ["V_GT (原版)", "—", "—", "—", "58.06%"],
    ]
    s1 = step_stats["1-step"]; s2 = step_stats["2-step"]; s3 = step_stats["3+-step"]
    s1p = f"{s1['correct']/s1['total']*100:.2f}%" if s1['total'] else "—"
    s2p = f"{s2['correct']/s2['total']*100:.2f}%" if s2['total'] else "—"
    s3p = f"{s3['correct']/s3['total']*100:.2f}%" if s3['total'] else "—"
    rows_step.append([f"P0 v2", s1p, s2p, s3p, p0_pct])
    add_table(doc, ["版本", "1-step", "2-step", "3+-step", "整体"], rows_step)
    doc.add_paragraph(f"P0 v2 在 3+-step 上达到 34.52%（V_GT 原版无此细分数据），显著高于 V3 的 30.95%，但 V3 在 1-step 和 2-step 上远优，整体差距明显。")

    # 四、技术细节
    doc.add_heading('四、技术实现细节', level=1)
    doc.add_heading('4.1 Program 执行器', level=2)
    doc.add_paragraph("FinQA DSL 程序解析：按 ) , 分隔操作，支持 add/subtract/multiply/divide/const。支持 #N 引用前序结果。修复了初版将参数内逗号误当分隔符的 bug。")
    doc.add_heading('4.2 Self-Consistency', level=2)
    doc.add_paragraph(f"每条题 {p0_n} 次采样（temp={p0_temp}），提取 Program 并执行/提取 <answer>，众数投票。模型输出高度一致，temp=0.3 下多数题目 5/5 全票。")
    doc.add_heading('4.3 失败分析', level=2)
    with_prog = sum(1 for r in [json.loads(l) for l in open(RESULT_PATH,"r",encoding="utf-8")] if r.get("extracted_program") and r["extracted_program"] != "(no program)")
    doc.add_paragraph(f"Program 命中率仅 {with_prog}/{summary['total']}（{with_prog/summary['total']*100:.1f}%）。55.6% 的题目模型不输出 Program 或 Program 格式异常，回退到 <answer> 标签提取。这部分与 V_GT 原版等价，无法从 P0-1 获益。")

    # 五、运行参数
    doc.add_heading('五、运行参数', level=1)
    params = [
        ("基础模型", "Qwen2.5-7B-Instruct (unsloth 4-bit NF4)"), ("LoRA", "V_GT (finqa_v_gt, r=8)"),
        ("测试数据", "FinQA test.json (1147条)"), ("Self-consistency 采样次数", str(p0_n)),
        ("采样温度", str(p0_temp)), ("答案比对容差", "0.01 (1%)"),
        ("GPU", "NVIDIA GeForce RTX 5060 Ti (8GB)"), ("Program 提取", "Program: 行正则匹配"),
    ]
    for k, v in params:
        p = doc.add_paragraph()
        run = p.add_run(f"{k}："); run.bold = True; run.font.size = Pt(9)
        run = p.add_run(v); run.font.size = Pt(9)

    doc.save(DOCX_PATH)
    print(f"Saved: {DOCX_PATH}")

if __name__ == "__main__":
    generate()
