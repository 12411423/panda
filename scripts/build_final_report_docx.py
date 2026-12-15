"""Build the revised Stage 1-6 comprehensive Word report directly from archived JSONs.

Run via:
  uv run --with python-docx --with numpy python scripts/build_final_report_docx.py
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "results/stage6_final_blind/figures"
OUTPUT_PATH = ROOT / "docs/Panda_SAC_完整实验过程与最终盲测总结报告.docx"

NAVY = RGBColor(0x1B, 0x36, 0x5D)
TEAL = RGBColor(0x0F, 0x76, 0x6E)
BLUE = RGBColor(0x2B, 0x5B, 0x84)
DARK = RGBColor(0x22, 0x22, 0x22)
MUTED = RGBColor(0x5A, 0x64, 0x70)
ACCENT_HEX = "1B365D"
TEAL_HEX = "0F766E"
ZEBRA_HEX = "F8FAFC"
HI_HEX = "E6F4F1"
BORDER_HEX = "CFD8E3"
CALLOUT_BG_HEX = "EEF4FB"
TEAL_BG_HEX = "ECFDF5"
WARN_BG_HEX = "FDF3EE"
WARN_BORDER_HEX = "C85A32"

CJK_FONT = "Noto Sans CJK SC"
LATIN_FONT = "Calibri"


def set_run_font(run, size_pt=9.5, bold=False, italic=False, color=DARK):
    run.font.size = Pt(size_pt)
    run.bold = bold
    run.italic = italic
    run.font.color.rgb = color
    run.font.name = LATIN_FONT
    rpr = run._r.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.insert(0, rfonts)
    rfonts.set(qn("w:ascii"), LATIN_FONT)
    rfonts.set(qn("w:hAnsi"), LATIN_FONT)
    rfonts.set(qn("w:eastAsia"), CJK_FONT)
    rfonts.set(qn("w:cs"), LATIN_FONT)


def configure_styles(doc: Document):
    for section in doc.sections:
        section.top_margin = Cm(1.45)
        section.bottom_margin = Cm(1.45)
        section.left_margin = Cm(1.7)
        section.right_margin = Cm(1.7)
        section.different_first_page_header_footer = True

        hdr = section.header
        hp = hdr.paragraphs[0]
        hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        hrun = hp.add_run("Franka Panda 7-DoF 动态避障分层强化学习 · 完整实验过程与 test400 盲测总结报告（修订版）")
        set_run_font(hrun, size_pt=8.2, color=MUTED)

        ftr = section.footer
        fp = ftr.paragraphs[0]
        fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r1 = fp.add_run("第 ")
        set_run_font(r1, size_pt=8.2, color=MUTED)
        fld_begin = OxmlElement("w:fldChar")
        fld_begin.set(qn("w:fldCharType"), "begin")
        instr = OxmlElement("w:instrText")
        instr.set(qn("xml:space"), "preserve")
        instr.text = " PAGE "
        fld_end = OxmlElement("w:fldChar")
        fld_end.set(qn("w:fldCharType"), "end")
        rp = fp.add_run()
        set_run_font(rp, size_pt=8.2, color=MUTED)
        rp._r.append(fld_begin)
        rp._r.append(instr)
        rp._r.append(fld_end)
        r2 = fp.add_run(" 页")
        set_run_font(r2, size_pt=8.2, color=MUTED)

    normal = doc.styles["Normal"]
    normal.font.name = LATIN_FONT
    normal.font.size = Pt(9.5)
    normal.font.color.rgb = DARK
    rpr = normal.element.get_or_add_rPr()
    rfonts = OxmlElement("w:rFonts")
    rfonts.set(qn("w:ascii"), LATIN_FONT)
    rfonts.set(qn("w:hAnsi"), LATIN_FONT)
    rfonts.set(qn("w:eastAsia"), CJK_FONT)
    rpr.insert(0, rfonts)


def set_cell_shading(cell, fill_hex):
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_pr.append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>'))


def set_cell_margins(cell, top=36, bottom=36, left=48, right=48):
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_mar = OxmlElement("w:tcMar")
    for name, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{name}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tc_mar.append(node)
    tc_pr.append(tc_mar)


def set_table_borders(table, accent=ACCENT_HEX):
    tbl_pr = table._tbl.tblPr
    tbl_pr.append(
        parse_xml(
            f'<w:tblBorders {nsdecls("w")}>'
            f'<w:top w:val="single" w:sz="6" w:space="0" w:color="{accent}"/>'
            f'<w:bottom w:val="single" w:sz="8" w:space="0" w:color="{accent}"/>'
            f'<w:insideH w:val="single" w:sz="4" w:space="0" w:color="{BORDER_HEX}"/>'
            f'<w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>'
            f"</w:tblBorders>"
        )
    )


def add_h1(doc: Document, text: str):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(4.5)
    p.paragraph_format.keep_with_next = True
    p._p.get_or_add_pPr().append(
        parse_xml(
            f'<w:pBdr {nsdecls("w")}>'
            f'<w:bottom w:val="single" w:sz="8" w:space="3" w:color="{ACCENT_HEX}"/>'
            f"</w:pBdr>"
        )
    )
    run = p.add_run(text)
    set_run_font(run, size_pt=12.4, bold=True, color=NAVY)
    return p


def add_h2(doc: Document, text: str):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(7.5)
    p.paragraph_format.space_after = Pt(2.5)
    p.paragraph_format.keep_with_next = True
    run = p.add_run(text)
    set_run_font(run, size_pt=10.5, bold=True, color=BLUE)
    return p


def add_body(doc: Document, text: str, space_after=4.0):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.2
    run = p.add_run(text)
    set_run_font(run, size_pt=9.4)
    return p


def add_footnote(doc: Document, text: str):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(4.0)
    p.paragraph_format.line_spacing = 1.15
    run = p.add_run(text)
    set_run_font(run, size_pt=8.1, color=MUTED)
    return p


def add_bullet(doc: Document, lead: str, body: str, space_after=2.5):
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Cm(0.55)
    p.paragraph_format.first_line_indent = Cm(-0.35)
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.17
    rd = p.add_run("•  ")
    set_run_font(rd, size_pt=9.4, bold=True, color=BLUE)
    if lead:
        rl = p.add_run(lead)
        set_run_font(rl, size_pt=9.4, bold=True, color=DARK)
    rb = p.add_run(body)
    set_run_font(rb, size_pt=9.4, color=DARK)
    return p


def add_callout(doc: Document, title: str, lines: list[tuple[str, str]], style="info"):
    bg = {"info": CALLOUT_BG_HEX, "teal": TEAL_BG_HEX, "warn": WARN_BG_HEX}[style]
    bdr = {"info": ACCENT_HEX, "teal": TEAL_HEX, "warn": WARN_BORDER_HEX}[style]
    tcol = {"info": NAVY, "teal": TEAL, "warn": RGBColor(0xA6, 0x3A, 0x1E)}[style]

    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    tbl.rows[0]._tr.get_or_add_trPr().append(parse_xml(f'<w:cantSplit {nsdecls("w")}/>'))
    cell = tbl.cell(0, 0)
    cell.width = Cm(17.6)
    set_cell_shading(cell, bg)
    set_cell_margins(cell, top=64, bottom=64, left=125, right=115)
    cell._tc.get_or_add_tcPr().append(
        parse_xml(
            f'<w:tcBorders {nsdecls("w")}>'
            f'<w:left w:val="single" w:sz="18" w:space="0" w:color="{bdr}"/>'
            f'<w:top w:val="none"/><w:right w:val="none"/><w:bottom w:val="none"/>'
            f"</w:tcBorders>"
        )
    )
    p0 = cell.paragraphs[0]
    p0.paragraph_format.space_before = Pt(0)
    p0.paragraph_format.space_after = Pt(2.8)
    rt = p0.add_run(title)
    set_run_font(rt, size_pt=9.9, bold=True, color=tcol)

    for idx, (lead, body) in enumerate(lines):
        p = cell.add_paragraph()
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(2.0 if idx < len(lines) - 1 else 0)
        p.paragraph_format.line_spacing = 1.15
        if lead:
            rl = p.add_run(lead)
            set_run_font(rl, size_pt=9.0, bold=True, color=DARK)
        rb = p.add_run(body)
        set_run_font(rb, size_pt=9.0, color=DARK)

    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(2.5)


def add_kpi_strip(doc: Document, items: list[tuple[str, str, str]]):
    tbl = doc.add_table(rows=1, cols=len(items))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    w = 17.6 / len(items)
    for j, (metric, value, sub) in enumerate(items):
        cell = tbl.cell(0, j)
        cell.width = Cm(w)
        set_cell_shading(cell, "F1F5F9" if j % 2 == 0 else "E6F4F1")
        set_cell_margins(cell, top=70, bottom=70, left=60, right=60)
        cell._tc.get_or_add_tcPr().append(
            parse_xml(
                f'<w:tcBorders {nsdecls("w")}>'
                f'<w:top w:val="single" w:sz="12" w:space="0" w:color="{TEAL_HEX if j % 2 else ACCENT_HEX}"/>'
                f'<w:bottom w:val="single" w:sz="4" w:space="0" w:color="{BORDER_HEX}"/>'
                f'<w:left w:val="single" w:sz="4" w:space="0" w:color="FFFFFF"/>'
                f'<w:right w:val="single" w:sz="4" w:space="0" w:color="FFFFFF"/>'
                f"</w:tcBorders>"
            )
        )
        p1 = cell.paragraphs[0]
        p1.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p1.paragraph_format.space_after = Pt(1.2)
        r1 = p1.add_run(metric)
        set_run_font(r1, size_pt=8.0, bold=True, color=MUTED)

        p2 = cell.add_paragraph()
        p2.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p2.paragraph_format.space_after = Pt(1.2)
        r2 = p2.add_run(value)
        set_run_font(r2, size_pt=13.0, bold=True, color=TEAL if j % 2 else NAVY)

        p3 = cell.add_paragraph()
        p3.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p3.paragraph_format.space_after = Pt(0)
        r3 = p3.add_run(sub)
        set_run_font(r3, size_pt=7.5, color=MUTED)

    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(2.5)


def add_table(doc: Document, headers, rows, widths_cm, alignments=None, highlight_rows=None, font_pt=8.0):
    highlight_rows = highlight_rows or set()
    alignments = alignments or [WD_ALIGN_PARAGRAPH.LEFT] + [WD_ALIGN_PARAGRAPH.RIGHT] * (len(headers) - 1)
    tbl = doc.add_table(rows=len(rows) + 1, cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    set_table_borders(tbl)

    hdr = tbl.rows[0]
    tr_pr = hdr._tr.get_or_add_trPr()
    tr_pr.append(parse_xml(f'<w:tblHeader {nsdecls("w")}/>'))
    tr_pr.append(parse_xml(f'<w:cantSplit {nsdecls("w")}/>'))
    for j, h in enumerate(headers):
        cell = hdr.cells[j]
        cell.width = Cm(widths_cm[j])
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        set_cell_shading(cell, ACCENT_HEX)
        set_cell_margins(cell, top=48, bottom=48, left=45, right=45)
        p = cell.paragraphs[0]
        p.alignment = alignments[j]
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        r = p.add_run(h)
        set_run_font(r, size_pt=font_pt, bold=True, color=RGBColor(0xFF, 0xFF, 0xFF))

    for i, row_vals in enumerate(rows):
        tr = tbl.rows[i + 1]
        tr._tr.get_or_add_trPr().append(parse_xml(f'<w:cantSplit {nsdecls("w")}/>'))
        is_hi = i in highlight_rows
        fill = HI_HEX if is_hi else (ZEBRA_HEX if i % 2 == 1 else None)
        for j, val in enumerate(row_vals):
            cell = tr.cells[j]
            cell.width = Cm(widths_cm[j])
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            if fill:
                set_cell_shading(cell, fill)
            set_cell_margins(cell, top=34, bottom=34, left=45, right=45)
            p = cell.paragraphs[0]
            p.alignment = alignments[j]
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.12
            r = p.add_run(str(val))
            set_run_font(r, size_pt=font_pt, bold=is_hi, color=TEAL if (is_hi and j in (0, 1, 2, 3, 4)) else DARK)

    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(2.5)


def add_figure(doc: Document, filename: str, caption: str, width_cm=16.5):
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(3)
    p_img.paragraph_format.space_after = Pt(1.5)
    p_img.paragraph_format.keep_with_next = True
    run = p_img.add_run()
    run.add_picture(str(FIG_DIR / filename), width=Cm(width_cm))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_before = Pt(0)
    p_cap.paragraph_format.space_after = Pt(5)
    rc = p_cap.add_run(caption)
    set_run_font(rc, size_pt=8.1, color=MUTED)


def fmt_metric(d: dict, n: int, pct: bool = True, decimals: int = 1) -> str:
    if d["mean"] is None:
        return "—"
    scale = 100.0 if pct else 1.0
    m = d["mean"] * scale
    s = d["std"] * scale
    suffix = "%" if pct else ""
    if n > 1:
        return f"{m:.{decimals}f}±{s:.{decimals}f}{suffix}"
    return f"{m:.{decimals}f}{suffix}"


def compute_holm_adjusted(s6: dict) -> dict[tuple[str, str], float]:
    """Holm-Bonferroni step-down adjustment across all 32 archived majority-vote McNemar tests."""
    items = []
    for sp in ("0x", "1x", "2x", "4x"):
        for cname, c in s6["paired_comparisons"][sp].items():
            items.append(((sp, cname), float(c["majority_vote_mcnemar"]["exact_p_value"])))
    items.sort(key=lambda kv: kv[1])
    m = len(items)
    adjusted = {}
    running_max = 0.0
    for rank, (key, p) in enumerate(items):
        adj = min(1.0, (m - rank) * p)
        running_max = max(running_max, adj)
        adjusted[key] = running_max
    return adjusted


def main():
    s6 = json.loads((ROOT / "results/stage6_final_blind/stage6_test400_summary.json").read_text())
    tr6 = json.loads((ROOT / "results/stage6_final_blind/stage6_train_status.json").read_text())
    s5 = json.loads((ROOT / "results/stage5_p1_p2_p3_20261214/stage5_summary.json").read_text())
    holm = compute_holm_adjusted(s6)

    doc = Document()
    configure_styles(doc)

    # ==========================================================================
    # Title Banner
    # ==========================================================================
    p_title = doc.add_paragraph()
    p_title.paragraph_format.space_before = Pt(0)
    p_title.paragraph_format.space_after = Pt(2.5)
    rt = p_title.add_run("Franka Panda 7-DoF 机械臂动态避障分层强化学习")
    set_run_font(rt, size_pt=18.0, bold=True, color=NAVY)

    p_sub = doc.add_paragraph()
    p_sub.paragraph_format.space_before = Pt(0)
    p_sub.paragraph_format.space_after = Pt(5)
    rs = p_sub.add_run("完整实验演进过程（Stage 1–6）与仓库内预锁定 400 场景独立盲测总结报告")
    set_run_font(rs, size_pt=11.6, bold=True, color=TEAL)

    p_meta = doc.add_paragraph()
    p_meta.paragraph_format.space_before = Pt(0)
    p_meta.paragraph_format.space_after = Pt(6.5)
    rm = p_meta.add_run(
        "实验平台：MuJoCo 3.17.0 / PyTorch 2.11+cu128 / SB3 2.8.0 (RTX 5090)   |   "
        "实验归档标签：stage6-test400-confirmed (c8899c5)   |   修订日期：2026-12-15"
    )
    set_run_font(rm, size_pt=8.2, color=MUTED)

    add_kpi_strip(doc, [
        ("dev160 5-Seed KSB", "98.9 ± 1.5%", "5-seed best/final 均值持平 (final 98.9±0.7%)"),
        ("test400 1x 动态 KSB", "86.9 ± 3.1%", "vs B3 +10.2pp (p_vote=5.7e-8) · all400 84.4%"),
        ("test400 4x 高速 KSB", "76.8 ± 3.7%", "vs B3 +15.0pp · vs H8 +11.9/+13.3pp (Holm通过)"),
        ("4x 仿真 CPU 计算延迟", "p99 = 1.90 ms", "步>20ms 0.088% · 回合>20ms 19.45% (max 196ms)"),
    ])

    add_callout(doc, "执行摘要（Executive Summary）", [
        ("研究问题与方法：", "面向 7-DoF Franka Panda 机械臂在墙障（wall）、凹槽（u_shape）与狭缝（narrow_passage）及动态运动环境下的无碰撞到达任务，提出基于全局复合几何规划（含 RRT-Connect 回退）与小尺度 7D 关节空间残差 SAC 的分层控制方法（B2-res015，68D 联合观测，残差尺度 0.015 rad）。"),
        ("演进路径：", "历时 6 个阶段（Stage 1–6），从原生 45D+3D SAC 基线（dev160 KSB 8.4%）出发，完成课件消融 M1→M4（52.6%）、稳态化实验（Exp4 44.2%）、heldout160 动/静态配对诊断、45D/3D 探索（Route A2 54.7%）、61D 观测升级（Route B1 81.1%），最终定位并解决 0.04 rad 残差反向抵消问题，直接训练 0.015 rad 残差策略。"),
        ("核心盲测结论：", "在评测前经 Git 锁定（def5c75）、与 dev160 及 heldout160 零种子/零几何重合的 test400 独立测试集（N=400，静态预筛 KSB=254，SHA-256 9825afaa95cb）上，5 个独立训练副本（best 权重）在 0x/1x/2x/4x 四档联合运动频率下 KSB 均排名第一，分别达 95.8±2.4%、86.9±3.1%、80.5±4.1% 和 76.8±3.7%（all400 为 93.1% / 84.4% / 77.6% / 73.6%，亦全档第一）。三个动态工况下相对 B3_online（+10.2/+10.8/+15.0 pp，p_vote ≤ 2.55×10⁻⁵）与同框架零残差 B2_res000（+12.1/+10.8/+13.0 pp，p_vote ≤ 4.06×10⁻⁵）均 5/5 seed 全胜；4x 高速下较 B0/B1_61D_H8 领先 +11.9/+13.3 pp（3/3 匹配 seed 全胜，全 32 项 Holm 校正后 p ≤ 0.00513）。静态 0x 各主流规划方案处于 94%–96% 平台期，2x 下对 H8 的 95% CI 跨 0；单步 p99 为 1.80–1.90 ms，但 4x 下仍有 19.45% 回合出现单步 >20 ms，硬实时与真机迁移仍待后续验证。"),
    ], style="teal")

    # ==========================================================================
    # Section 1: Problem & Benchmark Protocol
    # ==========================================================================
    add_h1(doc, "1. 研究背景、仿真任务定义与三级隔离评测协议")
    add_body(
        doc,
        "本课题基于 MuJoCo 物理引擎构建 7 自由度 Franka Emika Panda 机械臂动态避障仿真环境（PandaPaperLikeEnv / PandaHierEnv）。"
        "物理仿真步长 dt = 0.002 s，每步控制执行 10 个物理子步（仿真控制周期 20 ms，50 Hz），单回合固定视界 250 步（5.0 s）。"
        "任务从标准 franka_ready 姿态出发，工作空间内含 1–5 个半径 4 cm 的球形障碍物。源码（panda_paper_like.py）严格定义的回合成功判据为：在固定 250 步内至少有一次末端 TCP 与实时目标的距离不超过 10 cm（success_tolerance = 0.10 m，无持续驻留或末态滞留要求），且全回合机械臂与障碍物均未发生原生物理接触（ever_reached and not ever_collision）；另以 5 cm 阈值（accuracy_tolerance = 0.05 m）计算高精度到达指标与精度奖励。"
    )
    add_body(
        doc,
        "为防止在验证集上调参并汇报同集分数的数据泄漏，项目建立三级完全隔离评测集。所有场景在生成时均于初始静态几何下运行带 5 mm 裕度的 IK 与最多 800 次迭代的 7-DoF C-space RRT-Connect 预筛，将通过预筛的非 normal 场景定义为“静态预筛已知可解阻塞场景集（KSB）”。需要说明的是，solvable=False 仅表示有限预算预筛未找到解，而非物理不可解（实测 B2_res015 在 0x 下仍成功解出 test400 中 42 个预筛未通过窄道的 74.3%）；动态工况沿用同一组静态预筛标签，未逐速度重新判定动态可解性，故正文同时汇报 KSB 与全量 400 场景（all400）表现。"
    )

    add_table(
        doc,
        ["评测集", "定位与用途", "随机种子 / ID 前缀", "总场景", "静态预筛 KSB (wall/u/narrow)", "隔离性与锁定状态"],
        [
            ["dev160", "开发期验证、选模与课程推进", "70000 / 无前缀", "160", "95 (39 / 37 / 19)", "Stage 1 冻结，Stage 1–6 全程不变"],
            ["heldout160", "Stage 3–5 机制诊断与超参选型", "20261207 / ho_", "160", "97 (37 / 40 / 20)", "独立于 dev160；用于选定 H8 与 res=0.015"],
            ["test400 ★", "Stage 6 一次性确认性盲测", "202690000 / t400_", "400", "254 (99 / 97 / 58)", "评测前入 Git 锁定 SHA-256；零种子/零几何重合"],
        ],
        widths_cm=[2.1, 3.8, 2.9, 1.3, 3.5, 4.0],
        alignments=[WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT,
                    WD_ALIGN_PARAGRAPH.RIGHT, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.LEFT],
        highlight_rows={2},
        font_pt=8.0,
    )

    add_bullet(doc, "目标与障碍物联合运动频率协议（0x / 1x / 2x / 4x）：", "正式评测器（eval_route_b_formal.py）同步按倍率缩放目标与障碍物运动频率：0x 全部冻结；1x 目标 0.15 Hz / 障碍 0.20 Hz；2x 为 0.30 / 0.40 Hz；4x 为 0.60 / 0.80 Hz（运动振幅保持目标 1.5 cm、障碍 2.5 cm），故高倍率同时提升目标跟踪与动态避障难度。单元测试已验证外生目标与障碍物逐子步轨迹在不同方法间误差 < 1e-12，独立审计亦核实全部 49,600 回合同场景同速度的目标与障碍末态坐标完全一致。")
    add_bullet(doc, "安全与延迟审计口径：", "同步统计全程无碰撞率（no_collision）、首次干净到达后发生碰撞的回合数（post_reach_collision_count，布尔回合事件计数）、重规划次数、单步 CPU 计算延迟（含 actor 推理、env.step 物理仿真与在线重规划，排除 reset）之 p50/p95/p99/max，以及步级与回合级 >20 ms 超时率。")

    # ==========================================================================
    # Section 2: Full Experimental Journey (Stage 1 -> Stage 6)
    # ==========================================================================
    add_h1(doc, "2. 完整实验演进历程（Stage 1 → Stage 6）")
    add_body(
        doc,
        "全研究按六阶段闭环推进：复现基线 → 课件消融与稳态化 → 独立动/静态配对诊断 → 45D 探索与 61D/68D 架构升级 → 多 seed 受控验证 → 仓库内预锁定盲测。图 1 汇总了各阶段核心方法在 dev160 固定集（KSB=95）上的性能演进与对照（注意前 10 项为单 seed 历史对照，B2-res015 为 5-seed 均值±样本标准差）。"
    )

    add_figure(
        doc,
        "fig1_evolution_dev160.png",
        "图 1  Stage 1–6 核心方法性能演进与对照（dev160，N=95 KSB）：前十项为单 seed 历史对照（按架构阶段与性能排列），B2-res015 为 5 个独立 seed 均值±1 样本 SD（SD 表示跨 seed 离散程度，均值±SD 区间在数学上可能超出 100%；虚线为允许提前终止的历史静态几何规划基线 B3_static = 98.9%）。",
        width_cm=16.4,
    )

    add_table(
        doc,
        ["阶段", "核心代表方法", "观测 / 动作空间", "核心指标 (dev160 / heldout / t400)", "关键发现与阶段性决策"],
        [
            ["Stage 1\n基线建立", "B0 原生 SAC\nB1 固定航点\nB3_static 基线", "45D / 3D IK\n45D / 3D IK\n7D 几何规划", "dev160 KSB:\n8.4% / 9.5% / 98.9%", "无规划 45D SAC 难以绕过强遮挡；B3_static 给出静态几何规划参考 98.9%。"],
            ["Stage 2\n课件消融\n与稳态化", "M1→M2→M3→M4-v3\nB0-adaptive (45D)\nExp4 (buf600k+s25)", "45D / 3D IK\n45D / 3D IK\n45D / 3D IK", "dev160 best/final:\n7.4→32.6→44.2→52.6%(f:24.2%)\n37.9%/37.9% · Exp4 44.2%/44.2%", "可达性修正与课程有效，但 M4-v3 末段严重退化；Exp4 在该 600k 配置与 seed 上未观察到末段下降，但复杂绕行增益有限。"],
            ["Stage 3\n配对诊断", "heldout160 零训练\n动/静态配对消融", "45D+3D vs 7D\n静态 & 1x 动态", "heldout160 KSB:\nB3 92.8%→71.1%\nExp4 41.2%→35.1%", "定位 45D 观测盲区与 3D 动作通道局限；同时揭示复合在线几何规划 B3 在动态下大幅掉点。"],
            ["Stage 4\n路线 A/B\n探索", "Route A2 (45D 峰值)\nB0-61D / Route B1\nRoute B2 (0.04→0.015)", "45D / 3D IK\n61D / 3D IK\n68D / 7D 残差", "dev160: A2 54.7% · B0-61D 64.2% · B1 81.1%\nheldout 1x: B2(0.04) 18.6%→冻结0.015: 85.6%", "A2 取得所测 45D 方法 dev160 最高分（54.7%，heldout 1x 33.0%）；61D 带来大幅跃升；B2 发现 0.04 反向抵消，缩至 0.015 即质变。"],
            ["Stage 5\nP0–P3\n受控验证", "P1: M4-45D-matched\nP2: B0/B1/B2 3-seed\nP3: B2-res015 (s0)", "45D / 3D IK\n61D / 3D / 7D\n68D / 7D (0.015)", "heldout160 s0 61D 增益:\n+15.5~+44.3 pp (0x–4x)\nP3 dev160: 100.0%/98.9%", "P1（单 seed）量化 45D→61D 全速增益 +15.5~+44.3 pp；P2 暴露 B1_raw 高方差；P3 按 0.015 直接训练在 heldout160 1x 达 93.8%。"],
            ["Stage 6 ★\n确认盲测", "B2-res015 (5-seed)\nvs 全 11 方法族", "68D / 7D (0.015)\n4 档频率 × 400 场景", "dev160: 98.9±1.5% / 98.9±0.7%\nt400 KSB: 95.8 / 86.9 / 80.5 / 76.8%", "在预锁定场景、矩阵与统计流程下，确认 B2-res015 在动态三档对 B3/B2_res000 及 4x 对 H8 的显著优势。"],
        ],
        widths_cm=[1.6, 3.0, 2.5, 4.1, 6.4],
        alignments=[WD_ALIGN_PARAGRAPH.LEFT] * 5,
        highlight_rows={5},
        font_pt=7.7,
    )

    add_h2(doc, "2.1 从 Stage 2 停滞到 Stage 3–4 架构破局的三个根因")
    add_bullet(doc, "瓶颈 1 — 45D 观测缺少关节本体与全臂间隙：", "原始 45D 观测仅含末端位置与线速度、目标/航点相对位置及障碍物相对位置与障碍物速度，完全不包含 7 关节状态与非末端连杆距离，策略在狭缝和凹槽中难以避免肘部/前臂刮碰。")
    add_bullet(doc, "瓶颈 2 — 3D 末端 IK 缺少冗余构型动作通道：", "下层 SAC 仅输出 3D 末端增量再经阻尼伪逆 IK 解算至 7 关节（panda_paper_like.py），策略缺少独立调节 7 自由度冗余关节构型的动作通道。在已测试的 45D 方法中，Route A2 在 dev160 达到最高 54.7%（heldout160 1x 为 33.0%，Stage 3 Exp4 为 35.1%），难以在复杂动态遮挡中继续突破。")
    add_bullet(doc, "瓶颈 3 — 在线几何规划在动态场景下的滞后与失灵：", "B3_online 并非单纯 RRT，而是包含起点碰撞/目标 IK 检查、直接关节路径检查、候选中间点 IK 及 RRT-Connect 回退的复合在线规划与关节伺服流程（4x test400 全部 400 例末态来源为 candidate_ik 167、direct 84、start_in_collision 125、goal_ik_infeasible 15、rrt_connect 9）。在高频运动下，一旦障碍物侵入安全边界即触发 start_in_collision 或导致到达后碰撞，4x KSB 从静态 94.9% 跌至 61.8%。")

    # ==========================================================================
    # Section 3: Final Architecture (Route B2: 68D + 7D Joint Residual SAC)
    # ==========================================================================
    add_h1(doc, "3. 最终架构解析：68D 联合观测 + 7D 关节空间残差 SAC（B2-res015）")
    add_body(
        doc,
        "最终确定的 Route B2（B2-res015）将复合几何规划器生成的 C-space 关节路径作为名义先验，与 7D 关节空间小尺度残差 SAC 紧耦合：每步执行 q_cmd = clip_limits(q_curr + Δq_nom + 0.015 · a_SAC)，其中名义关节增量满足 ‖Δq_nom‖_∞ ≤ 0.04 rad，残差满足 ‖Δq_res‖_∞ ≤ 0.015 rad（叠加后理论单步增量上限 0.055 rad，再经关节限位裁剪）。严格对照 panda_paper_like.py 与 panda_hier.py 源码，三代观测与动作空间定义如下："
    )

    add_table(
        doc,
        ["架构代际", "源码精确观测维度与组成（panda_hier.py）", "动作与规划器协同", "核心特征与局限"],
        [
            ["45D 课件框架\n(M4 / Exp4 / A2)", "45D = TCP 位置(3) + TCP 线速度(3) + 目标相对位置(3) + 目标速度(3) + 激活航点相对位置(3) + 5 障碍物相对 TCP 位置与障碍物速度(30，空槽补零)", "3D 末端位移 → 阻尼伪逆 IK + 离散 3D 航点队列", "无关节本体与间隙信息，缺冗余姿态动作通道。"],
            ["61D 过渡方案\n(B0-61D / B1-61D)", "61D = 45D + 归一化关节位置 q_norm(7) + 归一化关节速度 qvel_norm(7) + 当前全臂最小间隙标量(1, 裁剪[-0.1,0.5]) + 航点终段标志 is_final_stage(1)", "3D 末端位移 → 阻尼伪逆 IK（无规划 B0 / 3D 航点 B1 / 8 cm 交接 H8）", "拥有全关节本体状态与全局间隙标量（无逐连杆间隙、危险连杆索引或法向）；B1_raw 跨 seed 波动大，H8 在 4x 掉点明显。"],
            ["68D+7D 终版 ★\n(Route B2-res015)", "68D = 61D + 归一化执行前候选名义关节增量 Δq_nom/joint_step(7)（执行期若重规划或安全复核失败可变化或归零）", "7D 关节残差：q_cmd = clip(q + Δq_nom + 0.015·a_SAC)，含名义路径段全臂安全复核", "兼具全关节本体/全局间隙/名义方向先验与 7D 连续关节修正；动态与高速遮挡全面领先。"],
        ],
        widths_cm=[2.6, 6.2, 4.4, 4.4],
        alignments=[WD_ALIGN_PARAGRAPH.LEFT] * 4,
        highlight_rows={2},
        font_pt=7.9,
    )

    add_h2(doc, "3.1 关键机理实证：残差尺度 0.04 → 0.015 rad 的反向抵消诊断与安全过滤消融")
    add_body(
        doc,
        "评测器（eval_route_b_formal.py）在首次到达之前且有效名义增量满足 ‖Δq_nom‖_∞ ≥ 0.01 rad 的步骤上，计算残差沿名义方向的投影比 ρ = (Δq_resᵀ Δq_nom) / ‖Δq_nom‖²，区分“反向投影率”（residual_cancel_rate，ρ < 0）与“完全抵消率”（residual_full_cancel_rate，ρ ≤ -1）："
    )
    add_bullet(doc, "冻结权重干预与重新训练双层证据：", "原始按 0.04 rad 训练的 B2_res040（seed0）在 heldout160 1x KSB 有效统计步骤中，83.4%（83.37%）存在反向投影（ρ < 0），其中 37.8%（37.76%）达到完全抵消（ρ ≤ -1），平均投影比为 -0.662，成功率仅 18.6%。冻结同一权重仅将执行残差尺度缩小至 0.015 rad 后，完全抵消率立即降至 0.00%（负投影率 47.5%，平均投影比 -0.016），KSB 成功率跃升至 85.6%（三个 seed 在 heldout160 1x 上分别由 18.6%/13.4%/39.2% 提升至 85.6%/71.1%/90.7%）；进一步按 0.015 rad 直接端到端重新训练（P3 seed0），同工况 KSB 达到 93.8%。")
    add_bullet(doc, "实证机理而非绝对数学禁令：", "将残差上限降至名义最大步长的 37.5% 并不能在数学上绝对排除 ρ ≤ -1（当名义步长小于 0.015 rad 如 0.012 rad 时仍可出现），代码中也无显式雅可比零空间投影算子。但在 test400 实测中，5-seed B2_res015 在 0x/1x/2x/4x 四档速度下的族平均完全抵消率仅为 0.015% / 0.020% / 0.024% / 0.058%（单副本最高为 4x seed2 的 0.153%，4x 负投影率约 25.4%），平均投影比维持在 +0.118 至 +0.150 的正向区间，表明策略在整体正向协同推进的同时保留了局部减速与微调能力。")
    add_bullet(doc, "附加单步安全过滤（B2_res015_shield）消融：", "即使 safety_shield=False，B2 仍对名义路径段执行全臂碰撞复核；附加 shield 是在残差叠加后的最终关节目标上增加基于当前障碍快照的单步碰撞过滤。test400 配对分析显示，无附加过滤与有附加过滤的 KSB 均值差在 0x/1x/2x/4x 为 +0.71 / +0.63 / +0.79 / +1.34 pp，全部动态 95% CI 均包含或触及 0（且 1x 可解窄道上 shield 版 72.1% 略高于无过滤版 70.3%），但附加过滤增加约 0.25 ms 的 p99 延迟。因此本报告选择未启用附加过滤的 B2_res015 作为主方法，保留 shield 版本作为安全消融对照。")

    # ==========================================================================
    # Section 4: Stage 6 test400 Blind Test Results & Statistical Confirmation
    # ==========================================================================
    add_h1(doc, "4. Stage 6 独立盲测（test400）完整结果与统计学验证")

    add_h2(doc, "4.1 Phase 6A：B2-res015 5-Seed 训练一致性（dev160 验证与 test400 逐副本表现）")
    add_body(
        doc,
        "全部 5 个独立随机种子（seed=0 来自 Stage 5，seed=1..4 来自 Stage 6）严格共享同一配置文件 panda_hier_routeB2_res015.yaml（SHA-256 34322ecd...）、600k 训练步与 CUDA 环境；best 权重按 dev160 固定 48 场景子集（每布局 12 场，含 36 场 KSB）选出，test400 盲测统一使用各副本的 best 权重（未在盲测集评测 final 权重）。表 4 显示 5 个副本在 dev160 端点上 best 与 final 均值持平（均为 98.9%），未出现明显末段塌陷（仅 seed=0/4 各少 1 场，seed=2 反而提升 2 场）。"
    )

    b2_s0_best = s5["jobs"]["p3_b2_res015_s0"]["dev160"]["best"]["known_solvable_blocked"]["success_rate"] * 100
    b2_s0_fin = s5["jobs"]["p3_b2_res015_s0"]["dev160"]["final"]["known_solvable_blocked"]["success_rate"] * 100
    b2_s0_all = s5["jobs"]["p3_b2_res015_s0"]["dev160"]["best"]["all_160"]["success_rate"] * 100

    train_rows = [[
        "seed=0 (Stage 5)", "525k", f"{b2_s0_best:.1f}%", f"{b2_s0_fin:.1f}%", f"{b2_s0_all:.1f}%",
        f"{s6['families']['0x']['B2_res015']['metrics']['known_solvable_blocked']['success_rate']['per_seed']['0']*100:.1f}%",
        f"{s6['families']['1x']['B2_res015']['metrics']['known_solvable_blocked']['success_rate']['per_seed']['0']*100:.1f}%",
        f"{s6['families']['2x']['B2_res015']['metrics']['known_solvable_blocked']['success_rate']['per_seed']['0']*100:.1f}%",
        f"{s6['families']['4x']['B2_res015']['metrics']['known_solvable_blocked']['success_rate']['per_seed']['0']*100:.1f}%",
    ]]
    best_steps = {1: "225k", 2: "250k", 3: "400k", 4: "225k"}
    dev_bests, dev_fins, dev_alls = [b2_s0_best], [b2_s0_fin], [b2_s0_all]
    for s in (1, 2, 3, 4):
        j = tr6["jobs"][f"b2_res015_s{s}"]["dev160"]
        db = j["best"]["summary"]["known_solvable_blocked"]["success_rate"] * 100
        df = j["final"]["summary"]["known_solvable_blocked"]["success_rate"] * 100
        da = j["best"]["summary"]["all_160"]["success_rate"] * 100
        dev_bests.append(db)
        dev_fins.append(df)
        dev_alls.append(da)
        train_rows.append([
            f"seed={s} (Stage 6)", best_steps[s], f"{db:.1f}%", f"{df:.1f}%", f"{da:.1f}%",
            f"{s6['families']['0x']['B2_res015']['metrics']['known_solvable_blocked']['success_rate']['per_seed'][str(s)]*100:.1f}%",
            f"{s6['families']['1x']['B2_res015']['metrics']['known_solvable_blocked']['success_rate']['per_seed'][str(s)]*100:.1f}%",
            f"{s6['families']['2x']['B2_res015']['metrics']['known_solvable_blocked']['success_rate']['per_seed'][str(s)]*100:.1f}%",
            f"{s6['families']['4x']['B2_res015']['metrics']['known_solvable_blocked']['success_rate']['per_seed'][str(s)]*100:.1f}%",
        ])
    train_rows.append([
        "5-Seed 均值 ± SD", "325±133k",
        f"{np.mean(dev_bests):.1f}±{np.std(dev_bests, ddof=1):.1f}%",
        f"{np.mean(dev_fins):.1f}±{np.std(dev_fins, ddof=1):.1f}%",
        f"{np.mean(dev_alls):.1f}±{np.std(dev_alls, ddof=1):.1f}%",
        fmt_metric(s6["families"]["0x"]["B2_res015"]["metrics"]["known_solvable_blocked"]["success_rate"], 5),
        fmt_metric(s6["families"]["1x"]["B2_res015"]["metrics"]["known_solvable_blocked"]["success_rate"], 5),
        fmt_metric(s6["families"]["2x"]["B2_res015"]["metrics"]["known_solvable_blocked"]["success_rate"], 5),
        fmt_metric(s6["families"]["4x"]["B2_res015"]["metrics"]["known_solvable_blocked"]["success_rate"], 5),
    ])

    add_table(
        doc,
        ["模型副本", "best 步", "dev KSB best", "dev KSB final", "dev all160 best", "t400 0x", "t400 1x", "t400 2x", "t400 4x"],
        train_rows,
        widths_cm=[2.8, 1.3, 2.0, 2.0, 2.3, 1.8, 1.8, 1.8, 1.8],
        alignments=[WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.CENTER] + [WD_ALIGN_PARAGRAPH.RIGHT] * 7,
        highlight_rows={5},
        font_pt=7.9,
    )

    add_h2(doc, "4.2 Phase 6B：全 11 方法族（31 条目，49,600 回合）test400 盲测主表")
    add_body(
        doc,
        "Phase 6B 在单线程数值库配置下串行执行全部 31 个条目 × 4 档速度 × 400 场景（49,600 回合）。表 5 列出全部 11 个方法族的 KSB 成功率、all400 全量表现、可解窄道成功率及 4x 尾延迟指标；图 2 与图 3 展示四档频率变化与四类布局分项。需要特别指出两项客观细节：在简单无遮挡 Normal 场景上 B2_res015（1x 90.4%、4x 86.8%）略低于 B3_online（93.0%、89.0%），在 1x Wall 上（92.5%）低于 B0_61D_H8（96.3%），但 B2_res015 的决定性优势集中在最难的 U-Shape 凹槽与 Narrow 狭缝（4x 分别领先 B3_online +14.6 pp 与 +18.6 pp），排除了靠简单场景拉高总分的可能。"
    )

    order = [
        ("B3_online", "B3_online 几何规划+伺服"),
        ("B2_res000", "B2_res000 零残差对照"),
        ("M4_45D_matched_raw", "M4_45D_matched_raw"),
        ("B0_61D_raw", "B0_61D_raw (无规划)"),
        ("B1_61D_raw", "B1_61D_raw (3D 航点)"),
        ("B1_61D_shield", "B1_61D_shield"),
        ("B0_61D_H8", "B0_61D_H8 (8cm 交接)"),
        ("B1_61D_H8", "B1_61D_H8 (8cm 交接)"),
        ("B1_61D_H8_cap04", "B1_61D_H8_cap04"),
        ("B2_res015", "B2_res015 ★ (本文终版)"),
        ("B2_res015_shield", "B2_res015_shield"),
    ]
    t5_rows = []
    for fam, label in order:
        n = s6["families"]["0x"][fam]["n_seeds"]
        ksb0 = s6["families"]["0x"][fam]["metrics"]["known_solvable_blocked"]
        ksb1 = s6["families"]["1x"][fam]["metrics"]["known_solvable_blocked"]
        ksb2 = s6["families"]["2x"][fam]["metrics"]["known_solvable_blocked"]
        ksb4 = s6["families"]["4x"][fam]["metrics"]["known_solvable_blocked"]
        all1 = s6["families"]["1x"][fam]["metrics"]["all_scenes"]["success_rate"]
        all4 = s6["families"]["4x"][fam]["metrics"]["all_scenes"]["success_rate"]
        nar4 = s6["families"]["4x"][fam]["metrics"]["narrow_passage_solvable"]["success_rate"]
        p99_4 = ksb4["step_latency_ms_p99"]["mean"]
        ep20_4 = ksb4["episodes_with_20ms_miss_rate"]["mean"] * 100
        t5_rows.append([
            f"{label} (n={n})",
            fmt_metric(ksb0["success_rate"], n),
            fmt_metric(ksb1["success_rate"], n),
            fmt_metric(ksb2["success_rate"], n),
            fmt_metric(ksb4["success_rate"], n),
            f"{all1['mean']*100 + 1e-9:.1f}/{all4['mean']*100 + 1e-9:.1f}%",
            fmt_metric(nar4, n),
            f"{p99_4:.2f} / {ep20_4:.1f}%",
        ])

    add_table(
        doc,
        ["方法族（seed 数）", "0x KSB", "1x KSB", "2x KSB", "4x KSB", "all400 1x/4x", "4x 窄道", "4x p99 / 回合>20ms"],
        t5_rows,
        widths_cm=[4.5, 1.75, 1.75, 1.75, 1.75, 1.9, 1.8, 2.4],
        alignments=[WD_ALIGN_PARAGRAPH.LEFT] + [WD_ALIGN_PARAGRAPH.RIGHT] * 7,
        highlight_rows={9},
        font_pt=7.7,
    )
    add_footnote(
        doc,
        "注：B3_online 实际沿用 results/stage2_overnight_20261207/exp4_buf600k_static25/effective_config.yaml（由 SpeedScaledAblationEnv 运行，无 15 步重规划冷却）；"
        "B2_res000 沿用 Stage 5 P3 配置（原生 joint_residual_7d 入口、15 步重规划冷却、残差置零）。B2_res015 四档 all400 均值依次为 93.1% / 84.4% / 77.6% / 73.6%，同样四档第一。"
    )

    add_figure(
        doc,
        "fig2_test400_speed_degradation.png",
        "图 2  test400 盲测集（KSB=254）在四档目标与障碍联合运动频率倍率下的成功率（横轴为等间距类别轴；阴影带表示 ±1 样本 SD）：4x 高速下 B2_res015 较 B3_online 领先 +15.0 pp、较 B0_61D_H8 领先 +11.9 pp。",
        width_cm=16.2,
    )

    add_figure(
        doc,
        "fig3_test400_layout_breakdown.png",
        "图 3  test400 四类布局分项成功率对比（Normal 为全量 100 场，Wall/U-Shape/Narrow 为静态预筛通过子集，误差棒为 ±1 SD）：B2_res015 在最复杂的凹槽与狭缝中拉开最大优势（4x 窄道 58.3% vs B3_online 39.7%）。",
        width_cm=16.5,
    )

    add_h2(doc, "4.3 确认性配对统计检验与多重比较敏感性（Exact McNemar + 分层 Bootstrap + Holm）")
    add_body(
        doc,
        "在 test400 全部 254 个 KSB 场景上执行严格配对推断（表 6 与图 4）：同时汇报跨 seed 均值差及条件场景分层 Bootstrap 95% CI（10,000 次重采样，按 wall/u_shape/narrow 分层）、逐场多数投票双侧精确 McNemar 检验原始 p_vote、对全部 32 项归档多数投票检验实施 Holm-Bonferroni 多重比较校正后的 p_Holm，以及单 seed 胜率。"
    )

    stat_rows = []
    for base, bname in [
        ("B3_online", "vs B3_online (几何规划+伺服)"),
        ("B2_res000", "vs B2_res000 (零残差对照)"),
        ("B0_61D_H8", "vs B0_61D_H8 (61D+H8)"),
        ("B1_61D_H8", "vs B1_61D_H8 (61D+H8)"),
    ]:
        row = [bname]
        for sp in ("1x", "2x", "4x"):
            c = s6["paired_comparisons"][sp][f"B2_res015_vs_{base}"]
            ci = c["bootstrap_95ci_pp"]
            pv = c["majority_vote_mcnemar"]["exact_p_value"]
            ph = holm[(sp, f"B2_res015_vs_{base}")]
            pv_s = f"{pv:.1e}" if pv < 0.01 else f"{pv:.3f}"
            ph_s = f"{ph:.1e}" if ph < 0.01 else f"{ph:.3f}"
            ci_s = f"[{ci[0]:+.2f},{ci[1]:+.2f}]" if (sp == "1x" and base == "B0_61D_H8") else f"[{ci[0]:+.1f},{ci[1]:+.1f}]"
            row.append(f"{c['mean_diff_pp']:+.1f}pp {ci_s}\np_vote={pv_s} · Holm={ph_s}")
        c1 = s6["paired_comparisons"]["1x"][f"B2_res015_vs_{base}"]["per_seed_mcnemar"]
        c2 = s6["paired_comparisons"]["2x"][f"B2_res015_vs_{base}"]["per_seed_mcnemar"]
        c4 = s6["paired_comparisons"]["4x"][f"B2_res015_vs_{base}"]["per_seed_mcnemar"]
        n_p = len(c4)
        w1 = sum(r["a_only_wins"] > r["b_only_wins"] for r in c1)
        w2 = sum(r["a_only_wins"] > r["b_only_wins"] for r in c2)
        w4 = sum(r["a_only_wins"] > r["b_only_wins"] for r in c4)
        row.append(f"1x:{w1}/{n_p} · 2x:{w2}/{n_p}\n4x:{w4}/{n_p}")
        stat_rows.append(row)

    add_table(
        doc,
        ["B2_res015 配对比较对象", "1x 均值差 / 95% CI / p", "2x 均值差 / 95% CI / p", "4x 均值差 / 95% CI / p", "单 seed 胜场"],
        stat_rows,
        widths_cm=[3.9, 3.85, 3.75, 3.75, 2.35],
        alignments=[WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.CENTER,
                    WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.CENTER],
        highlight_rows={0, 1},
        font_pt=7.7,
    )
    add_footnote(
        doc,
        "统计口径注：点估计与 95% Bootstrap CI 基于逐场跨训练 seed 平均成功率差，反映给定已训练模型副本条件下的场景抽样不确定性（未重采样训练 seed）；"
        "p_vote 为方法族逐场二值多数投票的双侧精确 McNemar 检验 p 值（检验对象不同于均值差）；Holm 为全 32 项归档多数投票检验的 Holm-Bonferroni 校正 p 值；"
        "对 H8 基线的逐 seed 比较仅使用共同训练 seed 0–2（4x 匹配 s0–s2 均值差为 +12.07 / +13.39 pp，与全方法族差 +11.94 / +13.25 pp 一致）。"
    )

    add_figure(
        doc,
        "fig4_test400_paired_ci_and_latency.png",
        "图 4  (a) B2_res015 相对四类基线的跨 seed 均值差（95% 条件分层 Bootstrap CI）与多数投票 p_vote；(b) 4x 联合运动下单步 CPU 计算延迟分位及 >20 ms 步级/回合级超时与最坏单步延迟审计。",
        width_cm=16.6,
    )

    add_callout(doc, "三级证据分级与系统机理/实时性审计要点", [
        ("1. 确认性强证据（Holm 校正后仍显著）：", "三个动态速度（1x/2x/4x）下，B2_res015 全部 15 项逐 seed 比较均胜过 B3_online 与 B2_res000（未校正单 seed 精确 McNemar 均满足 p ≤ 0.0357，最坏为 2x seed1 30:15），多数投票经全 32 项 Holm 校正后 p ≤ 0.00094（最大为 2x vs B2_res000 的 0.000933）；4x 高速下对 B0/B1_61D_H8 均 3/3 匹配 seed 全胜，Holm 校正后 p ≤ 0.00513（0.00513 / 0.00365）。"),
        ("2. 有限证据与未确立优势的边界：", "1x 下相对 B0/B1_61D_H8 存在正向增益（+3.60 / +5.70 pp，原始 p_vote = 0.0070 / 0.0052），但全 32 项 Holm 校正后 p = 0.098 / 0.084（且 1x vs B0_H8 CI 下限仅 +0.05 pp）；静态 0x 处于 94%–96% 平台期（四组 Bootstrap CI 均跨 0，原始 p_vote vs B3/B2_res000 为 0.039/0.012，Holm 后 0.347/0.147，单 seed 为 3/5 与 4/5 胜）；2x 下对 H8 的 CI 跨 0（[-0.55,+7.09] / [-0.10,+7.27]）。"),
        ("3. 增益来源解析（安全改善主导）：", "因 B2_res015 叠加单步上限 0.055 rad 大于 B2_res000 的 0.04 rad，两者差异代表“固定名义规划与执行框架下启用学习残差的系统净增益”。分解 4x KSB 可见：相对 B2_res000，到达率仅提高 +2.76 pp（94.09%→96.85%），而无碰撞率大幅提高 +11.57 pp（66.14%→77.72%），且首次干净到达后发生碰撞的回合数相对 B3_online 在四档减少 24.5%–68.6%（动态三档减少 24.5%–51.2%），说明主要收益来自安全避让而非单纯加速。"),
        ("4. 尾延迟与硬实时边界：", "单线程配置、串行仿真条件下，B2_res015 四档 p99 均 ≤ 1.90 ms、步级 >20 ms 超时率 0.026%–0.088%，优于 B3_online（4x 回合超时 22.44%）与 B2_res000（30.71%）；但 4x 下 B2_res015 仍有 19.45%（247/1,270）KSB 回合出现至少一次 >20 ms 超时，最坏单步达 195.92 ms（出现在 seed2 窄道场景 t400_narrow_passage_50，该回合共发生 4 次重规划），且仿真时钟不反馈墙钟延迟，硬实时执行能力尚未验证。"),
    ], style="info")

    # ==========================================================================
    # Section 5: Negative Findings & Engineering Safeguards
    # ==========================================================================
    add_h1(doc, "5. 负向探索、被证伪假设与工程防呆记录")
    add_table(
        doc,
        ["探索项 / 问题", "实测现象与定量证据（同集同速配对）", "根因诊断与工程处理"],
        [
            ["dense_xyz_waypoints 组合\n（Route A1）", "dev160 KSB 仅 26.3%，u_shape 可解 0.0%（对比 Route A2 64.9%，但两者同时变更了首达后持续无碰撞步奖励 clean_reach_step_bonus=15 与障碍接近惩罚 obstacle_proximity=12→6）。", "该组合配置引发高频重规划与震荡（尚缺仅切 dense 的单因素训练对照）；已弃用并保留可开关项。"],
            ["clean_goal_first_bonus=40\n（Stage 2 Exp2）", "dev160 KSB 由同配 M4-v3 的 52.6% 骤降至 16.8%，KSB 无碰撞率从 76.8% 跌至 29.5%。", "过强首达奖励破坏早期课程平衡并诱发激进碰撞；已弃用。"],
            ["Exp5 900k 退化与\nLR 键名拼写陷阱", "Exp5 900k 全量从 43.8% 降至 36.2%（normal 70%→45%），排查发现学习率未衰减。", "配置误写 learning_rate_final 而代码读取 learning_rate_end；已在 config.py 加入强校验报错守卫（退化可能亦含后期分布漂移）。"],
            ["B2 residual_scale=0.04\n（1:1 步长残差）", "heldout160 1x 下 3 个 seed 仅 18.6% / 13.4% / 39.2%；seed0 负投影率 83.4%、完全抵消率 37.8%（平均投影比 -0.662）。", "残差幅度等于名义上限导致频繁反向对冲；冻结缩至 0.015 即跃升至 85.6%/71.1%/90.7%（完全抵消 0%），按 0.015 重训达 93.8%。"],
            ["61D 下离散 3D 航点\n(B1_61D_raw)", "test400 0x/1x 跨 seed 标准差是 B0_61D_raw 的 2.53 倍和 2.27 倍（方差比 6.39 / 5.16 倍），均值低 3.0 / 3.3 pp（4x 25.3% 略高于 B0 24.0%）。", "具备 61D 本体与间隙观测后，离散 3D 航点稳定性较差；应直接升级至 7D 关节空间残差。"],
            ["test400 初版种子重合\n（20261214 vs 20261207）", "盲测前代码审核发现与 heldout160 存在 132 个 scene_seed 重合。", "零模型接触前即换用 seed=202690000，并在单测中强制断言与 dev160/heldout160 种子和几何双零重合。"],
        ],
        widths_cm=[3.5, 6.4, 7.7],
        alignments=[WD_ALIGN_PARAGRAPH.LEFT] * 3,
        font_pt=7.9,
    )

    # ==========================================================================
    # Section 6: Reproducible Artifacts & Outlook
    # ==========================================================================
    add_h1(doc, "6. 仓库归档资产清单与后续工程展望")
    add_body(
        doc,
        "当前仓库已归档锁定场景集、全部 5 个 B2-res015 best 权重与训练配置/日志、核心统计汇总、49,600 回合压缩逐场结果表以及全套评测/绘图/报告生成脚本（说明：s1–s4 的 final 权重 sac_panda.zip 及逐步原始延迟数组未入库，如需从头验证训练或逐子步延迟仍需重跑训练/评测脚本）。"
    )
    add_table(
        doc,
        ["资产类别", "仓库完整路径 / Git 标识", "内容与用途说明"],
        [
            ["关键 Git 版本", "def5c75（盲测前锁定）\nstage6-test400-confirmed @ c8899c5（实验归档）\n最新 main 提交（修订版报告、逐场压缩表与绘图脚本）", "清晰分离盲测锁定提交、实验结果归档 Tag 与后续文档/脚本提交，便于溯源核查。"],
            ["最终模型与配置", "configs/panda_hier_routeB2_res015.yaml\nresults/stage5_p1_p2_p3_20261214/p3_b2_res015_s0/\nresults/stage6_final_blind/b2_res015_s{1..4}/", "5 个独立 seed 的最优权重（sac_panda_best.zip）、manifest、effective_config、训练日志与 dev160 best/final 汇总。"],
            ["盲测集与逐场数据", "results/stage6_final_blind/test400_blind.json\nresults/stage6_final_blind/test400_manifest.json\nresults/stage6_final_blind/stage6_test400_summary.json\nresults/stage6_final_blind/test400_episodes_compact.json.gz", "400 场景预锁定盲测集（SHA-256 9825afaa95cb）、11 方法族统计汇总及 31 条目 49,600 回合紧凑逐场记录（支持第三方直接独立复算全部统计检验）。"],
            ["评测与制图脚本", "research/benchmark/eval_route_b_formal.py\nscripts/run_p1_p2_p3.py · scripts/run_stage6_final_blind.py\nscripts/generate_stage6_report_figures.py\nscripts/build_final_report_docx.py", "统一正式评测器（P0 冻结）、Stage 5/6 调度统计器，以及由归档 JSON 直接重建 4 张 300 DPI PNG 与本 Word 报告的脚本。"],
            ["高分辨率配图", "results/stage6_final_blind/figures/\nfig1_evolution_dev160.png · fig2_test400_speed_degradation.png\nfig3_test400_layout_breakdown.png · fig4_test400_paired_ci_and_latency.png", "4 张 300 DPI 高分辨率 PNG 位图（内嵌图片与磁盘文件哈希一致）。"],
        ],
        widths_cm=[2.6, 7.6, 7.4],
        alignments=[WD_ALIGN_PARAGRAPH.LEFT] * 3,
        font_pt=7.7,
    )

    add_h2(doc, "后续科研与工程落地方向")
    add_bullet(doc, "1. 机理进一步解耦（无需重开 test400）：", "在 heldout160 上增补“总单步增量裁剪至 0.04 rad 的 B2”及“同预算非学习前馈对照”，彻底剥离 0.055 vs 0.04 rad 动作预算与学习避障策略的各自贡献。")
    add_bullet(doc, "2. 硬实时化与真机迁移（未来工程目标）：", "将阻塞式 C-space 重规划异步解耦至独立线程并施加单次规划时间预算（Anytime RRT / 缓存轨迹修复），以消除 195 ms 级尾部尖峰；同时引入关节动力学随机化、执行延迟模拟与加加速度惩罚（Jerk Penalty，加速度变化率惩罚），再逐步对接 Franka FCI 1 kHz 底层阻抗控制。")
    add_bullet(doc, "3. 感知前端升级与 6-DoF 抓取拓展：", "以多目深度点云/体素 SDF 或球包络代理替换解析球体距离计算，并将末端到达推广至带姿态约束的 SE(3) 抓取与持物避障任务。")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUTPUT_PATH)
    print(f"REVISED DOCX GENERATED OK: {OUTPUT_PATH} ({OUTPUT_PATH.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
