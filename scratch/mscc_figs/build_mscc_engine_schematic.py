#!/usr/bin/env python
"""Generate editable pure-vector SVG, PDF, PNG, and TIFF MSCC engine schematic.

Double-column width fixed at 183 mm (518.74 pt), 1 unit = 1 pt.
Uses explicit geometric dashed subpaths so dashed feedback lines survive PyMuPDF
SVG-to-PDF conversion identically across SVG, PDF, PNG, and TIFF exports.
"""

from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path
from xml.sax.saxutils import escape

import pymupdf
from PIL import Image


ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "results" / "mscc-engine-visualization"
QA_DIR = Path(__file__).resolve().parent / "qa"
STEM = "mscc_engine_state_architecture"
SKILL_SCRIPTS = Path.home() / ".codex" / "skills" / "nature-figure" / "scripts"

W_MM = 183.0
H_MM = 144.0
MM_TO_PT = 72.0 / 25.4
W_PT = W_MM * MM_TO_PT  # 518.74 pt
H_PT = H_MM * MM_TO_PT  # 408.19 pt

FONT_STACK = "Arial, Noto Sans CJK SC, Liberation Sans, sans-serif"

INK = "#1A202C"
SLATE_STROKE = "#64748B"
SLATE_FILL = "#F4F6F8"
TEAL_STROKE = "#1B6B8F"
TEAL_FILL = "#EAF4F8"
TEAL_BADGE = "#1B6B8F"
CORAL_STROKE = "#C0392B"
CORAL_FILL = "#FDF2F2"
GREEN_ACCENT = "#1E7D5A"


def _arrow_marker(mid: str, color: str) -> str:
    return (
        f'<marker id="{mid}" viewBox="0 0 8 8" refX="7" refY="4" '
        f'markerWidth="5.2" markerHeight="5.2" orient="auto-start-reverse">'
        f'<path d="M 0.5 1.2 L 7.5 4 L 0.5 6.8 z" fill="{color}"/></marker>'
    )


def _text(
    x: float,
    y: float,
    content: str,
    *,
    size: float = 5.4,
    weight: str = "normal",
    fill: str = INK,
    anchor: str = "middle",
) -> str:
    return (
        f'<text x="{x:.2f}" y="{y:.2f}" font-family="{FONT_STACK}" '
        f'font-size="{size:.2f}" font-weight="{weight}" fill="{fill}" '
        f'text-anchor="{anchor}">{escape(content)}</text>'
    )


def _step_badge(x: float, y: float, num: str, fill: str = TEAL_BADGE) -> str:
    return (
        f'<circle cx="{x:.2f}" cy="{y:.2f}" r="5.0" fill="{fill}"/>'
        + _text(x, y + 1.9, num, size=5.3, weight="bold", fill="#FFFFFF", anchor="middle")
    )


def _dashed_polyline_svg(
    points: list[tuple[float, float]],
    *,
    dash: float = 5.8,
    gap: float = 3.4,
    stroke: str = TEAL_STROKE,
    stroke_width: float = 1.35,
    arrow_marker_id: str | None = "arrow-teal",
) -> str:
    """Build explicit SVG subpath dashes + final solid tip so MuPDF PDF preserves dashes."""
    if len(points) < 2:
        return ""
    d_cmds: list[str] = []
    # Leave final 9 pt of last segment solid so marker-end arrowhead attaches cleanly.
    last_x0, last_y0 = points[-2]
    last_x1, last_y1 = points[-1]
    last_len = math.hypot(last_x1 - last_x0, last_y1 - last_y0)
    tip_reserve = min(9.0, last_len * 0.6) if arrow_marker_id else 0.0

    for idx in range(len(points) - 1):
        x0, y0 = points[idx]
        x1, y1 = points[idx + 1]
        seg_len = math.hypot(x1 - x0, y1 - y0)
        if seg_len <= 1e-6:
            continue
        ux, uy = (x1 - x0) / seg_len, (y1 - y0) / seg_len
        usable_len = seg_len - tip_reserve if (idx == len(points) - 2 and tip_reserve > 0) else seg_len
        pos = 0.0
        while pos < usable_len - 1e-3:
            end_pos = min(pos + dash, usable_len)
            sx, sy = x0 + ux * pos, y0 + uy * pos
            ex, ey = x0 + ux * end_pos, y0 + uy * end_pos
            d_cmds.append(f"M {sx:.2f} {sy:.2f} L {ex:.2f} {ey:.2f}")
            pos += dash + gap

    out = [
        f'<path d="{" ".join(d_cmds)}" fill="none" stroke="{stroke}" stroke-width="{stroke_width:.2f}" stroke-linecap="butt"/>'
    ]
    if arrow_marker_id and tip_reserve > 0:
        ux, uy = (last_x1 - last_x0) / last_len, (last_y1 - last_y0) / last_len
        tx0, ty0 = last_x1 - ux * tip_reserve, last_y1 - uy * tip_reserve
        out.append(
            f'<line x1="{tx0:.2f}" y1="{ty0:.2f}" x2="{last_x1:.2f}" y2="{last_y1:.2f}" '
            f'stroke="{stroke}" stroke-width="{stroke_width:.2f}" marker-end="url(#{arrow_marker_id})"/>'
        )
    return "\n".join(out)


def _box(
    gid: str,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    lines: list[tuple[str, str]],
    *,
    fill: str = SLATE_FILL,
    stroke: str = SLATE_STROKE,
    stroke_width: float = 1.0,
    rx: float = 3.5,
    title_color: str = INK,
) -> str:
    cx = x + w / 2.0
    parts = [
        f'<g id="{gid}">',
        (
            f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" '
            f'rx="{rx:.2f}" fill="{fill}" stroke="{stroke}" stroke-width="{stroke_width:.2f}"/>'
        ),
    ]
    n_rows = 1 + len(lines)
    if n_rows == 3 and h >= 84.0:
        y0 = y + 17.5
        step = 28.0
    else:
        usable = h - 10.0
        step = usable / n_rows
        y0 = y + 5.0 + step * 0.50 + 2.0
    parts.append(_text(cx, y0, title, size=6.0, weight="bold", fill=title_color))
    for i, (line, color) in enumerate(lines, start=1):
        ly = y0 + i * step
        parts.append(_text(cx, ly, line, size=5.35, weight="normal", fill=color))
    parts.append("</g>")
    return "\n".join(parts)


def build_svg() -> str:
    elems: list[str] = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" '
            f'width="{W_MM:.1f}mm" height="{H_MM:.1f}mm" '
            f'viewBox="0 0 {W_PT:.2f} {H_PT:.2f}">'
        ),
        "<defs>",
        _arrow_marker("arrow-slate", SLATE_STROKE),
        _arrow_marker("arrow-teal", TEAL_STROKE),
        _arrow_marker("arrow-coral", CORAL_STROKE),
        "</defs>",
        f'<rect x="0" y="0" width="{W_PT:.2f}" height="{H_PT:.2f}" fill="#FFFFFF"/>',
    ]

    # Top-level zone containers (top=8, bottom=348 -> height=340; Zone 1 starts at x=15 so left feedback x=7.5 sits completely outside)
    elems.append(
        '<g id="c:zone1_init">'
        '<rect x="15.0" y="8.0" width="146.0" height="340.0" rx="5.0" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="0.9"/>'
        + _text(88.0, 21.0, "1. 双模初态接入与 11D 状态映射", size=6.7, weight="bold", fill=INK)
        + "</g>"
    )
    elems.append(
        '<g id="c:zone2_engine">'
        '<rect x="184.0" y="8.0" width="160.0" height="340.0" rx="5.0" fill="#FFFFFF" stroke="#1B6B8F" stroke-width="1.2"/>'
        + _text(264.0, 21.0, "2. MSCC 正向引擎与物理守恒核", size=6.7, weight="bold", fill=TEAL_BADGE)
        + "</g>"
    )
    elems.append(
        '<g id="c:zone3_loop">'
        '<rect x="371.0" y="8.0" width="143.5" height="340.0" rx="5.0" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="0.9"/>'
        + _text(442.75, 21.0, "3. RPT 门控双闭环与滚动重辨识", size=6.7, weight="bold", fill=INK)
        + "</g>"
    )

    # Zone 1 boxes (x=33..154, w=121 -> inner rail x=22.5 inside Zone 1, outer feedback x=7.5 outside Zone 1)
    elems.append(
        _box(
            "n:obs_input",
            33.0,
            34.0,
            121.0,
            48.0,
            "外源 0.1C Q-V / 原生检查点",
            [
                ("200D Q-V (M/D/H 改写) 或 188D 原生状态", INK),
            ],
            fill=SLATE_FILL,
            stroke=SLATE_STROKE,
        )
    )
    elems.append(
        _box(
            "n:mode_b",
            33.0,
            98.0,
            121.0,
            64.0,
            "[Mode B] 冷启动路径 (RPT0 / 外源)",
            [
                ("SBI_0.1C 200D 快照反演 11D 参数", INK),
                ("run_bol_rpt 建初态; 累计 Ah 归零", INK),
            ],
            fill=SLATE_FILL,
            stroke=SLATE_STROKE,
        )
    )
    # Zone 1 Mode A sub-container
    elems.append(
        '<g id="c:mode_a">'
        '<rect x="28.0" y="175.0" width="129.0" height="165.0" rx="4.0" fill="#F7FBFD" stroke="#1B6B8F" stroke-width="0.9"/>'
        + _text(92.5, 188.0, "Mode A 原生热加载 (RPT ≥ 200)", size=5.7, weight="bold", fill=TEAL_BADGE)
        + "</g>"
    )
    elems.append(
        _box(
            "n:cond_11d",
            33.0,
            196.0,
            121.0,
            64.0,
            "多 RPT 条件 11D 推理",
            [
                ("204D SVD-4 白化流 (RPT200/300/400)", INK),
                ("未覆盖相位 → snapshot_0p1c 回退", CORAL_STROKE),
            ],
            fill=TEAL_FILL,
            stroke=TEAL_STROKE,
            stroke_width=1.0,
        )
    )
    elems.append(
        _box(
            "n:proj_dae",
            33.0,
            274.0,
            121.0,
            60.0,
            "无泄状态投影与 1×DAE 一致化",
            [
                ("Handoff → εs / cs 投影保留梯度", INK),
                ("Target Identity 校验防重复计入", INK),
            ],
            fill=TEAL_FILL,
            stroke=TEAL_STROKE,
            stroke_width=1.1,
        )
    )

    # Zone 2 boxes (x=192..336, w=144; aligned rows y=34..122, 142..230, 250..338; height=88 -> row step=26pt!)
    elems.append(
        _box(
            "n:mscc_forward",
            192.0,
            34.0,
            144.0,
            88.0,
            "★ 4+1+1 段式 P2D 步进引擎",
            [
                ("0.5C 备至 10%; 4×CC [C1..C4] 至 80%", INK),
                ("4.2V CV (0.175A) + 1C 返还 10% (×N 圈)", TEAL_BADGE),
            ],
            fill=TEAL_FILL,
            stroke=TEAL_STROKE,
            stroke_width=1.2,
            title_color=TEAL_BADGE,
        )
    )
    elems.append(
        _box(
            "n:conservation",
            192.0,
            142.0,
            144.0,
            88.0,
            "域边界演进与实时锂账闭合",
            [
                ("湿区/干孔分裂、储液混合与五通道分账", INK),
                ("空间积 <εs·cs> 修正; 反应锂 ±2e-9 mol", GREEN_ACCENT),
            ],
            fill=SLATE_FILL,
            stroke=TEAL_STROKE,
            stroke_width=1.0,
        )
    )
    elems.append(
        _box(
            "n:term_rpt",
            192.0,
            250.0,
            144.0,
            88.0,
            "终点名义 RPT 与原生状态导出",
            [
                ("0.1C 充放提取 100 点 Q-V 与完整性校验", INK),
                ("Mode A/B 导出下一 RPT 检查点与 LAM", INK),
            ],
            fill=SLATE_FILL,
            stroke=SLATE_STROKE,
        )
    )

    # Zone 3 boxes (x=378..507, w=129; exact row parity with Zone 2)
    elems.append(
        _box(
            "n:rpt_gate",
            378.0,
            34.0,
            129.0,
            88.0,
            "严格 RPT 门控校验",
            [
                ("比对真实 0.1C RPT / p2d_anchor 观测", INK),
                ("拒收 surrogate/未完成; uncalibrated 尺度", CORAL_STROKE),
            ],
            fill=CORAL_FILL,
            stroke=CORAL_STROKE,
            stroke_width=1.0,
        )
    )
    elems.append(
        _box(
            "n:track_a",
            378.0,
            142.0,
            129.0,
            88.0,
            "Track A + Twin 联合同化",
            [
                ("32 粒子 Liu-West 收缩 SEI; 冻结 5 弱维", INK),
                ("9D Twin 加权 + SOH 钳位; Track B 冻结", TEAL_BADGE),
            ],
            fill=TEAL_FILL,
            stroke=TEAL_STROKE,
            stroke_width=1.1,
        )
    )
    elems.append(
        _box(
            "n:roll_reid",
            378.0,
            250.0,
            129.0,
            88.0,
            "滚动重辨识与 OOD 安全守卫",
            [
                ("新检查点重抽 11D; +56..+132σ 降有效率", INK),
                ("RPT500 未覆盖相位 → snapshot 回退", CORAL_STROKE),
            ],
            fill=SLATE_FILL,
            stroke=SLATE_STROKE,
        )
    )

    # Connectors (ALL step badges sit in clear whitespace)
    # 1b: obs_input -> mode_b
    elems.append(
        '<g id="e:init_mode_b">'
        '<line x1="93.5" y1="82.0" x2="93.5" y2="97.0" stroke="#64748B" stroke-width="1.15" marker-end="url(#arrow-slate)"/>'
        "</g>"
    )
    # 1a: obs_input (33, 58) -> inner rail x=22.5 -> cond_11d (33, 218)
    elems.append(
        '<g id="e:init_mode_a">'
        '<polyline points="33.0,58.0 22.5,58.0 22.5,218.0 32.0,218.0" fill="none" stroke="#1B6B8F" stroke-width="1.2" marker-end="url(#arrow-teal)"/>'
        "</g>"
    )
    elems.append(_step_badge(22.5, 42.0, "1"))

    # 1c: cond_11d -> proj_dae
    elems.append(
        '<g id="e:cond_to_proj">'
        '<line x1="93.5" y1="260.0" x2="93.5" y2="273.0" stroke="#1B6B8F" stroke-width="1.2" marker-end="url(#arrow-teal)"/>'
        "</g>"
    )

    # Corridor Zone 1 -> Zone 2 (x=161..184 -> rails x=169 & x=176)
    elems.append(
        '<g id="e:mode_b_to_mscc">'
        '<polyline points="154.0,130.0 168.0,130.0 168.0,64.0 191.0,64.0" fill="none" stroke="#64748B" stroke-width="1.15" marker-end="url(#arrow-slate)"/>'
        "</g>"
    )
    elems.append(
        '<g id="e:mode_a_to_mscc">'
        '<polyline points="154.0,304.0 176.0,304.0 176.0,92.0 191.0,92.0" fill="none" stroke="#1B6B8F" stroke-width="1.45" marker-end="url(#arrow-teal)"/>'
        "</g>"
    )
    elems.append(_step_badge(167.5, 194.0, "2"))

    # Zone 2 internal arrows
    elems.append(
        '<g id="e:mscc_to_cons">'
        '<line x1="264.0" y1="122.0" x2="264.0" y2="141.0" stroke="#1B6B8F" stroke-width="1.4" marker-end="url(#arrow-teal)"/>'
        "</g>"
    )
    elems.append(
        '<g id="e:cons_to_rpt">'
        '<line x1="264.0" y1="230.0" x2="264.0" y2="249.0" stroke="#1B6B8F" stroke-width="1.4" marker-end="url(#arrow-teal)"/>'
        "</g>"
    )
    elems.append(_step_badge(276.5, 132.0, "3"))

    # Corridor Zone 2 -> Zone 3 (x=344..371 -> rail x=354.5, badge at x=363.5)
    elems.append(
        '<g id="e:rpt_to_gate">'
        '<polyline points="336.0,294.0 354.5,294.0 354.5,78.0 377.0,78.0" fill="none" stroke="#1B6B8F" stroke-width="1.4" marker-end="url(#arrow-teal)"/>'
        "</g>"
    )
    elems.append(_step_badge(363.5, 194.0, "4"))

    # Zone 3 internal arrows
    elems.append(
        '<g id="e:gate_to_tracka">'
        '<line x1="442.5" y1="122.0" x2="442.5" y2="141.0" stroke="#1B6B8F" stroke-width="1.35" marker-end="url(#arrow-teal)"/>'
        "</g>"
    )
    elems.append(
        '<g id="e:tracka_to_roll">'
        '<line x1="442.5" y1="230.0" x2="442.5" y2="249.0" stroke="#1B6B8F" stroke-width="1.35" marker-end="url(#arrow-teal)"/>'
        "</g>"
    )
    elems.append(_step_badge(455.0, 132.0, "5"))

    # Dashed feedback return bus cleanly OUTSIDE Zone 1 along x=7.5 & y=367
    elems.append(
        '<g id="e:feedback_roll">'
        + _dashed_polyline_svg(
            [(442.5, 338.0), (442.5, 367.0), (7.5, 367.0), (7.5, 238.0), (32.0, 238.0)],
            dash=6.2,
            gap=3.6,
            stroke=TEAL_STROKE,
            stroke_width=1.35,
            arrow_marker_id="arrow-teal",
        )
        + _text(255.0, 360.0, "⑥ RPT 门控闭环滚动反馈: 导出原生检查点 + 收缩 SEI 后验 + 重辨识 11D 传入下一区间 Mode A", size=5.5, weight="bold", fill=TEAL_BADGE)
        + "</g>"
    )

    # Bottom inline legend strip (y=386..404)
    elems.append('<g id="c:legend">')
    elems.append('<line x1="34.0" y1="393.0" x2="62.0" y2="393.0" stroke="#1B6B8F" stroke-width="1.4" marker-end="url(#arrow-teal)"/>')
    elems.append(_text(67.0, 395.0, "主正向物理/状态流", size=5.4, fill=INK, anchor="start"))

    elems.append(
        _dashed_polyline_svg(
            [(145.0, 393.0), (178.0, 393.0)],
            dash=5.5,
            gap=3.2,
            stroke=TEAL_STROKE,
            stroke_width=1.35,
            arrow_marker_id="arrow-teal",
        )
    )
    elems.append(_text(183.0, 395.0, "跨区间闭环反馈", size=5.4, fill=INK, anchor="start"))

    elems.append('<rect x="255.0" y="388.5" width="12.0" height="8.5" rx="1.5" fill="#EAF4F8" stroke="#1B6B8F" stroke-width="1.0"/>')
    elems.append(_text(271.0, 395.0, "MSCC 双闭环核心模块", size=5.4, fill=INK, anchor="start"))

    elems.append('<rect x="356.0" y="388.5" width="12.0" height="8.5" rx="1.5" fill="#FDF2F2" stroke="#C0392B" stroke-width="1.0"/>')
    elems.append(_text(372.0, 395.0, "门控拦截 / 相位 OOD 安全回退", size=5.4, fill=CORAL_STROKE, anchor="start"))
    elems.append("</g>")

    elems.append("</svg>\n")
    return "\n".join(elems)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    QA_DIR.mkdir(parents=True, exist_ok=True)

    svg_path = OUT_DIR / f"{STEM}.svg"
    pdf_path = OUT_DIR / f"{STEM}.pdf"
    png_path = OUT_DIR / f"{STEM}.png"
    tiff_path = OUT_DIR / f"{STEM}.tiff"

    svg_content = build_svg()
    svg_path.write_text(svg_content, encoding="utf-8")

    svg_doc = pymupdf.open(stream=svg_content.encode("utf-8"), filetype="svg")
    pdf_bytes = svg_doc.convert_to_pdf()
    pdf_path.write_bytes(pdf_bytes)

    pdf_doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    page = pdf_doc[0]
    pix = page.get_pixmap(dpi=600, alpha=False)
    pix.save(str(png_path))
    img = Image.open(png_path)
    img.save(tiff_path, dpi=(600, 600), compression="tiff_lzw")

    svg_audit = subprocess.run(
        [sys.executable, str(SKILL_SCRIPTS / "audit_svg_schematic.py"), str(svg_path), "--json"],
        check=False,
        capture_output=True,
        text=True,
    )
    (QA_DIR / f"{STEM}.svg-audit.json").write_text(svg_audit.stdout or svg_audit.stderr, encoding="utf-8")
    print(f"SVG audit exit={svg_audit.returncode}:")
    print(svg_audit.stdout)

    pdf_text_audit = subprocess.run(
        [
            sys.executable,
            str(SKILL_SCRIPTS / "audit_pdf_text.py"),
            str(pdf_path),
            "--min-pt",
            "5.0",
            "--json",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    (QA_DIR / f"{STEM}.pdf-text-audit.json").write_text(
        pdf_text_audit.stdout or pdf_text_audit.stderr, encoding="utf-8"
    )
    print(f"PDF text audit exit={pdf_text_audit.returncode}:")
    print(pdf_text_audit.stdout)

    coll_audit = subprocess.run(
        [
            sys.executable,
            str(SKILL_SCRIPTS / "audit_figure_collisions.py"),
            str(pdf_path),
            "--json-out",
            str(QA_DIR / f"{STEM}.collision-audit.json"),
            "--overlay-pdf",
            str(QA_DIR / f"{STEM}.collision-audit.pdf"),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    print(f"Collision audit exit={coll_audit.returncode}:")
    print(coll_audit.stdout)
    print(f"PNG size: {img.size}, outputs saved under {OUT_DIR}")


if __name__ == "__main__":
    main()
