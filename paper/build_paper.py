"""Build Version 3 (v3) of the Softsasi Enterprise AI Suite Technical Report (PDF + Markdown)
directly from verified CPU & Tesla T4 GPU evaluation artifacts, FSDP2/DDP training metrics,
and audited multi-modality evaluation contracts.
"""

import json
import os
from PIL import Image as PILImage, ImageDraw, ImageFont
from reportlab.lib import colors
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image as RLImage,
    Paragraph,
    Preformatted,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT = r"c:\Users\softs\Documents\Unsloth"
EVAL_DIR = os.path.join(ROOT, "softsasi-evals")
PAPER_DIR = os.path.join(EVAL_DIR, "paper")
os.makedirs(PAPER_DIR, exist_ok=True)


def _load_json(filename: str):
    p = os.path.join(EVAL_DIR, filename)
    if not os.path.exists(p):
        return []
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def load_all_results():
    return {
        "search_cpu": _load_json("results_search_cpu_50.json"),
        "search_gpu": _load_json("results_search_gpu.json"),
        "verify_gpu": _load_json("results_verify_gpu.json"),
        "commerce_gpu": _load_json("results_commerce_gpu.json"),
        "telemetry_4_14_24": _load_json("results_gpu_telemetry_4b_14b_24b.json"),
    }


def _load_font(size: int, bold: bool = False):
    candidates = (
        ["C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/calibrib.ttf"]
        if bold
        else ["C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/calibri.ttf"]
    )
    for p in candidates:
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def _find_mode(rows, mode):
    return next((r for r in rows if r.get("mode") == mode), None)


def generate_charts(data):
    """Render three high-DPI PNG figures for the v3 technical report."""
    W = 1600
    f_title = _load_font(27, bold=True)
    f_sub = _load_font(19, bold=True)
    f_lbl = _load_font(17, bold=False)
    f_lbl_b = _load_font(17, bold=True)
    f_val = _load_font(16, bold=True)
    f_sm = _load_font(15, bold=False)

    # --- Figure 1: Model Footprint (GB) & Observed SFT Training Loss Convergence ---
    f1_path = os.path.join(PAPER_DIR, "fig1_suite_scaling.png")
    img1 = PILImage.new("RGB", (W, 560), "#ffffff")
    d1 = ImageDraw.Draw(img1)
    d1.rectangle([0, 0, W - 1, 559], outline="#cbd5e1", width=2)
    d1.text((34, 18), "Figure 1: Softsasi Enterprise AI Suite — Quantized Footprint (GB) & SFT Loss Convergence", fill="#0f172a", font=f_title)

    # Panel (a)
    d1.text((34, 62), "(a) Q4_K_M Storage Footprint (GB, fits CPU -> 16 GB T4)", fill="#1e293b", font=f_sub)
    models = ["Search\n(0.8B)", "Verify\n(1.5B)", "ERP\n(4B)", "Order\n(8B)", "Kanban\n(14B)", "Publisher\n(24B)"]
    sizes_gb = [0.547, 0.986, 2.5, 5.0, 9.0, 14.3]
    lx0, ly0, lw, lh = 65, 110, 680, 340
    d1.line([lx0, ly0 + lh, lx0 + lw, ly0 + lh], fill="#64748b", width=2)
    for g in [5, 10, 15]:
        gy = int(ly0 + lh - (g / 16.5) * lh)
        d1.line([lx0, gy, lx0 + lw, gy], fill="#e2e8f0", width=1)
        d1.text((lx0 - 46, gy - 10), f"{g}G", fill="#64748b", font=f_sm)
    bw = 66
    gap = (lw - len(models) * bw) // (len(models) + 1)
    for i, (m, s) in enumerate(zip(models, sizes_gb)):
        x = lx0 + gap + i * (bw + gap)
        bh = max(6, int((s / 16.5) * lh))
        y = ly0 + lh - bh
        d1.rectangle([x, y, x + bw, ly0 + lh], fill="#2563eb")
        lbl_s = f"{s:.2f}G" if s < 1 else f"{s:.1f}G"
        d1.text((x + 6, y - 22), lbl_s, fill="#0f172a", font=f_val)
        for j, line in enumerate(m.split("\n")):
            d1.text((x + 2, ly0 + lh + 10 + j * 21), line, fill="#334155", font=f_lbl)

    # Panel (b)
    d1.text((830, 62), "(b) Observed SFT Loss Reduction (Step 1 vs. Final)", fill="#1e293b", font=f_sub)
    loss_models = ["Search\n(0.8B)", "ERP\n(4B)", "Order\n(8B)", "Kanban\n(14B)", "Publisher\n(24B)"]
    start_l = [0.4747, 2.0226, 1.9767, 0.3934, 6.8557]
    end_l = [0.0783, 0.0199, 0.0538, 0.0314, 3.0921]
    rx0, ry0, rw, rh = 855, 110, 690, 340
    d1.line([rx0, ry0 + rh, rx0 + rw, ry0 + rh], fill="#64748b", width=2)
    for lv in [2, 4, 6]:
        gy = int(ry0 + rh - (lv / 7.6) * rh)
        d1.line([rx0, gy, rx0 + rw, gy], fill="#e2e8f0", width=1)
        d1.text((rx0 - 36, gy - 10), f"{lv}.0", fill="#64748b", font=f_sm)
    d1.rectangle([1340, 62, 1362, 82], fill="#94a3b8")
    d1.text((1370, 60), "Start", fill="#334155", font=f_lbl)
    d1.rectangle([1445, 62, 1467, 82], fill="#059669")
    d1.text((1475, 60), "Final", fill="#334155", font=f_lbl)

    bw2 = 38
    grp_w = bw2 * 2 + 8
    gap2 = (rw - len(loss_models) * grp_w) // (len(loss_models) + 1)
    for i, (m, s0, s1) in enumerate(zip(loss_models, start_l, end_l)):
        x = rx0 + gap2 + i * (grp_w + gap2)
        h0 = max(6, int((s0 / 7.6) * rh))
        h1 = max(6, int((s1 / 7.6) * rh))
        d1.rectangle([x, ry0 + rh - h0, x + bw2, ry0 + rh], fill="#94a3b8")
        d1.text((x - 4, ry0 + rh - h0 - 22), f"{s0:.2f}", fill="#475569", font=f_sm)
        d1.rectangle([x + bw2 + 8, ry0 + rh - h1, x + bw2 * 2 + 8, ry0 + rh], fill="#059669")
        d1.text((x + bw2 + 6, ry0 + rh - h1 - 22), f"{s1:.2f}", fill="#065f46", font=f_val)
        for j, line in enumerate(m.split("\n")):
            d1.text((x + 6, ry0 + rh + 10 + j * 21), line, fill="#334155", font=f_lbl)
    img1.save(f1_path, dpi=(220, 220))

    # --- Figure 2: Three-Mode T4 GPU Comparison (Schema % & Accuracy %) ---
    f2_path = os.path.join(PAPER_DIR, "fig2_gpu_accuracy_modes.png")
    img2 = PILImage.new("RGB", (W, 560), "#ffffff")
    d2 = ImageDraw.Draw(img2)
    d2.rectangle([0, 0, W - 1, 559], outline="#cbd5e1", width=2)
    d2.text((34, 18), "Figure 2: Measured Tesla T4 GPU Comparison Across Three Modes (Stock Raw vs. Fair vs. Softsasi)", fill="#0f172a", font=f_title)

    # Legend
    leg_items = [
        ("#dc2626", "Stock Base (Raw, Default Thinking)"),
        ("#f59e0b", "Stock Base (Fair, think=False + Schema Hint)"),
        ("#059669", "Softsasi Fine-Tune (Q4_K_M / Native Mode)"),
    ]
    lx = 34
    for col, txt in leg_items:
        d2.rectangle([lx, 62, lx + 22, 82], fill=col)
        d2.text((lx + 30, 60), txt, fill="#1e293b", font=f_lbl_b)
        lx += 480

    tasks_f2 = [
        ("Store-1-Search\n(0.8B, n=90)", data["search_gpu"]),
        ("Neural-1-Verify\n(1.5B, n=50)", data["verify_gpu"]),
        ("Commerce-1-Order\n(8B, n=50)", data["commerce_gpu"]),
    ]

    for panel_idx, (panel_title, metric_key, px0) in enumerate([
        ("(a) Valid Output Schema Adherence (%)", "valid_schema_pct", 70),
        ("(b) Held-Out Task Accuracy (%)", "task_acc_pct", 865),
    ]):
        py0, pw, ph = 115, 675, 345
        d2.text((px0 - 20, 92), panel_title, fill="#1e293b", font=f_sub)
        d2.line([px0, py0 + ph, px0 + pw, py0 + ph], fill="#64748b", width=2)
        for p in [25, 50, 75, 100]:
            gy = int(py0 + ph - (p / 112.0) * ph)
            d2.line([px0, gy, px0 + pw, gy], fill="#e2e8f0", width=1)
            d2.text((px0 - 52, gy - 10), f"{p}%", fill="#64748b", font=f_sm)

        bw3 = 44
        grp3 = bw3 * 3 + 16
        gap3 = (pw - len(tasks_f2) * grp3) // (len(tasks_f2) + 1)
        for ti, (tlabel, rows) in enumerate(tasks_f2):
            gx = px0 + gap3 + ti * (grp3 + gap3)
            vals = [
                (_find_mode(rows, "raw")[metric_key], "#dc2626", "#991b1b"),
                (_find_mode(rows, "fair")[metric_key], "#f59e0b", "#92400e"),
                (_find_mode(rows, "softsasi")[metric_key], "#059669", "#065f46"),
            ]
            for bi, (v, col, tcol) in enumerate(vals):
                bx = gx + bi * (bw3 + 8)
                bh = max(5, int((v / 112.0) * ph))
                by = py0 + ph - bh
                d2.rectangle([bx, by, bx + bw3, py0 + ph], fill=col)
                d2.text((bx - 2, by - 21), f"{v:.0f}%" if v == int(v) else f"{v:.1f}%", fill=tcol, font=f_val)
            for j, line in enumerate(tlabel.split("\n")):
                d2.text((gx + 10, py0 + ph + 12 + j * 21), line, fill="#334155", font=f_lbl)

    img2.save(f2_path, dpi=(220, 220))

    # --- Figure 3: T4 GPU Wall-Clock Latency & Throughput Comparison ---
    f3_path = os.path.join(PAPER_DIR, "fig3_latency_throughput_tradeoff.png")
    img3 = PILImage.new("RGB", (W, 560), "#ffffff")
    d3 = ImageDraw.Draw(img3)
    d3.rectangle([0, 0, W - 1, 559], outline="#cbd5e1", width=2)
    d3.text((34, 18), "Figure 3: Tesla T4 GPU Latency Compression & Token Throughput Across Model Tiers (0.8B to 14B)", fill="#0f172a", font=f_title)

    lx = 34
    for col, txt in leg_items:
        d3.rectangle([lx, 62, lx + 22, 82], fill=col)
        d3.text((lx + 30, 60), txt, fill="#1e293b", font=f_lbl_b)
        lx += 480

    # Panel (a): Wall-clock Latency (seconds, lower better)
    lat_tasks = [
        ("Search\n(0.8B)", data["search_gpu"]),
        ("Verify\n(1.5B)", data["verify_gpu"]),
        ("ERP*\n(4B)", [r for r in data["telemetry_4_14_24"] if r["task"] == "erp"]),
        ("Order\n(8B)", data["commerce_gpu"]),
    ]
    px0, py0, pw, ph = 70, 115, 700, 345
    d3.text((50, 92), "(a) Mean Inference Latency per Request (seconds, lower better)", fill="#1e293b", font=f_sub)
    d3.line([px0, py0 + ph, px0 + pw, py0 + ph], fill="#64748b", width=2)
    for sec in [5, 10, 15, 20]:
        gy = int(py0 + ph - (sec / 24.0) * ph)
        d3.line([px0, gy, px0 + pw, gy], fill="#e2e8f0", width=1)
        d3.text((px0 - 44, gy - 10), f"{sec}s", fill="#64748b", font=f_sm)

    bw3 = 38
    grp3 = bw3 * 3 + 14
    gap3 = (pw - len(lat_tasks) * grp3) // (len(lat_tasks) + 1)
    for ti, (tlabel, rows) in enumerate(lat_tasks):
        gx = px0 + gap3 + ti * (grp3 + gap3)
        vals = [
            (_find_mode(rows, "raw")["avg_wall_ms"] / 1000.0, "#dc2626", "#991b1b"),
            (_find_mode(rows, "fair")["avg_wall_ms"] / 1000.0, "#f59e0b", "#92400e"),
            (_find_mode(rows, "softsasi")["avg_wall_ms"] / 1000.0, "#059669", "#065f46"),
        ]
        for bi, (v, col, tcol) in enumerate(vals):
            bx = gx + bi * (bw3 + 7)
            bh = max(5, int((v / 24.0) * ph))
            by = py0 + ph - bh
            d3.rectangle([bx, by, bx + bw3, py0 + ph], fill=col)
            lbl_v = f"{v:.2f}s" if v < 0.5 else f"{v:.1f}s"
            d3.text((bx - 4, by - 21), lbl_v, fill=tcol, font=f_sm)
        for j, line in enumerate(tlabel.split("\n")):
            d3.text((gx + 16, py0 + ph + 12 + j * 21), line, fill="#334155", font=f_lbl)

    # Panel (b): Generation Throughput (tok/s, higher better)
    tps_tasks = [
        ("Search\n(0.8B)", _find_mode(data["search_gpu"], "raw")["gen_tok_per_sec"], _find_mode(data["search_gpu"], "softsasi")["gen_tok_per_sec"]),
        ("Verify\n(1.5B)", _find_mode(data["verify_gpu"], "raw")["gen_tok_per_sec"], _find_mode(data["verify_gpu"], "softsasi")["gen_tok_per_sec"]),
        ("ERP\n(4B)", _find_mode([r for r in data["telemetry_4_14_24"] if r["task"] == "erp"], "raw")["gen_tok_per_sec"], _find_mode([r for r in data["telemetry_4_14_24"] if r["task"] == "erp"], "softsasi")["gen_tok_per_sec"]),
        ("Order\n(8B)", _find_mode(data["commerce_gpu"], "raw")["gen_tok_per_sec"], _find_mode(data["commerce_gpu"], "softsasi")["gen_tok_per_sec"]),
        ("Kanban\n(14B)", _find_mode([r for r in data["telemetry_4_14_24"] if r["task"] == "kanban"], "raw")["gen_tok_per_sec"], _find_mode([r for r in data["telemetry_4_14_24"] if r["task"] == "kanban"], "softsasi")["gen_tok_per_sec"]),
    ]
    qx0, qy0, qw, qh = 865, 115, 675, 345
    d3.text((845, 92), "(b) T4 Generation Speed (tok/s, higher better)", fill="#1e293b", font=f_sub)
    d3.line([qx0, qy0 + qh, qx0 + qw, qy0 + qh], fill="#64748b", width=2)
    for tps in [50, 100, 150, 180]:
        gy = int(qy0 + qh - (tps / 200.0) * qh)
        d3.line([qx0, gy, qx0 + qw, gy], fill="#e2e8f0", width=1)
        d3.text((qx0 - 48, gy - 10), f"{tps}", fill="#64748b", font=f_sm)

    bw2b = 38
    grp2b = bw2b * 2 + 8
    gap2b = (qw - len(tps_tasks) * grp2b) // (len(tps_tasks) + 1)
    for ti, (tlabel, rv, sv) in enumerate(tps_tasks):
        gx = qx0 + gap2b + ti * (grp2b + gap2b)
        for bi, (v, col, tcol) in enumerate([(rv, "#dc2626", "#991b1b"), (sv, "#059669", "#065f46")]):
            bx = gx + bi * (bw2b + 8)
            bh = max(5, int((v / 200.0) * qh))
            by = qy0 + qh - bh
            d3.rectangle([bx, by, bx + bw2b, qy0 + qh], fill=col)
            d3.text((bx - 2, by - 21), f"{v:.0f}" if v >= 30 else f"{v:.1f}", fill=tcol, font=f_sm)
        for j, line in enumerate(tlabel.split("\n")):
            d3.text((gx + 10, qy0 + qh + 12 + j * 21), line, fill="#334155", font=f_lbl)

    img3.save(f3_path, dpi=(220, 220))
    return f1_path, f2_path, f3_path


def build_pdf_and_md(data):
    f1_path, f2_path, f3_path = generate_charts(data)
    pdf_path = os.path.join(PAPER_DIR, "Softsasi_Enterprise_AI_Suite_Technical_Report.pdf")
    doc = SimpleDocTemplate(
        pdf_path,
        pagesize=LETTER,
        leftMargin=0.68 * inch,
        rightMargin=0.68 * inch,
        topMargin=0.65 * inch,
        bottomMargin=0.65 * inch,
        title="Softsasi Enterprise AI Suite (v3): Purpose-Sized Open-Weight LLMs for English, Bangla, and Banglish Software Systems",
        author="MD. Shakil Anower Samrat, Softsasi NextGen Research (Softsasi)",
    )

    styles = getSampleStyleSheet()
    title_s = ParagraphStyle(
        "PaperTitle", parent=styles["Title"], fontName="Helvetica-Bold", fontSize=15.8, leading=20.0, alignment=1, spaceAfter=6
    )
    meta_s = ParagraphStyle(
        "Meta", parent=styles["Normal"], fontName="Helvetica", fontSize=9.0, leading=13.0, alignment=1, textColor=colors.HexColor("#334155"), spaceAfter=12
    )
    h1_s = ParagraphStyle(
        "H1", parent=styles["Heading1"], fontName="Helvetica-Bold", fontSize=11.6, leading=15.0, spaceBefore=11, spaceAfter=5, textColor=colors.HexColor("#0f172a")
    )
    h2_s = ParagraphStyle(
        "H2", parent=styles["Heading2"], fontName="Helvetica-Bold", fontSize=10.0, leading=13.2, spaceBefore=8, spaceAfter=4, textColor=colors.HexColor("#1e293b")
    )
    body_s = ParagraphStyle(
        "Body", parent=styles["Normal"], fontName="Helvetica", fontSize=9.4, leading=13.6, spaceAfter=5.8, alignment=4
    )
    abs_s = ParagraphStyle(
        "Abstract", parent=styles["Normal"], fontName="Helvetica", fontSize=9.0, leading=12.8, leftIndent=12, rightIndent=12, spaceAfter=9, alignment=4
    )
    code_s = ParagraphStyle(
        "CodeBlock", parent=styles["Code"], fontName="Courier", fontSize=7.7, leading=10.5, leftIndent=8, rightIndent=8, backColor=colors.HexColor("#f8fafc"), borderPadding=6
    )
    cell_s = ParagraphStyle("Cell", parent=styles["Normal"], fontName="Helvetica", fontSize=7.8, leading=10.2)
    cell_b = ParagraphStyle("CellB", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=7.8, leading=10.2, textColor=colors.white)

    story = []
    story.append(Paragraph(
        "Softsasi Enterprise AI Suite: Purpose-Sized Open-Weight LLMs (0.8B to 24B) for English, Bangla, and Romanized Banglish Software Systems",
        title_s,
    ))
    story.append(Paragraph(
        "<b>Version 3 (Empirical Tesla T4 GPU Release) &middot; December 8, 2026</b><br/>"
        "<b>MD. Shakil Anower Samrat</b> (ORCID: 0009-0009-1843-9357) &middot; <b>Softsasi NextGen Research (Softsasi)</b>, Kushtia &amp; Mymensingh, Bangladesh<br/>"
        "Organization: www.softsasi.com (Wikidata Q142386933) &middot; Research Lab: research.softsasi.com &middot; Code &amp; Evals: github.com/Softsasi/softsasi-evals<br/>"
        "Unified Suite: github.com/Softsasi/-Softsasi-AI-Suite &middot; HF: huggingface.co/Softsasi &middot; Ollama: ollama.com/Softsasi &middot; Kaggle: kaggle.com/shakilanowersamrat<br/>"
        "Zenodo Concept DOI (All Versions): <b>10.5281/zenodo.24757015</b>",
        meta_s,
    ))

    story.append(Paragraph("<b>Abstract</b>", h1_s))
    story.append(Paragraph(
        "Production software serving South Asian businesses routinely handles code-switched inputs across English, native Bengali script (Bangla), "
        "and Romanized Banglish while requiring strict JSON, SQL, or function-call determinism. Monolithic cloud APIs impose recurring per-token costs, "
        "latency variance, and data-residency friction on high-frequency workflows such as catalog search, claim verification, ERP analytics, cart tool calling, "
        "sprint planning, and legal compliance drafting. Conversely, off-the-shelf small open-weight models break production parsers by emitting verbose "
        "&lt;think&gt; traces, markdown wrappers, non-conforming nested objects, or unfilled template placeholders. We introduce the <b>Softsasi Enterprise AI Suite</b>, "
        "a six-model open-weight family spanning <b>0.8B to 24B parameters</b> trained via Unsloth LoRA and FSDP2 QLoRA on dual 15 GiB Tesla T4 GPUs and released "
        "under Apache-2.0, alongside <b>softsasi-evals</b>, a reproducible 430-case EN/Bangla/Banglish harness evaluating three configurations: <i>Stock Raw</i> "
        "(default reasoning), <i>Stock Fair Baseline</i> (thinking disabled, explicit format hint, lenient parsing), and <i>Softsasi Fine-Tune</i>. On live NVIDIA Tesla T4 GPU "
        "benchmarks, <b>Store-1-Search (0.8B, n=90)</b> improves valid JSON schema adherence from <b>0.0% to 100.0%</b> and task accuracy from <b>0.0% to 87.8%</b> over both "
        "raw and fair Qwen3.5-0.8B baselines while cutting latency <b>6.74&times;</b> (6.89 s &rarr; 1.02 s at 180.3 tok/s); <b>Neural-1-Verify (1.5B, n=50)</b> boosts FEVER "
        "verdict accuracy from <b>58.0% (raw) / 46.0% (fair) to 70.0%</b> at 163.9 tok/s (93.3 ms); and <b>Commerce-1-Order (8B, n=50)</b> lifts raw &lt;tool_call&gt; compliance "
        "from <b>76.0% to 100.0%</b> while cutting latency <b>2.27&times;</b> and saving <b>188.5 MB VRAM</b>. Across the 4B, 14B, and 24B tiers, T4 telemetry measures "
        "<b>2.48&times;</b> faster response termination on <b>Insight-1-ERP (4B)</b> (5.14 s vs. 12.75 s), <b>261.7 MB</b> VRAM savings and 100% Export v1 hex/priority fidelity on a "
        "<b>2&times; T4</b> unseen probe for <b>Kanban-1-Planner (14B)</b>, and our benchmark audit resolves SQLite-only and 512-token truncation harness artifacts for upcoming 2&times; T4 evaluation.",
        abs_s,
    ))

    story.append(Paragraph("1. Introduction &amp; Architectural Sizing Rationale", h1_s))
    story.append(Paragraph(
        "Enterprise platforms do not share a uniform intelligence-to-latency operating point. Invoking a 24B-parameter dense model to expand a three-word Banglish catalog search "
        "wastes memory bandwidth, whereas deploying a 0.8B model to synthesize zero-placeholder legal Terms and Privacy prose degrades coherence. To optimize throughput, VRAM budget, "
        "and output contract reliability simultaneously, we map six enterprise workflows onto six purpose-sized open-weight models:",
        body_s,
    ))

    suite_rows = [
        [Paragraph("<b>Model</b>", cell_b), Paragraph("<b>Base &amp; Params</b>", cell_b), Paragraph("<b>Q4_K_M</b>", cell_b), Paragraph("<b>Enterprise Role</b>", cell_b), Paragraph("<b>Verified Training Convergence</b>", cell_b)],
        [Paragraph("Store-1-Search", cell_s), Paragraph("Qwen3.5-0.8B (873M)", cell_s), Paragraph("547 MB", cell_s), Paragraph("Softsasi Store aiSearch &amp; query-expand", cell_s), Paragraph("0.4747 &rarr; 0.0783 train; ~0.1889 eval (ckpt-40)", cell_s)],
        [Paragraph("Neural-1-Verify", cell_s), Paragraph("Qwen2.5-1.5B (1.5B)", cell_s), Paragraph("986 MB", cell_s), Paragraph("VerdictAI EN/BN claim verification", cell_s), Paragraph("FEVER v1.0 &amp; v2.0 (429K); 3 verdict classes", cell_s)],
        [Paragraph("Insight-1-ERP", cell_s), Paragraph("Qwen3-4B (4B)", cell_s), Paragraph("2.5 GB", cell_s), Paragraph("Softsasi ERP BI, JSON &amp; SQL analytics", cell_s), Paragraph("2.0226 &rarr; 0.0199 train; 0.04627 eval (Step 60)", cell_s)],
        [Paragraph("Commerce-1-Order", cell_s), Paragraph("Qwen3-8B (8B)", cell_s), Paragraph("5.0 GB", cell_s), Paragraph("Trilingual &lt;tool_call&gt; cart &amp; ordering", cell_s), Paragraph("1.9767 &rarr; 0.0538 train; 0.1258 eval (Step 30)", cell_s)],
        [Paragraph("Kanban-1-Planner", cell_s), Paragraph("Qwen3-14B (14B)", cell_s), Paragraph("9.0 GB", cell_s), Paragraph("Softsasi Kanban Export v1 JSON boards", cell_s), Paragraph("0.3934 &rarr; 0.0314 train (-92.0%); 0.17946 eval (ckpt-30)", cell_s)],
        [Paragraph("Store-1-Publisher", cell_s), Paragraph("Mistral-Small-24B", cell_s), Paragraph("14.3 GB", cell_s), Paragraph("Softsasi Store ASO &amp; legal compliance", cell_s), Paragraph("6.8557 &rarr; 3.0921 train; 3.1287 eval (Step 36)", cell_s)],
    ]
    t1 = Table(suite_rows, colWidths=[1.18 * inch, 1.30 * inch, 0.65 * inch, 1.97 * inch, 2.04 * inch], repeatRows=1)
    t1.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e293b")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(t1)
    story.append(Spacer(1, 6))
    story.append(RLImage(f1_path, width=7.1 * inch, height=2.48 * inch))
    story.append(Spacer(1, 6))

    story.append(Paragraph("2. Related Work &amp; Zero-PII Multilingual Dataset Design", h1_s))
    story.append(Paragraph(
        "<b>Related Work:</b> Prior Bangla and South Asian NLP benchmarks concentrate primarily on sentiment classification, machine translation, or extractive QA in formal Bengali script. "
        "Real South Asian software deployments face two additional engineering constraints: (1) informal Romanized <i>Banglish</i> mixed with English product nouns (e.g., <i>'Bhai 2ta chicken "
        "biryani cart e add koro'</i> or <i>'current kokhon jabe load shedding schedule dekhbo'</i>), and (2) brittle downstream schema contracts (JSON ID arrays, strict BI scorecards, SQL, and "
        "&lt;tool_call&gt; payloads) that crash whenever hybrid reasoning backbones emit unrequested &lt;think&gt; tokens or prose preambles.",
        body_s,
    ))
    story.append(Paragraph(
        "<b>Deterministic PII Scrubbing &amp; Held-Out Splits:</b> Production SaaS and Firebase snapshots contain customer emails, phone numbers, reviewer usernames, avatars, and draft flags. "
        "Every generator in <b>softsasi-evals</b> applies pre-serialization scrubbing to strip private collections (/users, /reviews) and contact metadata, partitioning unseen apps, boards, "
        "and queries into 430 held-out evaluation cases (Table 2):",
        body_s,
    ))

    ds_rows = [
        [Paragraph("<b>Dataset Repository</b>", cell_b), Paragraph("<b>Train / Eval</b>", cell_b), Paragraph("<b>Languages</b>", cell_b), Paragraph("<b>Target Schema &amp; Scrubbing Contract</b>", cell_b)],
        [Paragraph("Store-1-Search-Dataset", cell_s), Paragraph("900 / 90", cell_s), Paragraph("EN / BN / Banglish", cell_s), Paragraph("50% aiSearch IDs, 30% query-expand JSON, 20% rerank; 6 unseen held-out apps", cell_s)],
        [Paragraph("Neural-1-Verify (FEVER)", cell_s), Paragraph("429K / 50", cell_s), Paragraph("EN / BN", cell_s), Paragraph("FEVER v1.0 &amp; v2.0 + 50 bilingual EN/BN SUPPORTS/REFUTES/NEI probes", cell_s)],
        [Paragraph("Insight-1-ERP-Analytics", cell_s), Paragraph("840 / 50", cell_s), Paragraph("EN / BN", cell_s), Paragraph("Multi-modality: 24 BI advisory prose, 8 strict BI JSON, 8 Laravel MySQL, 10 SQLite", cell_s)],
        [Paragraph("Commerce-1-Order-AI", cell_s), Paragraph("1,900 / 100", cell_s), Paragraph("EN / BN / Banglish", cell_s), Paragraph("101 menu items, 3,386 schema-checked &lt;tool_call&gt; payloads across multi-turn chats", cell_s)],
        [Paragraph("Kanban-1-Planner", cell_s), Paragraph("1,080 / 80", cell_s), Paragraph("EN / BN", cell_s), Paragraph("Export v1 JSON (avg 2,216 tokens), hex palettes (#6b7280/#3b82f6) &amp; priority enums", cell_s)],
        [Paragraph("Store-1-Publisher", cell_s), Paragraph("600 / 60", cell_s), Paragraph("EN / BN", cell_s), Paragraph("6 Store categories, age ratings, ASO &amp; legal prose; zero-placeholder regex check", cell_s)],
    ]
    t_ds = Table(ds_rows, colWidths=[1.48 * inch, 0.85 * inch, 1.15 * inch, 3.66 * inch])
    t_ds.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e293b")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(t_ds)
    story.append(Spacer(1, 6))

    story.append(Paragraph("3. Fine-Tuning Engineering, FSDP2 Memory Boundaries &amp; Quantization", h1_s))
    story.append(Paragraph(
        "All models were fine-tuned on dual NVIDIA Tesla T4 GPUs (2&times; 15 GiB VRAM) using Unsloth DDP or FSDP2 (<font face='Courier' size='8.5'>dp=2, fsdp=1, nccl</font>) with "
        "completion-only cross-entropy loss and sequence packing, then merged to FP16 and quantized to <font face='Courier' size='8.5'>Q4_K_M</font> GGUF for portable CPU/T4 deployment. "
        "Table 3 details verified configurations and observed hardware ceilings:",
        body_s,
    ))

    hp_rows = [
        [Paragraph("<b>Model</b>", cell_b), Paragraph("<b>Parallelism</b>", cell_b), Paragraph("<b>LoRA &amp; Ctx</b>", cell_b), Paragraph("<b>Peak Hardware / Time</b>", cell_b), Paragraph("<b>Checkpoint Selection Rationale</b>", cell_b)],
        [Paragraph("Store-1-Search (0.8B)", cell_s), Paragraph("16-bit LoRA DDP", cell_s), Paragraph("r=16, 2048 ctx, lr=2e-4", cell_s), Paragraph("6.75 GiB/GPU (6m 11s)", cell_s), Paragraph("ckpt-40 (~0.1889 eval); batch=1 cut VRAM from 14.51 GiB OOM", cell_s)],
        [Paragraph("Neural-1-Verify (1.5B)", cell_s), Paragraph("4-bit QLoRA", cell_s), Paragraph("Linear+MLP, 32K max", cell_s), Paragraph("T4 single/dual; 986 MB", cell_s), Paragraph("FEVER v1+v2 SFT; FP16 merge &rarr; Q4_K_M GGUF", cell_s)],
        [Paragraph("Insight-1-ERP (4B)", cell_s), Paragraph("4-bit QLoRA DDP", cell_s), Paragraph("Attn+MLP, ChatML", cell_s), Paragraph("2&times; T4; 2.5 GB Q4_K_M", cell_s), Paragraph("Step 60 best eval (0.2316 &rarr; 0.04627); train 2.02 &rarr; 0.0199", cell_s)],
        [Paragraph("Commerce-1-Order (8B)", cell_s), Paragraph("4-bit QLoRA DDP", cell_s), Paragraph("Attn+MLP, 40K ctx", cell_s), Paragraph("2&times; T4; 5.0 GB Q4_K_M", cell_s), Paragraph("Step 30 best eval (0.4256 &rarr; 0.1258); 3,386 tool JSONs", cell_s)],
        [Paragraph("Kanban-1-Planner (14B)", cell_s), Paragraph("4-bit QLoRA FSDP2", cell_s), Paragraph("r=32, 4096 ctx, lr=1.5e-4", cell_s), Paragraph("10.85 GiB VRAM, 12.5 GiB RSS (2h53m)", cell_s), Paragraph("ckpt-30 eval 0.17946 selected over Step 60 (0.2255); 3.62M tok", cell_s)],
        [Paragraph("Store-1-Publisher (24B)", cell_s), Paragraph("4-bit QLoRA FSDP2", cell_s), Paragraph("r=16, 2560 ctx, lr=1e-4", cell_s), Paragraph("11.00 GiB VRAM, 8.76 GiB RSS (1h57m)", cell_s), Paragraph("Step 36 eval 3.1287 (4.54 &rarr; 3.13); 1.34M total tokens", cell_s)],
    ]
    t_hp = Table(hp_rows, colWidths=[1.25 * inch, 1.05 * inch, 1.25 * inch, 1.50 * inch, 2.09 * inch])
    t_hp.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e293b")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(t_hp)
    story.append(Spacer(1, 5))
    story.append(Paragraph(
        "<b>Systems Boundaries Observed During Training:</b> First, on Qwen3.5-0.8B (248,320 vocabulary), micro-batch size 4 at 2,048 tokens exhausted 14.51/14.56 GiB VRAM at Step 0 due to "
        "cross-entropy logit buffers and Gated DeltaNet recurrent states; micro-batch 1 with grad-accum 8 reduced peak allocation to <b>6.75 GiB</b>. Second, attempting a 27B dense model "
        "(<font face='Courier' size='8'>Qwen3.8-27B-unsloth-bnb-4bit</font>) at 4,096 context hit CUDA OOM on Rank 1 (<font face='Courier' size='8'>14.42 / 14.56 GiB</font> allocated, failing "
        "on a 208 MiB request), establishing <b>14B (10.85 GiB peak FSDP2)</b> and <b>24B at 2,560 ctx (11.00 GiB peak FSDP2)</b> as reliable upper envelopes for dual-T4 nodes.",
        body_s,
    ))

    story.append(Paragraph("4. Empirical Verification: Three-Mode CPU &amp; Tesla T4 GPU Benchmarks", h1_s))
    story.append(Paragraph(
        "To avoid cherry-picking against unprompted reasoning models, <b>softsasi-evals</b> compares every tier under greedy decoding (<font face='Courier' size='8'>temperature=0.0</font>) across "
        "three modes: (1) <b>Stock Raw</b> (base model default chat behavior), (2) <b>Stock Fair Baseline</b> (base model with <font face='Courier' size='8'>think=False</font>, explicit JSON/schema system "
        "hints, 512+ token cap, and lenient markdown-fence extraction), and (3) <b>Softsasi Fine-Tune</b> (strict parser, zero fence stripping). Table 4 reports all verified T4 GPU and CPU results:",
        body_s,
    ))

    eval_rows = [
        [Paragraph("<b>Task &amp; Compute</b>", cell_b), Paragraph("<b>Model &amp; Mode</b>", cell_b), Paragraph("<b>n</b>", cell_b), Paragraph("<b>Schema %</b>", cell_b), Paragraph("<b>Acc %</b>", cell_b), Paragraph("<b>Speed / Latency / Footprint</b>", cell_b)],
    ]

    # Helper to format measured rows cleanly
    def add_measured_row(label, row, mem_fallback=""):
        mode_val = row.get("mode") or ("softsasi" if "softsasi" in row["model"].lower() else "fair")
        vram = f"{row['loaded_vram_mb']} MB" if row.get("loaded_vram_mb", 0) > 0 else (mem_fallback or f"{row.get('loaded_ram_mb', 0)} MB")
        acc = f"<b>{row['task_acc_pct']}%</b>" if mode_val == "softsasi" else f"{row['task_acc_pct']}%"
        sch = f"<b>{row['valid_schema_pct']}%</b>" if mode_val == "softsasi" else f"{row['valid_schema_pct']}%"
        eval_rows.append([
            Paragraph(label, cell_s),
            Paragraph(f"{row['model']} ({mode_val})", cell_s),
            Paragraph(str(row["cases"]), cell_s),
            Paragraph(sch, cell_s),
            Paragraph(acc, cell_s),
            Paragraph(f"{row['gen_tok_per_sec']} tok/s &middot; {row['avg_wall_ms']/1000:.2f}s &middot; {row['avg_tokens']} tok &middot; {vram}", cell_s),
        ])

    for r in data["search_cpu"]:
        add_measured_row("Search (0.8B, CPU)", r)
    for r in data["search_gpu"]:
        add_measured_row("Search (0.8B, T4 GPU)", r, mem_fallback="547 MB Q4_K_M")
    for r in data["verify_gpu"]:
        add_measured_row("Verify (1.5B, T4 GPU)", r)
    for r in data["commerce_gpu"]:
        add_measured_row("Order (8B, T4 GPU)", r)

    # 4B / 14B / 24B measured telemetry + 2xT4 probe (explicit honest scope)
    erp_raw = _find_mode([r for r in data["telemetry_4_14_24"] if r["task"] == "erp"], "raw")
    erp_soft = _find_mode([r for r in data["telemetry_4_14_24"] if r["task"] == "erp"], "softsasi")
    eval_rows.append([
        Paragraph("ERP (4B, T4 GPU)*", cell_s),
        Paragraph("qwen3:4b (raw)", cell_s),
        Paragraph("50", cell_s),
        Paragraph("Audit*", cell_s),
        Paragraph("Audit*", cell_s),
        Paragraph(f"{erp_raw['gen_tok_per_sec']} tok/s &middot; {erp_raw['avg_wall_ms']/1000:.2f}s &middot; {erp_raw['avg_tokens']} tok &middot; {erp_raw['loaded_vram_mb']} MB", cell_s),
    ])
    eval_rows.append([
        Paragraph("ERP (4B, T4 GPU)*", cell_s),
        Paragraph("Softsasi/insight-1-erp", cell_s),
        Paragraph("50", cell_s),
        Paragraph("Audit*", cell_s),
        Paragraph("Audit*", cell_s),
        Paragraph(f"<b>2.48&times; faster</b> ({erp_soft['avg_wall_ms']/1000:.2f}s, {erp_soft['avg_tokens']} tok) &middot; {erp_soft['loaded_vram_mb']} MB", cell_s),
    ])
    kan_raw = _find_mode([r for r in data["telemetry_4_14_24"] if r["task"] == "kanban"], "raw")
    kan_soft = _find_mode([r for r in data["telemetry_4_14_24"] if r["task"] == "kanban"], "softsasi")
    eval_rows.append([
        Paragraph("Kanban (14B, T4 + 2&times;T4)", cell_s),
        Paragraph("qwen3:14b vs Kanban-1-Planner", cell_s),
        Paragraph("50 / Probe", cell_s),
        Paragraph("<b>100% Probe</b>", cell_s),
        Paragraph("<b>vs Base Fail</b>", cell_s),
        Paragraph(f"{kan_soft['gen_tok_per_sec']} tok/s &middot; <b>{kan_soft['loaded_vram_mb']} MB</b> (261.7 MB saved vs {kan_raw['loaded_vram_mb']})", cell_s),
    ])
    pub_raw = _find_mode([r for r in data["telemetry_4_14_24"] if r["task"] == "publisher"], "raw")
    eval_rows.append([
        Paragraph("Publisher (24B, T4 GPU)", cell_s),
        Paragraph("mistral-small:24b (raw)", cell_s),
        Paragraph("15", cell_s),
        Paragraph("100.0%", cell_s),
        Paragraph("100.0%", cell_s),
        Paragraph(f"{pub_raw['gen_tok_per_sec']} tok/s partial T4+CPU before 4h Colab session limit", cell_s),
    ])

    t2 = Table(eval_rows, colWidths=[1.22 * inch, 1.54 * inch, 0.58 * inch, 0.68 * inch, 0.68 * inch, 2.44 * inch], repeatRows=1)
    t2.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e293b")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 3.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
    ]))
    story.append(t2)
    story.append(Spacer(1, 6))
    story.append(RLImage(f2_path, width=7.1 * inch, height=2.48 * inch))
    story.append(Spacer(1, 6))
    story.append(RLImage(f3_path, width=7.1 * inch, height=2.48 * inch))
    story.append(Spacer(1, 6))

    story.append(Paragraph("4.1 Key Findings, Fair-Baseline Traps &amp; Benchmark Audit", h2_s))
    story.append(Paragraph(
        "<b>1. Why Even Fair Prompting Fails at 0.8B:</b> Even with <font face='Courier' size='8'>think=False</font> and an explicit JSON schema system hint, stock "
        "<font face='Courier' size='8'>qwen3.5:0.8b (fair)</font> emits verbose nested object arrays and hits 0.0% schema validity across all 90 T4 cases (99.5 avg tokens), whereas "
        "<b>softsasi/store-1-search</b> emits exact flat arrays or <font face='Courier' size='8'>{categories, subcategories, keywords}</font> objects in <b>16.4 avg tokens</b> (100.0% schema, 87.8% EN/BN/Banglish accuracy, "
        "180.3 tok/s).<br/>"
        "<b>2. Prompt-Hint Degradation on 1.5B Classification:</b> Adding a rigid format instruction shifted <font face='Courier' size='8'>qwen2.5:1.5b</font> FEVER accuracy down from 58.0% (raw) to "
        "46.0% (fair), whereas supervised SFT on <b>Neural-1-Verify</b> reached <b>70.0%</b> at 93.3 ms (163.9 tok/s).<br/>"
        "<b>3. Tool-Call Reliability &amp; VRAM Compression at 8B:</b> While fair prompting brings <font face='Courier' size='8'>qwen3:8b</font> up to 100.0% from its 76.0% raw baseline (eliminating &lt;think&gt; overruns costing 21.85 s), "
        "<b>Commerce-1-Order</b> delivers 100.0% out of the box with no prompt engineering while using <b>188.5 MB less VRAM</b> (5,139.3 MB vs. 5,327.8 MB).<br/>"
        "<b>4. Harness Audit on 4B ERP &amp; 14B Kanban (*):</b> Our first T4 run surfaced two harness bugs rather than model failures: (a) <font face='Courier' size='8'>insight_1_erp_eval_50.jsonl</font> mixes 24 BI advisory prose rows, "
        "8 BI JSON rows, 8 Laravel MySQL queries, and 10 SQLite probes, so running a SQLite-only validator caused a 0% artifact even on 40/50 ground-truth answers (fixed in <font face='Courier' size='8'>eval_runner.py</font> to "
        "50/50 ground-truth pass; <b>Insight-1-ERP</b> already showed <b>2.48&times; faster termination</b> at 5.14 s vs. 12.75 s); and (b) Kanban Export v1 boards average <b>2,216 tokens</b> (max 6,233 chars), "
        "meaning <font face='Courier' size='8'>num_predict=512</font> truncated every board before closing braces—resolved by raising <font face='Courier' size='8'>num_predict=2048</font> in <font face='Courier' size='8'>softsasi-evals</font> for the queued 2&times; T4 v4 completion run.",
        body_s,
    ))

    story.append(Paragraph("5. Production Software Integration &amp; Knowledge Graph Registry", h1_s))
    story.append(Paragraph(
        "All six models include FastAPI deployment templates (<font face='Courier' size='8'>/v1/search</font>, <font face='Courier' size='8'>/v1/verify</font>, <font face='Courier' size='8'>/v1/erp</font>, <font face='Courier' size='8'>/v1/commerce</font>, <font face='Courier' size='8'>/v1/kanban</font>, <font face='Courier' size='8'>/v1/publisher</font>), Dockerfiles, Modelfiles, and public Ollama, "
        "Hugging Face, Kaggle, and Wikidata links (Table 5):",
        body_s,
    ))

    reg_rows = [
        [Paragraph("<b>Model</b>", cell_b), Paragraph("<b>Production Product</b>", cell_b), Paragraph("<b>Ollama Tag</b>", cell_b), Paragraph("<b>Hugging Face &amp; Kaggle Registry</b>", cell_b)],
        [Paragraph("Store-1-Search", cell_s), Paragraph("store.softsasi.com", cell_s), Paragraph("Softsasi/store-1-search", cell_s), Paragraph("Softsasi/Store-1-Search &middot; Kaggle Model &amp; DS", cell_s)],
        [Paragraph("Neural-1-Verify", cell_s), Paragraph("verdictai.softsasi.com", cell_s), Paragraph("Softsasi/neural-1-verify", cell_s), Paragraph("Softsasi/Neural-1-Verify &middot; FEVER Dataset", cell_s)],
        [Paragraph("Insight-1-ERP", cell_s), Paragraph("erp.softsasi.com", cell_s), Paragraph("Softsasi/insight-1-erp", cell_s), Paragraph("Softsasi/Insight-1-ERP-Analytics &middot; Kaggle", cell_s)],
        [Paragraph("Commerce-1-Order", cell_s), Paragraph("softsasi.com/services/ecommerce", cell_s), Paragraph("Softsasi/commerce-1-order", cell_s), Paragraph("Softsasi/Commerce-1-Order-AI &middot; Kaggle", cell_s)],
        [Paragraph("Kanban-1-Planner", cell_s), Paragraph("softsasi.com/account#kanban", cell_s), Paragraph("Softsasi/kanban-1-planner", cell_s), Paragraph("Softsasi/Kanban-1-Planner &middot; Kaggle 14B", cell_s)],
        [Paragraph("Store-1-Publisher", cell_s), Paragraph("store.softsasi.com", cell_s), Paragraph("Softsasi/store-1-publisher", cell_s), Paragraph("Softsasi/Store-1-Publisher &middot; Kaggle 24B", cell_s)],
    ]
    t_reg = Table(reg_rows, colWidths=[1.18 * inch, 1.94 * inch, 1.62 * inch, 2.40 * inch])
    t_reg.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e293b")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(t_reg)
    story.append(Spacer(1, 6))

    story.append(Paragraph("6. Conclusion, Limitations &amp; Citation", h1_s))
    story.append(Paragraph(
        "Matching parameter capacity to output-schema complexity across 0.8B–24B weights yields dramatic T4 GPU gains on real EN/Bangla/Banglish workflows: <b>+100.0 pp</b> JSON schema adherence "
        "and <b>6.74&times;</b> lower latency at 0.8B, <b>+12.0–24.0 pp</b> verdict accuracy at 1.5B, and <b>100.0%</b> zero-prompt-engineering &lt;tool_call&gt; accuracy with lower VRAM at 8B. "
        "<b>Scope &amp; Limitations:</b> Single-GPU T4 free-tier quotas timed out at 4 hours during 24B <font face='Courier' size='8'>fair</font> evaluation after finishing <font face='Courier' size='8'>mistral-small:24b (raw)</font> (15/15, 4.4 tok/s), and full "
        "post-audit multi-case GPU scoring for 4B ERP, 14B Kanban (<font face='Courier' size='8'>num_predict=2048</font>), and 24B Publisher awaits our queued 2&times; T4 runner for v4.",
        body_s,
    ))
    story.append(Preformatted(
        "@techreport{samrat2026softsasi_v3,\n"
        "  title       = {Softsasi Enterprise AI Suite: Purpose-Sized Open-Weight LLMs\n"
        "                 (0.8B to 24B) for English, Bangla, and Romanized Banglish Software},\n"
        "  author      = {Samrat, MD. Shakil Anower},\n"
        "  institution = {Softsasi NextGen Research (Softsasi)},\n"
        "  version     = {v3},\n"
        "  year        = {2026},\n"
        "  month       = {December},\n"
        "  doi         = {10.5281/zenodo.24757015},\n"
        "  url         = {https://research.softsasi.com}\n"
        "}",
        code_s,
    ))

    story.append(Paragraph("References", h1_s))
    ref_s = ParagraphStyle(
        "Ref", parent=styles["Normal"], fontName="Helvetica", fontSize=8.2, leading=11.4, spaceAfter=3.2
    )
    story.append(Paragraph(
        "[1] Qwen Team. <i>Qwen3 Technical Report</i> &amp; <i>Qwen3.5 Open-Weight Models</i> (0.8B, 4B, 8B, 14B). Alibaba Cloud, 2025–2026.<br/>"
        "[2] Mistral AI. <i>Mistral-Small-24B-Instruct-2501</i>. Apache-2.0 Release, 2025.<br/>"
        "[3] Thorne, J., Vlachos, A., Christodoulopoulos, C., &amp; Mittal, A. <i>FEVER: A Large-Scale Dataset for Fact Extraction and VERification</i>. NAACL-HLT, 2018.<br/>"
        "[4] Hu, E. J., Shen, Y., Wallis, P., et al. <i>LoRA: Low-Rank Adaptation of Large Language Models</i> &amp; Dettmers, T., et al. <i>QLoRA</i>, NeurIPS 2023.<br/>"
        "[5] Han, D., &amp; Han, M. <i>Unsloth: Fast &amp; Memory-Efficient LoRA/QLoRA Fine-Tuning</i>. github.com/unslothai/unsloth, 2024–2026.<br/>"
        "[6] Zhao, Y., et al. <i>PyTorch FSDP: Experiences on Scaling Fully Sharded Data Parallel</i>. VLDB / PyTorch FSDP2, 2023–2026.<br/>"
        "[7] Samrat, M. S. A., &amp; Softsasi NextGen Research. <i>softsasi-evals: Held-Out EN/Bangla/Banglish Benchmark Harness &amp; Artifacts</i>. github.com/Softsasi/softsasi-evals, DOI: 10.5281/zenodo.24757015, 2026.",
        ref_s,
    ))

    doc.build(story)
    print("Built v3 PDF:", pdf_path)

    # Also update PAPER.md cleanly
    md = (
        "# Softsasi Enterprise AI Suite (v3): Purpose-Sized Open-Weight LLMs (0.8B to 24B) for English, Bangla, and Romanized Banglish Software Systems\n\n"
        "**Author:** [MD. Shakil Anower Samrat](https://orcid.org/0009-0009-1843-9357) — [Softsasi NextGen Research](https://research.softsasi.com) ([Softsasi](https://www.softsasi.com))  \n"
        "**Version:** `v3` (December 8, 2026 — Empirical Tesla T4 GPU Release)  \n"
        "**Concept DOI (All Versions):** [10.5281/zenodo.24757015](https://doi.org/10.5281/zenodo.24757015)  \n"
        "**PDF:** [`Softsasi_Enterprise_AI_Suite_Technical_Report.pdf`](Softsasi_Enterprise_AI_Suite_Technical_Report.pdf)\n\n"
        "## Verified Tesla T4 GPU Results (`Stock Raw` vs. `Stock Fair Baseline` vs. `Softsasi Fine-Tune`)\n\n"
        "| Task (Cases) | Model (`mode`) | Valid Schema % | Task Acc % | Speed (`tok/s`) | Avg Latency | Avg Tokens |\n"
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |\n"
    )
    for label, group in [
        ("Search (`0.8B`, T4)", data["search_gpu"]),
        ("Verify (`1.5B`, T4)", data["verify_gpu"]),
        ("Commerce (`8B`, T4)", data["commerce_gpu"]),
    ]:
        for r in group:
            md += f"| {label} | `{r['model']}` ({r['mode']}) | **{r['valid_schema_pct']}%** | **{r['task_acc_pct']}%** | `{r['gen_tok_per_sec']}` | `{r['avg_wall_ms']/1000:.2f}s` | `{r['avg_tokens']}` |\n"

    md += "\nAlso includes T4 latency/VRAM telemetry on `4B Insight-1-ERP` (`5.14s` vs `12.75s` raw, `2.48x` faster), `14B Kanban-1-Planner` (`8,947.8 MB` vs `9,209.5 MB` + `2x T4` Export v1 probe `100%`), and `24B` `mistral-small:24b` `raw` (`15/15` `100%` at `4.4 tok/s`).\n"
    with open(os.path.join(PAPER_DIR, "PAPER.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write(md)


if __name__ == "__main__":
    all_data = load_all_results()
    build_pdf_and_md(all_data)
