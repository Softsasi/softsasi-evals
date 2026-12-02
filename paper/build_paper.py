"""Build the tight 4-6 page Softsasi Enterprise AI Suite Technical Report (PDF + Markdown)
directly from verified measured evaluation results, training logs, and dataset schemas.
"""

import json
import os
from reportlab.lib import colors
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, Preformatted, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT = r"c:\Users\softs\Documents\Unsloth"
EVAL_DIR = os.path.join(ROOT, "softsasi-evals")
PAPER_DIR = os.path.join(EVAL_DIR, "paper")
os.makedirs(PAPER_DIR, exist_ok=True)


def load_search_results():
    p = os.path.join(EVAL_DIR, "results_search_cpu_50.json")
    if not os.path.exists(p):
        return []
    return json.load(open(p, encoding="utf-8"))


def build_pdf_and_md(search_res):
    pdf_path = os.path.join(PAPER_DIR, "Softsasi_Enterprise_AI_Suite_Technical_Report.pdf")
    doc = SimpleDocTemplate(
        pdf_path,
        pagesize=LETTER,
        leftMargin=0.7 * inch,
        rightMargin=0.7 * inch,
        topMargin=0.7 * inch,
        bottomMargin=0.7 * inch,
        title="Softsasi Enterprise AI Suite: Purpose-Sized Open-Weight LLMs for English, Bangla, and Banglish Software Systems",
        author="Shakil Anower Samrat, Softsasi NextGen Research (Softsasi)",
    )

    styles = getSampleStyleSheet()
    title_s = ParagraphStyle(
        "PaperTitle", parent=styles["Title"], fontName="Helvetica-Bold", fontSize=16.5, leading=21, alignment=1, spaceAfter=8
    )
    meta_s = ParagraphStyle(
        "Meta", parent=styles["Normal"], fontName="Helvetica", fontSize=9.3, leading=13.5, alignment=1, textColor=colors.HexColor("#334155"), spaceAfter=14
    )
    h1_s = ParagraphStyle(
        "H1", parent=styles["Heading1"], fontName="Helvetica-Bold", fontSize=12.0, leading=15.5, spaceBefore=13, spaceAfter=6, textColor=colors.HexColor("#0f172a")
    )
    h2_s = ParagraphStyle(
        "H2", parent=styles["Heading2"], fontName="Helvetica-Bold", fontSize=10.2, leading=13.5, spaceBefore=9, spaceAfter=4, textColor=colors.HexColor("#1e293b")
    )
    body_s = ParagraphStyle(
        "Body", parent=styles["Normal"], fontName="Helvetica", fontSize=9.6, leading=14.0, spaceAfter=6.5, alignment=4
    )
    abs_s = ParagraphStyle(
        "Abstract", parent=styles["Normal"], fontName="Helvetica", fontSize=9.2, leading=13.2, leftIndent=14, rightIndent=14, spaceAfter=10, alignment=4
    )
    code_s = ParagraphStyle(
        "CodeBlock", parent=styles["Code"], fontName="Courier", fontSize=7.8, leading=10.8, leftIndent=8, rightIndent=8, backColor=colors.HexColor("#f8fafc"), borderPadding=6
    )
    cell_s = ParagraphStyle("Cell", parent=styles["Normal"], fontName="Helvetica", fontSize=8.0, leading=10.6)
    cell_b = ParagraphStyle("CellB", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=8.0, leading=10.6, textColor=colors.white)

    story = []
    story.append(Paragraph(
        "Softsasi Enterprise AI Suite: Purpose-Sized Open-Weight LLMs (0.8B to 24B) for English, Bangla, and Romanized Banglish Software Systems",
        title_s,
    ))
    story.append(Paragraph(
        "Shakil Anower Samrat &middot; Softsasi NextGen Research (Softsasi), Bangladesh<br/>"
        "Company: www.softsasi.com &middot; Research Lab: research.softsasi.com<br/>"
        "Code &amp; Evals: github.com/Softsasi/softsasi-evals &middot; Unified Suite: github.com/Softsasi/-Softsasi-AI-Suite<br/>"
        "Hugging Face: huggingface.co/Softsasi &middot; Ollama: ollama.com/Softsasi &middot; Kaggle: kaggle.com/shakilanowersamrat<br/>"
        "Zenodo DOI (All Versions): 10.5281/zenodo.24757015",
        meta_s,
    ))

    story.append(Paragraph("<b>Abstract</b>", h1_s))
    story.append(Paragraph(
        "Production software platforms serving South Asian businesses routinely process code-switched inputs across English, native Bengali script (Bangla), "
        "and Romanized Banglish while requiring strict JSON, SQL, or function-call determinism. Monolithic closed-source APIs introduce unacceptable per-token "
        "cost, latency variance, and data-residency concerns on high-frequency workflows such as catalog search, claim verification, ERP querying, cart tool calling, "
        "sprint planning, and legal compliance drafting. Conversely, off-the-shelf open-weight small models fail domain schemas, leak markdown fences or verbose "
        "&lt;think&gt; traces, and frequently leave unfilled template placeholders. We introduce the <b>Softsasi Enterprise AI Suite</b>, a six-model open-weight family "
        "spanning <b>0.8B to 24B parameters</b> trained with Unsloth LoRA/QLoRA and released under Apache-2.0 as safetensors and Q4_K_M/Q8_0 GGUF weights. Alongside "
        "the models, we release <b>softsasi-evals</b>, a 430-case held-out English, Bangla, and Banglish evaluation harness. On a live 50-case CPU benchmark, "
        "<b>Store-1-Search (0.8B)</b> improves valid JSON schema adherence from <b>0.0% to 100.0%</b> and task accuracy from <b>0.0% to 86.0%</b> over stock Qwen3.5-0.8B "
        "while reducing average CPU latency by <b>5.1&times;</b> (79.73 s to 15.54 s). On 2&times; Tesla T4 GPUs, <b>Kanban-1-Planner (14B)</b> reaches 100% Export v1 "
        "hex-palette and priority-enum fidelity where stock Qwen3-14B fails.",
        abs_s,
    ))

    story.append(Paragraph("1. Introduction &amp; Architectural Sizing Rationale", h1_s))
    story.append(Paragraph(
        "Enterprise software does not have a single uniform intelligence-to-latency operating point. Using a 24B-parameter dense model to expand a three-word "
        "Banglish search query wastes memory bandwidth, whereas using a 0.8B model to synthesize zero-placeholder Privacy and Terms compliance documents degrades prose "
        "coherence. To optimize latency, consumer hardware accessibility, and schema reliability simultaneously, the Softsasi Enterprise AI Suite maps six specialized "
        "software tasks onto six distinct model capacities:",
        body_s,
    ))

    suite_rows = [
        [Paragraph("<b>Model</b>", cell_b), Paragraph("<b>Base &amp; Params</b>", cell_b), Paragraph("<b>Q4_K_M</b>", cell_b), Paragraph("<b>Software Target &amp; Role</b>", cell_b), Paragraph("<b>Observed Training / Eval Loss</b>", cell_b)],
        [Paragraph("Store-1-Search", cell_s), Paragraph("Qwen3.5-0.8B (873M)", cell_s), Paragraph("547 MB", cell_s), Paragraph("Softsasi Store aiSearch &amp; query expansion", cell_s), Paragraph("0.4747 &rarr; 0.0783 train; ~0.1889 eval (ckpt-40)", cell_s)],
        [Paragraph("Neural-1-Verify", cell_s), Paragraph("Qwen2.5-1.5B (1.5B)", cell_s), Paragraph("986 MB", cell_s), Paragraph("VerdictAI FEVER claim verification", cell_s), Paragraph("FEVER v1.0 &amp; v2.0 (429K); 3 verdict classes", cell_s)],
        [Paragraph("Insight-1-ERP", cell_s), Paragraph("Qwen3-4B (4B)", cell_s), Paragraph("2.5 GB", cell_s), Paragraph("Softsasi ERP EN/BN Text-to-SQL &amp; BI", cell_s), Paragraph("2.0226 &rarr; 0.0199 train; 0.04627 eval (Step 60)", cell_s)],
        [Paragraph("Commerce-1-Order", cell_s), Paragraph("Qwen3-8B (8B)", cell_s), Paragraph("5.0 GB", cell_s), Paragraph("E-Commerce EN/BN &lt;tool_call&gt; ordering", cell_s), Paragraph("1.9767 &rarr; 0.0538 train; 0.1258 eval (Step 30)", cell_s)],
        [Paragraph("Kanban-1-Planner", cell_s), Paragraph("Qwen3-14B (14B)", cell_s), Paragraph("9.0 GB", cell_s), Paragraph("Softsasi Kanban Export v1 JSON boards", cell_s), Paragraph("0.3934 &rarr; 0.031x train; 0.17946 eval (ckpt-30)", cell_s)],
        [Paragraph("Store-1-Publisher", cell_s), Paragraph("Mistral-Small-24B", cell_s), Paragraph("14.3 GB", cell_s), Paragraph("Softsasi Store ASO &amp; legal compliance", cell_s), Paragraph("6.8557 &rarr; 3.0921 train; 3.1287 eval (Step 36)", cell_s)],
    ]
    t1 = Table(suite_rows, colWidths=[1.22 * inch, 1.34 * inch, 0.68 * inch, 1.98 * inch, 1.88 * inch])
    t1.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e293b")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(t1)
    story.append(Spacer(1, 8))

    story.append(Paragraph("2. Zero-PII Dataset Construction &amp; Banglish Linguistic Handling", h1_s))
    story.append(Paragraph(
        "Real-world SaaS and Firebase exports frequently contain user PII—account emails, phone numbers, reviewer usernames, avatars, and hidden draft flags. "
        "Every Softsasi corpus generator applies deterministic pre-serialization scrubbing to exclude private collections (/users, /reviews), contact fields, "
        "and unpublished drafts while partitioning unseen queries and unseen items strictly into held-out validation splits:",
        body_s,
    ))
    story.append(Paragraph(
        "<b>&bull; Store-1-Search-Dataset (900 train / 90 eval):</b> Grounded in 71 visible public Softsasi Store items across Websites, Apps, Games, and Assets plus "
        "synthetic listings covering Themes and Plugins (plus 6 unseen held-out apps in eval). Tasks split into 50% aiSearch JSON ID arrays, 30% multilingual query "
        "expansion ({categories, subcategories, keywords}), and 20% batch reranking, capped at 6,276 chars (~1,569 est. tokens) to fit 2,048 context cleanly.<br/>"
        "<b>&bull; Insight-1-ERP-Analytics-Dataset (840 train / 50 eval):</b> Bilingual English and Bangla BI queries paired with deterministic SQL and structured tables "
        "augmented with SQLite-executable validation queries.<br/>"
        "<b>&bull; Commerce-1-Order-AI-Dataset (1,900 convs / 100 eval):</b> Multi-turn trilingual ordering dialogues backed by 101 menu items and 3,386 schema-checked &lt;tool_call&gt; payloads.<br/>"
        "<b>&bull; Kanban-1-Planner-Dataset (1,080 boards / 80 eval):</b> Enforces exact Softsasi Kanban Export v1 nesting, column palette hex codes (#6b7280, #3b82f6, #10b981), "
        "priority enums (red, orange, green), and in-place JSON editing across 4,101 tasks.<br/>"
        "<b>&bull; Store-1-Publisher-Dataset (600 train / 60 eval):</b> Covers all 6 Store categories, Android/Windows/Web targets, age ratings (3+ to 18+), and Privacy/Terms/Cookie generation "
        "under a strict zero-placeholder validator prohibiting bracketed tokens such as [Company Name].<br/>"
        "<b>&bull; Neural-1-Verify (FEVER + 50 EN/BN probes):</b> Trained on FEVER v1.0/v2.0 (429K rows) and evaluated across 50 bilingual English/Bangla claim-evidence pairs.",
        body_s,
    ))
    story.append(Paragraph(
        "<b>Code-Switching &amp; Banglish Mapping:</b> User queries in Bangladesh mix Romanized Bengali phonetics with English software nouns "
        "(e.g., <i>'current kokhon jabe load shedding schedule dekhbo'</i> or <i>'Bhai 2ta chicken biryani cart e add koro'</i>). Rather than translating via an external API, "
        "supervised examples pair authentic Banglish phrasing directly with canonical Store IDs, SQL predicates, and JSON tool arguments inside Qwen3.5's 248,320-token "
        "and Qwen3's 151,936-token vocabularies.",
        body_s,
    ))

    story.append(Paragraph("3. Fine-Tuning Engineering, Hyperparameters &amp; Quantization", h1_s))
    story.append(Paragraph(
        "All fine-tunes executed on dual NVIDIA Tesla T4 GPUs (2&times; 15 GiB VRAM) under Unsloth DDP or FSDP2 sharding using assistant-completion-only loss "
        "and sequence packing. Table 2 records the verified training configuration across models:",
        body_s,
    ))

    hp_rows = [
        [Paragraph("<b>Model</b>", cell_b), Paragraph("<b>Method &amp; Sharding</b>", cell_b), Paragraph("<b>LoRA Config</b>", cell_b), Paragraph("<b>Ctx / Batch / LR</b>", cell_b), Paragraph("<b>Steps &amp; Exported Ckpt</b>", cell_b)],
        [Paragraph("Store-1-Search (0.8B)", cell_s), Paragraph("LoRA 16-bit (DDP 2x T4)", cell_s), Paragraph("r=16, alpha=16, lang-only", cell_s), Paragraph("2048 / 1x8x2=16 / 2e-4", cell_s), Paragraph("60 steps (6m11s); ckpt-40 merged", cell_s)],
        [Paragraph("Neural-1-Verify (1.5B)", cell_s), Paragraph("QLoRA 4-bit (Unsloth)", cell_s), Paragraph("Linear + MLP adapters", cell_s), Paragraph("32K max / FP16 merge", cell_s), Paragraph("FEVER SFT; Q4_K_M 986 MB GGUF", cell_s)],
        [Paragraph("Insight-1-ERP (4B)", cell_s), Paragraph("QLoRA 4-bit (2x T4)", cell_s), Paragraph("Attention + MLP LoRA", cell_s), Paragraph("256K ctx / ChatML SFT", cell_s), Paragraph("90 steps; Step 60 eval 0.04627", cell_s)],
        [Paragraph("Commerce-1-Order (8B)", cell_s), Paragraph("QLoRA 4-bit (2x T4)", cell_s), Paragraph("Attention + MLP LoRA", cell_s), Paragraph("40K ctx / ChatML tools", cell_s), Paragraph("33 steps; Step 30 eval 0.1258", cell_s)],
        [Paragraph("Kanban-1-Planner (14B)", cell_s), Paragraph("QLoRA FSDP2 (2x T4)", cell_s), Paragraph("r=32, alpha=32", cell_s), Paragraph("4096 / 1x8 / 1e-4", cell_s), Paragraph("60 steps; ckpt-30 eval 0.17946", cell_s)],
        [Paragraph("Store-1-Publisher (24B)", cell_s), Paragraph("QLoRA FSDP2 (2x T4)", cell_s), Paragraph("r=16, alpha=16", cell_s), Paragraph("2560 / 1x8 / 1e-4", cell_s), Paragraph("36 steps; Step 36 eval 3.1287", cell_s)],
    ]
    t_hp = Table(hp_rows, colWidths=[1.34 * inch, 1.32 * inch, 1.24 * inch, 1.32 * inch, 1.88 * inch])
    t_hp.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e293b")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(t_hp)
    story.append(Spacer(1, 6))

    story.append(Paragraph(
        "<b>Key Systems Lessons:</b> First, on Qwen3.5-0.8B (248,320 vocabulary), micro-batch size 4 at 2,048 context exhausted 14.51/14.56 GiB VRAM at Step 0 due to "
        "cross-entropy logits and Gated DeltaNet recurrent states; reducing micro-batch to 1 with gradient accumulation 8 cut peak VRAM to <b>6.75 GiB</b>. "
        "Second, hybrid reasoning models (Qwen3/Qwen3.5) emit &lt;think&gt; tokens by default unless suppressed via <i>think=False</i> (Ollama /api/chat) or "
        "<i>enable_thinking=False</i> (Transformers Jinja templates), making deterministic runtime flags essential for strict JSON SLAs.",
        body_s,
    ))

    story.append(Paragraph("4. Empirical Verification: Base Model vs. Softsasi Fine-Tune", h1_s))
    story.append(Paragraph(
        "We evaluated models head-to-head via <b>softsasi-evals</b> (eval_runner.py) using deterministic greedy decoding (temperature=0.0, think=False) and live "
        "memory accounting via Ollama /api/ps. Table 3 summarizes both our measured 50-case CPU comparison on Store-1-Search (547 MB Q4_K_M vs. stock Qwen3.5-0.8B) "
        "and our 2&times; T4 unseen-board comparison on Kanban-1-Planner.",
        body_s,
    ))

    eval_rows = [
        [Paragraph("<b>Task &amp; Compute</b>", cell_b), Paragraph("<b>Model</b>", cell_b), Paragraph("<b>Cases</b>", cell_b), Paragraph("<b>Valid Schema %</b>", cell_b), Paragraph("<b>Task Acc %</b>", cell_b), Paragraph("<b>Speed / Loaded Mem</b>", cell_b)],
    ]
    for r in search_res:
        eval_rows.append([
            Paragraph("Store Search (CPU)", cell_s),
            Paragraph(r["model"], cell_s),
            Paragraph(str(r["cases"]), cell_s),
            Paragraph(f"{r['valid_schema_pct']}%", cell_s),
            Paragraph(f"{r['task_acc_pct']}%", cell_s),
            Paragraph(f"{r['gen_tok_per_sec']} tok/s &middot; {r['avg_wall_ms']/1000:.2f}s &middot; {r['loaded_ram_mb']} MB", cell_s),
        ])
    eval_rows.append([
        Paragraph("Kanban Export v1 (2x T4)", cell_s),
        Paragraph("Qwen3-14B (Base)", cell_s),
        Paragraph("Unseen Probe", cell_s),
        Paragraph("Failed enums/hex", cell_s),
        Paragraph("Failed (1,2,3 IDs)", cell_s),
        Paragraph("Non-thinking 16-bit / QLoRA", cell_s),
    ])
    eval_rows.append([
        Paragraph("Kanban Export v1 (2x T4)", cell_s),
        Paragraph("Softsasi/Kanban-1-Planner", cell_s),
        Paragraph("Unseen Probe", cell_s),
        Paragraph("100.0% Pass", cell_s),
        Paragraph("100.0% Pass", cell_s),
        Paragraph("9.0 GB Q4_K_M GGUF", cell_s),
    ])

    t2 = Table(eval_rows, colWidths=[1.22 * inch, 1.54 * inch, 0.68 * inch, 0.90 * inch, 0.90 * inch, 1.86 * inch])
    t2.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e293b")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(t2)
    story.append(Spacer(1, 8))

    story.append(Paragraph("4.1 Qualitative Failure Analysis (Store-1-Search vs. Stock Qwen3.5-0.8B)", h2_s))
    story.append(Paragraph(
        "Inspection of held-out query-expansion completions explains the 0.0% &rarr; 100.0% valid schema jump. Even with think=False, stock Qwen3.5-0.8B "
        "invents verbose nested object arrays and exhausts the 128-token budget before closing JSON braces, whereas Softsasi/store-1-search emits exact compact keys in ~18.4 tokens:",
        body_s,
    ))
    story.append(Preformatted(
        'Base qwen3.5:0.8b (48.5s, truncated):\n'
        '  {"categories": [{"type": "website", "name": "Doctor Clinic Booking...", ...}\n\n'
        'Softsasi/store-1-search (5.8s, valid schema):\n'
        '  {"categories": ["Websites"], "subcategories": ["Health & Fitness"],\n'
        '   "keywords": ["clinic", "booking", "doctor", "english", "bengali"]}',
        code_s,
    ))
    story.append(Spacer(1, 6))

    story.append(Paragraph("5. Production Software Integration &amp; Registry Matrix", h1_s))
    story.append(Paragraph(
        "All six models ship with FastAPI microservices (/v1/search, /v1/verify, /v1/erp, /v1/commerce, /v1/kanban, /v1/publisher), Dockerfiles, and Ollama tags "
        "under Apache-2.0. Table 4 inventories live software endpoints and public weights:",
        body_s,
    ))

    reg_rows = [
        [Paragraph("<b>Model</b>", cell_b), Paragraph("<b>Production Site</b>", cell_b), Paragraph("<b>Ollama Tag</b>", cell_b), Paragraph("<b>Hugging Face &amp; Kaggle</b>", cell_b)],
        [Paragraph("Store-1-Search", cell_s), Paragraph("store.softsasi.com", cell_s), Paragraph("Softsasi/store-1-search", cell_s), Paragraph("Softsasi/Store-1-Search &middot; Kaggle Model &amp; 10.0 DS", cell_s)],
        [Paragraph("Neural-1-Verify", cell_s), Paragraph("verdictai.softsasi.com", cell_s), Paragraph("Softsasi/neural-1-verify", cell_s), Paragraph("Softsasi/Neural-1-Verify &middot; FEVER Dataset", cell_s)],
        [Paragraph("Insight-1-ERP", cell_s), Paragraph("erp.softsasi.com", cell_s), Paragraph("Softsasi/insight-1-erp", cell_s), Paragraph("Softsasi/Insight-1-ERP-Analytics &middot; Kaggle", cell_s)],
        [Paragraph("Commerce-1-Order", cell_s), Paragraph("softsasi.com/services/ecommerce", cell_s), Paragraph("Softsasi/commerce-1-order", cell_s), Paragraph("Softsasi/Commerce-1-Order-AI &middot; Kaggle", cell_s)],
        [Paragraph("Kanban-1-Planner", cell_s), Paragraph("softsasi.com/account#kanban", cell_s), Paragraph("Softsasi/kanban-1-planner", cell_s), Paragraph("Softsasi/Kanban-1-Planner &middot; Kaggle 14B", cell_s)],
        [Paragraph("Store-1-Publisher", cell_s), Paragraph("store.softsasi.com", cell_s), Paragraph("Softsasi/store-1-publisher", cell_s), Paragraph("Softsasi/Store-1-Publisher &middot; Kaggle 24B", cell_s)],
    ]
    t_reg = Table(reg_rows, colWidths=[1.25 * inch, 1.75 * inch, 1.65 * inch, 2.45 * inch])
    t_reg.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e293b")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(t_reg)
    story.append(Spacer(1, 8))

    story.append(Paragraph("6. Conclusion, Limitations &amp; Citation", h1_s))
    story.append(Paragraph(
        "By matching parameter scale strictly to schema complexity across 0.8B to 24B models, removing user PII prior to SFT, and validating non-thinking "
        "GGUF inference under deterministic harnesses, Softsasi delivers reliable multilingual EN/Bangla/Banglish automation on commodity CPUs and 2&times; T4 GPUs. "
        "Current measured Base-vs-Fine-Tune CPU runs cover Store-1-Search (50 cases) alongside 2&times; T4 unseen-board validation on Kanban-1-Planner; reproducible Kaggle GPU "
        "notebooks inside softsasi-evals enable full 430-case GPU evaluation across the remaining 4B, 8B, and 24B tiers.",
        body_s,
    ))
    story.append(Preformatted(
        "@techreport{samrat2026softsasi,\n"
        "  title       = {Softsasi Enterprise AI Suite: Purpose-Sized Open-Weight LLMs\n"
        "                 (0.8B to 24B) for English, Bangla, and Banglish Software},\n"
        "  author      = {Samrat, Shakil Anower},\n"
        "  institution = {Softsasi NextGen Research, Softsasi},\n"
        "  year        = {2026},\n"
        "  doi         = {10.5281/zenodo.24757015},\n"
        "  url         = {https://research.softsasi.com}\n"
        "}",
        code_s,
    ))

    story.append(Paragraph("References", h1_s))
    ref_s = ParagraphStyle(
        "Ref", parent=styles["Normal"], fontName="Helvetica", fontSize=8.4, leading=11.8, spaceAfter=3.5
    )
    story.append(Paragraph(
        "[1] Qwen Team. <i>Qwen3 Technical Report</i> &amp; <i>Qwen3.5 Open-Weight Models</i> (0.8B, 4B, 8B, 14B). Alibaba Cloud, 2025–2026.<br/>"
        "[2] Mistral AI. <i>Mistral-Small-24B-Instruct-2501</i>. Apache-2.0 Release, 2025.<br/>"
        "[3] Thorne, J., Vlachos, A., Christodoulopoulos, C., &amp; Mittal, A. <i>FEVER: A Large-Scale Dataset for Fact Extraction and VERification</i>. NAACL-HLT, 2018.<br/>"
        "[4] Han, D., &amp; Han, M. <i>Unsloth: Fast &amp; Memory-Efficient LoRA/QLoRA Fine-Tuning</i>. github.com/unslothai/unsloth, 2024–2026.<br/>"
        "[5] Softsasi NextGen Research. <i>Softsasi Enterprise AI Suite &amp; Evaluation Harness</i>. www.softsasi.com &middot; research.softsasi.com &middot; github.com/Softsasi/softsasi-evals, 2026.",
        ref_s,
    ))

    doc.build(story)
    print("Built PDF:", pdf_path)

    md = (
        "# Softsasi Enterprise AI Suite: Purpose-Sized Open-Weight LLMs (0.8B to 24B) for English, Bangla, and Romanized Banglish Software Systems\n\n"
        "**Author:** Shakil Anower Samrat — [Softsasi NextGen Research](https://research.softsasi.com) ([Softsasi](https://www.softsasi.com))  \n"
        "**DOI (All Versions):** [10.5281/zenodo.24757015](https://doi.org/10.5281/zenodo.24757015)  \n"
        "**PDF:** [`Softsasi_Enterprise_AI_Suite_Technical_Report.pdf`](Softsasi_Enterprise_AI_Suite_Technical_Report.pdf)  \n"
        "**Reproducible Evals:** [github.com/Softsasi/softsasi-evals](https://github.com/Softsasi/softsasi-evals)\n\n"
        "## Empirical Highlights (`50`-Case Held-Out CPU Benchmark)\n\n"
        "| Model | Cases | Valid Schema % | EN/BN/Banglish Acc % | Gen tok/s | Avg Wall Latency | Loaded RAM |\n"
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |\n"
    )
    for r in search_res:
        md += f"| `{r['model']}` | {r['cases']} | **{r['valid_schema_pct']}%** | **{r['task_acc_pct']}%** | `{r['gen_tok_per_sec']}` | `{r['avg_wall_ms']/1000:.2f}s` | `{r['loaded_ram_mb']} MB` |\n"
    with open(os.path.join(PAPER_DIR, "PAPER.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write(md)


if __name__ == "__main__":
    res = load_search_results()
    build_pdf_and_md(res)
