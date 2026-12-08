"""Automated Head-to-Head Benchmark Runner for the Softsasi Enterprise AI Suite.

Evaluates Base Model vs. Softsasi Fine-Tune across held-out EN / Bangla / Banglish
test cases using Ollama (/api/chat with think=False + /api/ps memory metrics) or any
OpenAI-compatible endpoint.
"""

import argparse
import json
import os
import re
import sqlite3
import time
from typing import Any, Dict, List

import requests

OLLAMA_HOST = os.getenv("OLLAMA_HOST_URL", "http://localhost:11434")

SUITE_EVALS = {
    "search": {
        "dataset": "datasets/store_1_search_eval_90.jsonl",
        "softsasi_model": "softsasi/store-1-search",
        "base_model": "qwen3.5:0.8b",
        "metric_name": "Banglish/EN/BN Search & Query-Expand Schema",
    },
    "verify": {
        "dataset": "datasets/neural_1_verify_eval_50.jsonl",
        "softsasi_model": "Softsasi/neural-1-verify",
        "base_model": "qwen2.5:1.5b",
        "metric_name": "FEVER Verdict Accuracy",
    },
    "erp": {
        "dataset": "datasets/insight_1_erp_eval_50.jsonl",
        "softsasi_model": "Softsasi/insight-1-erp",
        "base_model": "qwen3:4b",
        "metric_name": "SQLite Execution & Syntax Accuracy",
    },
    "commerce": {
        "dataset": "datasets/commerce_1_order_eval_100.jsonl",
        "softsasi_model": "Softsasi/commerce-1-order",
        "base_model": "qwen3:8b",
        "metric_name": "<tool_call> JSON Adherence",
    },
    "kanban": {
        "dataset": "datasets/kanban_1_planner_eval_80.jsonl",
        "softsasi_model": "Softsasi/kanban-1-planner",
        "base_model": "qwen3:14b",
        "metric_name": "Export v1 Strict Schema Adherence",
    },
    "publisher": {
        "dataset": "datasets/store_1_publisher_eval_60.jsonl",
        "softsasi_model": "Softsasi/store-1-publisher",
        "base_model": "mistral-small:24b",
        "metric_name": "Zero-Placeholder Compliance",
    },
}


def strip_thinking(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL).strip()


def try_parse_json(text: str) -> Any:
    cleaned = strip_thinking(text)
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z]*\n?", "", cleaned)
        cleaned = re.sub(r"\n?```$", "", cleaned).strip()
    return json.loads(cleaned)


def _extract_sql(text: str) -> str:
    cleaned = strip_thinking(text)
    m = re.search(r"```sql\s*(.*?)```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    m2 = re.search(r"```\s*(.*?)```", cleaned, flags=re.DOTALL)
    return m2.group(1).strip() if m2 else cleaned


def check_sql_sqlite(text: str) -> bool:
    sql = _extract_sql(text)
    if not re.search(r"\bselect\b", sql, flags=re.IGNORECASE):
        return False
    conn = sqlite3.connect(":memory:")
    cur = conn.cursor()
    cur.executescript(
        """
        CREATE TABLE customers(id INTEGER, name TEXT, created_at TEXT);
        CREATE TABLE products(sku TEXT, name TEXT, cost_price REAL, sell_price REAL);
        CREATE TABLE orders(id INTEGER, customer_id INTEGER, payment_method TEXT, total_bdt REAL);
        CREATE TABLE order_items(order_id INTEGER, product_name TEXT, qty INTEGER);
        CREATE TABLE invoices(id INTEGER, customer_id INTEGER, status TEXT, total_bdt REAL, created_at TEXT);
        CREATE TABLE inventory(branch_id TEXT, sku TEXT, qty INTEGER);
        CREATE TABLE employees(id INTEGER, department TEXT, status TEXT);
        CREATE TABLE expenses(branch_id TEXT, expense_date TEXT, amount_bdt REAL);
        CREATE TABLE sales(id INTEGER, branch TEXT, amount_bdt REAL, sale_date TEXT);
        """
    )
    first_stmt = sql.split(";")[0].strip()
    cur.execute(first_stmt)
    return True


def score_case(task: str, pred: str, gold: str, allow_lenient_parse: bool = False, user_text: str = "") -> Dict[str, bool]:
    raw_clean = strip_thinking(pred)
    has_think = "<think>" in (pred or "")
    has_fence = raw_clean.startswith("```")
    strict_fmt = True if allow_lenient_parse else ((not has_think) and (not has_fence))
    if task == "search":
        try:
            p = try_parse_json(pred)
            g = json.loads(gold)
            if isinstance(g, list):
                schema_ok = strict_fmt and isinstance(p, list) and all(isinstance(x, str) for x in p)
                exact = set(p) == set(g) if isinstance(p, list) else False
            elif isinstance(g, dict):
                schema_ok = (
                    strict_fmt
                    and isinstance(p, dict)
                    and all(k in p and isinstance(p[k], list) and all(isinstance(s, str) for s in p[k]) for k in ("categories", "subcategories", "keywords"))
                )
                exact = schema_ok and bool(set(p.get("categories", [])) & set(g.get("categories", [])))
            else:
                schema_ok, exact = False, False
            return {"valid_schema": schema_ok, "task_pass": schema_ok and exact}
        except Exception:
            return {"valid_schema": False, "task_pass": False}

    if task == "verify":
        label = next((lbl for lbl in ("SUPPORTS", "REFUTES", "NOT ENOUGH INFO") if lbl in raw_clean.upper()), "")
        return {"valid_schema": bool(label), "task_pass": label == gold.strip()}

    if task == "erp":
        fmt_ok = True if allow_lenient_parse else (not has_think)
        gold_s = (gold or "").strip()
        if gold_s.startswith("{") or gold_s.startswith("["):
            try:
                p = try_parse_json(pred)
                g = json.loads(gold_s)
                no_fence = allow_lenient_parse or (not has_fence)
                schema_ok = fmt_ok and no_fence and isinstance(p, type(g))
                if isinstance(g, dict) and isinstance(p, dict):
                    exact = set(g.keys()).issubset(set(p.keys()))
                else:
                    exact = schema_ok and bool(p)
                return {"valid_schema": schema_ok, "task_pass": schema_ok and exact}
            except Exception:
                return {"valid_schema": False, "task_pass": False}

        if "```sql" in gold_s.lower() or re.match(r"^(?:select\s+|with\s+[a-z_][a-z0-9_]*\s+as\s*\()", gold_s, flags=re.IGNORECASE):
            sql_pred = _extract_sql(pred)
            sql_low = sql_pred.lower()
            is_sqlite_gold = False
            try:
                is_sqlite_gold = check_sql_sqlite(gold_s)
            except Exception:
                is_sqlite_gold = False
            if is_sqlite_gold:
                try:
                    ok = fmt_ok and check_sql_sqlite(pred)
                except Exception:
                    ok = False
                return {"valid_schema": ok, "task_pass": ok}
            balanced = sql_pred.count("(") == sql_pred.count(")")
            has_core = bool(re.search(r"\bselect\b", sql_low)) and bool(re.search(r"\bfrom\b", sql_low)) and balanced and not re.search(r"\b(drop|truncate|delete)\b", sql_low)
            gold_low = _extract_sql(gold_s).lower()
            tables = [t for t in ("invoices", "invoice_products", "invoice_payments", "bills", "bill_products", "vendors", "customers", "products", "pipelines", "deals", "orders", "inventory") if t in gold_low]
            table_match = (not tables) or any(t in sql_low for t in tables)
            ok = fmt_ok and has_core and table_match
            return {"valid_schema": fmt_ok and has_core, "task_pass": ok}

        quant_hits = re.findall(r"\b\d[\d,.]*(?:%|x)?\b|\$[\d,.]+", raw_clean)
        valid = fmt_ok and len(raw_clean) >= 80 and not raw_clean.startswith("{")
        passed = valid and len(raw_clean) >= 120 and len(quant_hits) >= 2
        return {"valid_schema": valid, "task_pass": passed}

    if task == "commerce":
        tc = re.findall(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", pred or "", flags=re.DOTALL)
        valid = False
        if tc:
            try:
                json.loads(tc[0])
                valid = True
            except Exception:
                valid = False
        else:
            valid = "<tool_call>" not in (gold or "") and len(raw_clean) > 0
        return {"valid_schema": valid, "task_pass": valid}

    if task == "kanban":
        try:
            p = try_parse_json(pred)
            ok = isinstance(p, dict) and ("columns" in p or "tasks" in p or "title" in p)
            return {"valid_schema": ok and (True if allow_lenient_parse else not has_think), "task_pass": ok}
        except Exception:
            return {"valid_schema": False, "task_pass": False}

    if task == "publisher":
        bad_ph = bool(re.search(r"\[(?:Company|App Name|Developer|Date|Email|Insert)[^\]]*\]|\{[a-zA-Z_]+\}", raw_clean))
        ok = len(raw_clean) >= 80 and not bad_ph
        return {"valid_schema": not bad_ph, "task_pass": ok}

    return {"valid_schema": False, "task_pass": False}


def get_loaded_mem_mb(model_id: str) -> tuple:
    try:
        ps = requests.get(f"{OLLAMA_HOST}/api/ps", timeout=5).json()
        target = model_id.split(":")[0].lower()
        for m in ps.get("models", []):
            name_l = m.get("name", "").lower()
            model_l = m.get("model", "").lower()
            if name_l.startswith(target) or model_l.startswith(target) or model_l == model_id.lower():
                ram_mb = round(m.get("size", 0) / (1024 * 1024), 1)
                vram_mb = round(m.get("size_vram", 0) / (1024 * 1024), 1)
                return ram_mb, vram_mb
    except Exception:
        pass
    return 0.0, 0.0


FAIR_FORMAT_HINTS = {
    "search": "Return ONLY valid JSON matching the exact schema requested (either a JSON array of ID strings or {\"categories\": [...], \"subcategories\": [...], \"keywords\": [...]}). No prose or markdown.",
    "verify": "Reply with ONLY one label: SUPPORTS, REFUTES, or NOT ENOUGH INFO.",
    "erp": "Match the exact output modality requested: strict JSON when JSON is asked, executable SQL when SQL is asked, or concise quantitative BI recommendations otherwise.",
    "commerce": "Use <tool_call>{\"name\": ..., \"arguments\": {...}}</tool_call> when ordering or updating the cart.",
    "kanban": "Return ONLY valid Softsasi Kanban Export v1 JSON with title, columns, and tasks.",
    "publisher": "Write complete publish-ready copy with zero bracketed placeholders like [Company Name].",
}


def benchmark_model(task: str, model_id: str, rows: List[dict], limit: int, num_predict: int, mode: str = "softsasi") -> Dict[str, Any]:
    subset = rows[:limit]
    valid_schema = 0
    task_pass = 0
    total_eval_tokens = 0
    total_eval_ns = 0
    total_wall_s = 0.0
    ram_mb = 0.0
    vram_mb = 0.0

    effective_predict = max(num_predict, 512) if mode in ("raw", "fair") else num_predict
    allow_lenient = mode == "fair"

    for idx, r in enumerate(subset, 1):
        msgs = [dict(m) for m in r["messages"] if m["role"] != "assistant"]
        if mode == "fair" and task in FAIR_FORMAT_HINTS:
            hint = FAIR_FORMAT_HINTS[task]
            if msgs and msgs[0]["role"] == "system":
                msgs[0]["content"] = msgs[0]["content"].rstrip() + "\n" + hint
            else:
                msgs.insert(0, {"role": "system", "content": hint})
        gold = next((m["content"] for m in reversed(r["messages"]) if m["role"] == "assistant"), "")
        payload = {
            "model": model_id,
            "messages": msgs,
            "stream": False,
            "options": {"temperature": 0.0, "num_predict": effective_predict},
        }
        if mode != "raw":
            payload["think"] = False
        t0 = time.perf_counter()
        resp = requests.post(f"{OLLAMA_HOST}/api/chat", json=payload, timeout=300).json()
        dt = time.perf_counter() - t0
        out = (resp.get("message") or {}).get("content") or ""
        ec = resp.get("eval_count") or max(1, len(out) // 4)
        ed = resp.get("eval_duration") or int(dt * 1e9)
        total_eval_tokens += ec
        total_eval_ns += ed
        total_wall_s += dt

        res = score_case(task, out, gold, allow_lenient_parse=allow_lenient)
        valid_schema += int(res["valid_schema"])
        task_pass += int(res["task_pass"])

        r_mb, v_mb = get_loaded_mem_mb(model_id)
        ram_mb = max(ram_mb, r_mb)
        vram_mb = max(vram_mb, v_mb)

        if idx % 5 == 0 or idx == len(subset):
            tps = total_eval_tokens / max(total_eval_ns / 1e9, 1e-6)
            print(f"  [{model_id} | {mode}] {idx}/{len(subset)} | schema={valid_schema}/{idx} | acc={task_pass}/{idx} | gen_tok/s={tps:.1f}", flush=True)

    n = max(1, len(subset))
    return {
        "task": task,
        "model": model_id,
        "mode": mode,
        "cases": len(subset),
        "valid_schema_pct": round(100.0 * valid_schema / n, 1),
        "task_acc_pct": round(100.0 * task_pass / n, 1),
        "gen_tok_per_sec": round(total_eval_tokens / max(total_eval_ns / 1e9, 1e-6), 1),
        "avg_tokens": round(total_eval_tokens / n, 1),
        "avg_wall_ms": round(1000.0 * total_wall_s / n, 1),
        "loaded_ram_mb": ram_mb,
        "loaded_vram_mb": vram_mb,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=list(SUITE_EVALS.keys()), required=True)
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--num-predict", type=int, default=128)
    parser.add_argument("--models", nargs="+")
    parser.add_argument("--mode", default="all", help="raw, fair, softsasi, all, or comma-separated modes")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    cfg = SUITE_EVALS[args.task]
    base_dir = os.path.dirname(os.path.abspath(__file__))
    rows = [json.loads(l) for l in open(os.path.join(base_dir, cfg["dataset"]), encoding="utf-8")]

    results = []
    mode_list = [m.strip().lower() for m in args.mode.split(",") if m.strip()]
    if args.mode == "all" and not args.models:
        runs = [
            (cfg["base_model"], "raw"),
            (cfg["base_model"], "fair"),
            (cfg["softsasi_model"], "softsasi"),
        ]
    elif not args.models and all(m in ("raw", "fair", "softsasi") for m in mode_list):
        runs = [
            (cfg["softsasi_model"] if m == "softsasi" else cfg["base_model"], m)
            for m in mode_list
        ]
    else:
        models = args.models or [cfg["base_model"], cfg["softsasi_model"]]
        m_mode = "fair" if args.mode == "all" else args.mode
        runs = [(mid, "softsasi" if "softsasi" in mid.lower() else m_mode) for mid in models]

    for mid, run_mode in runs:
        print(f"\n=== Benchmarking {mid} ({run_mode}) on {args.task} ({min(args.limit, len(rows))} cases) ===", flush=True)
        results.append(benchmark_model(args.task, mid, rows, args.limit, args.num_predict, mode=run_mode))

    print("\n=== SUMMARY ===", flush=True)
    print(json.dumps(results, indent=2), flush=True)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
