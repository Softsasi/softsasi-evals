# Softsasi Enterprise AI Suite (`softsasi-evals`)

**Reproducible Head-to-Head Verification Benchmarks (`Base Model` vs. `Softsasi Fine-Tune`)** across **430 held-out English, Bangla (`বাংলা`), and Romanized Banglish** test cases built by **[Softsasi](https://www.softsasi.com)**.

- **Technical Report PDF (Zenodo / Citation Ready):** [`paper/Softsasi_Enterprise_AI_Suite_Technical_Report.pdf`](paper/Softsasi_Enterprise_AI_Suite_Technical_Report.pdf)
- **Markdown Paper:** [`paper/PAPER.md`](paper/PAPER.md)
- **Automated Scorer:** [`eval_runner.py`](eval_runner.py)
- **Kaggle 2× T4 GPU Benchmark Notebook:** [`notebooks/run_suite_benchmarks_kaggle_t4.ipynb`](notebooks/run_suite_benchmarks_kaggle_t4.ipynb)

---

## Verified Head-to-Head Proof (`Base Model` vs. `Softsasi Fine-Tune`)

### 1. `Store-1-Search` (`0.8B`) — Measured 50-Case CPU Benchmark (Ollama, Greedy `temperature=0.0`, `think=False`)

| Metric | Stock Base (`qwen3.5:0.8b`) | **Softsasi (`Softsasi/store-1-search`)** | Improvement |
| :--- | :--- | :--- | :--- |
| **Valid JSON Schema Adherence (%)** | `0.0%` (`0/50`) | **`100.0%`** (`50/50`) | **`+100.0 pp`** |
| **EN / Bangla / Banglish Accuracy (%)** | `0.0%` (`0/50`) | **`86.0%`** (`43/50`) | **`+86.0 pp`** |
| **Generation Speed (`tok/s`)** | `1.2 tok/s` | **`4.4 tok/s`** | **`3.7× faster`** |
| **Avg End-to-End CPU Latency** | `79.73 s` (`79,726.4 ms`) | **`15.54 s`** (`15,544.5 ms`) | **`5.1× faster`** |
| **Avg Completion Length** | `72.5 tokens` | **`18.4 tokens`** | **`3.9× leaner`** |
| **Loaded Peak RAM (`/api/ps`)** | `520.2 MB` | **`626.8 MB`** (`Q4_K_M`) | Fits `<1 GB` RAM |

> Raw reproducible JSON artifact: [`results_search_cpu_50.json`](results_search_cpu_50.json)

### 2. Full 6-Model Held-Out Evaluation Suite (`430` Total Cases)

| Model | Dataset File | Cases | Observed Eval Metrics |
| :--- | :--- | :--- | :--- |
| **`Store-1-Search` (0.8B)** | [`datasets/store_1_search_eval_90.jsonl`](datasets/store_1_search_eval_90.jsonl) | `90` | **CPU 50-case**: `100.0%` JSON schema, `86.0%` EN/BN/Banglish acc; Val loss `~0.1889` (`ckpt-40`) |
| **`Neural-1-Verify` (1.5B)** | [`datasets/neural_1_verify_eval_50.jsonl`](datasets/neural_1_verify_eval_50.jsonl) | `50` | FEVER `SUPPORTS`/`REFUTES`/`NOT ENOUGH INFO` (`986 MB` `Q4_K_M`) |
| **`Insight-1-ERP` (4B)** | [`datasets/insight_1_erp_eval_50.jsonl`](datasets/insight_1_erp_eval_50.jsonl) | `50` | Val loss `0.23164` → **`0.04627`** (Step 60); SQLite execution validator included |
| **`Commerce-1-Order` (8B)** | [`datasets/commerce_1_order_eval_100.jsonl`](datasets/commerce_1_order_eval_100.jsonl) | `100` | Val loss `0.42558` → **`0.1258`** (Step 30); `3,386` validated `<tool_call>` JSONs |
| **`Kanban-1-Planner` (14B)** | [`datasets/kanban_1_planner_eval_80.jsonl`](datasets/kanban_1_planner_eval_80.jsonl) | `80` | **2× T4 unseen probe**: **`100%`** Export v1 enum/hex pass vs **Base failed**; Val loss **`0.17946`** (`ckpt-30`) |
| **`Store-1-Publisher` (24B)** | [`datasets/store_1_publisher_eval_60.jsonl`](datasets/store_1_publisher_eval_60.jsonl) | `60` | Val loss `4.5429` → **`3.1287`** (Step 36); zero-placeholder compliance check |

---

## Reproduce Locally or on Kaggle (`2× Tesla T4`)

```bash
pip install -r requirements.txt

# Evaluate Store-1-Search (0.8B) vs Base Qwen3.5-0.8B
ollama pull qwen3.5:0.8b
ollama pull Softsasi/store-1-search
python -u eval_runner.py --task search --limit 50 --out results_search_cpu_50.json

# Evaluate Insight-1-ERP (SQLite execution sandbox), Kanban, Commerce, Verify, or Publisher
python -u eval_runner.py --task erp --limit 50
python -u eval_runner.py --task verify --limit 50
python -u eval_runner.py --task kanban --limit 80
python -u eval_runner.py --task commerce --limit 100
python -u eval_runner.py --task publisher --limit 60
```

For full **GPU `2× T4` throughput & VRAM benchmarks** across `4B`–`24B`, run [`notebooks/run_suite_benchmarks_kaggle_t4.ipynb`](notebooks/run_suite_benchmarks_kaggle_t4.ipynb).

---

## Ecosystem Links

- **Unified GitHub Suite:** [Softsasi/-Softsasi-AI-Suite](https://github.com/Softsasi/-Softsasi-AI-Suite)
- **Hugging Face Collection:** [Softsasi Enterprise AI Suite](https://huggingface.co/collections/Softsasi/softsasi-enterprise-ai-suite-6b0b8c6cff9a86755a727c4c)
- **Kaggle Collection:** [Softsasi Enterprise AI Suite (20 items)](https://www.kaggle.com/work/collections/19710065)
- **Ollama Profile:** [ollama.com/Softsasi](https://ollama.com/Softsasi)
- **Website & Sitemap:** [softsasi.com](https://www.softsasi.com) · [softsasi.com/sitemap](https://www.softsasi.com/sitemap)

- **Zenodo Technical Report DOI:** [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24757016.svg)](https://doi.org/10.5281/zenodo.24757016) (`10.5281/zenodo.24757016`)
