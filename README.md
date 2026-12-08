# Softsasi Enterprise AI Suite (`softsasi-evals`)

**Reproducible Head-to-Head Verification Benchmarks (`Base Model` vs. `Softsasi Fine-Tune`)** across **430 held-out English, Bangla (`বাংলা`), and Romanized Banglish** test cases built by **[Softsasi](https://www.softsasi.com)**.

- **Technical Report PDF (Zenodo / Citation Ready):** [`paper/Softsasi_Enterprise_AI_Suite_Technical_Report.pdf`](paper/Softsasi_Enterprise_AI_Suite_Technical_Report.pdf)
- **Markdown Paper:** [`paper/PAPER.md`](paper/PAPER.md)
- **Automated Scorer:** [`eval_runner.py`](eval_runner.py)
- **Kaggle 2× T4 GPU Benchmark Notebook:** [`notebooks/run_suite_benchmarks_kaggle_t4.ipynb`](notebooks/run_suite_benchmarks_kaggle_t4.ipynb)

---

## Verified Head-to-Head Proof (`Stock Raw` vs. `Stock Fair Baseline` vs. `Softsasi Fine-Tune`)

### 1. Live NVIDIA Tesla T4 GPU Benchmarks (`results_*_gpu.json`, Greedy `temperature=0.0`)

| Task (Cases) | Stock Base (`raw`) | Stock Base (`fair`, `think=False`) | **Softsasi Fine-Tune** | Improvement & Throughput |
| :--- | :--- | :--- | :--- | :--- |
| **`Store-1-Search` (`0.8B`, `n=90`)** | `0.0%` schema / `0.0%` acc (`6.89s`) | `0.0%` schema / `0.0%` acc (`1.11s`) | **`100.0%` schema / `87.8%` acc** (`1.02s`) | **`+100.0 pp` schema · `6.74×` faster** (`180.3 tok/s`) |
| **`Neural-1-Verify` (`1.5B`, `n=50`)** | `100.0%` schema / `58.0%` acc (`1.68s`) | `100.0%` schema / `46.0%` acc (`65.1ms`) | **`100.0%` schema / `70.0%` acc** (`93.3ms`) | **`+12.0–24.0 pp` acc** (`163.9 tok/s`) |
| **`Commerce-1-Order` (`8B`, `n=50`)** | `76.0%` schema / `76.0%` acc (`21.85s`) | `100.0%` schema / `100.0%` acc (`7.65s`) | **`100.0%` schema / `100.0%` acc** (`9.64s`) | **`+24.0 pp` vs raw · `188.5 MB` less VRAM** (`5.14 GB`) |
| **`Insight-1-ERP` (`4B`, `n=50`)** | `512.0 tok` (`12.75s`, `3.03 GB`) | `511.9 tok` (`12.28s`, `3.03 GB`) | **`171.6 tok` (`5.14s`, `3.03 GB`)** | **`2.48×` faster termination** (re-eval queued for fixed scorer) |
| **`Kanban-1-Planner` (`14B`, `50` / Probe)** | `46.24s`, `9,209.5 MB` VRAM | `45.62s`, `9,209.5 MB` VRAM | **`100%` Export v1 `2× T4` probe · `8,947.8 MB`** | **`261.7 MB` less VRAM** (`2048`-tok GPU sweep queued) |
| **`Store-1-Publisher` (`24B`, `n=15`)** | `100.0%` (`15/15`, `4.4 tok/s`) | Queued for `2× T4` | Queued for `2× T4` (`FSDP2` `3.13` eval loss) | Partial T4+CPU before 4h Colab session limit |

### 2. CPU Edge Benchmark (`Store-1-Search`, `0.8B`, `n=50`, `results_search_cpu_50.json`)

| Metric | Stock Base (`qwen3.5:0.8b`) | **Softsasi (`Softsasi/store-1-search`)** | Improvement |
| :--- | :--- | :--- | :--- |
| **Valid JSON Schema Adherence (%)** | `0.0%` (`0/50`) | **`100.0%`** (`50/50`) | **`+100.0 pp`** |
| **EN / Bangla / Banglish Accuracy (%)** | `0.0%` (`0/50`) | **`86.0%`** (`43/50`) | **`+86.0 pp`** |
| **Generation Speed (`tok/s`)** | `1.2 tok/s` | **`4.4 tok/s`** | **`3.7× faster`** |
| **Avg End-to-End CPU Latency** | `79.73 s` (`79,726.4 ms`) | **`15.54 s`** (`15,544.5 ms`) | **`5.1× faster`** |
| **Avg Completion Length** | `72.5 tokens` | **`18.4 tokens`** | **`3.9× leaner`** |
| **Loaded Peak RAM (`/api/ps`)** | `520.2 MB` | **`626.8 MB`** (`Q4_K_M`) | Fits `<1 GB` RAM |

> Reproducible JSON artifacts: [`results_search_gpu.json`](results_search_gpu.json) · [`results_verify_gpu.json`](results_verify_gpu.json) · [`results_commerce_gpu.json`](results_commerce_gpu.json) · [`results_gpu_telemetry_4b_14b_24b.json`](results_gpu_telemetry_4b_14b_24b.json) · [`results_search_cpu_50.json`](results_search_cpu_50.json)

### 3. Full 6-Model Held-Out Evaluation Suite (`430` Total Cases, `50/50` Ground-Truth Verified on All Tasks)

| Model | Dataset File | Cases | Observed Eval Metrics |
| :--- | :--- | :--- | :--- |
| **`Store-1-Search` (0.8B)** | [`datasets/store_1_search_eval_90.jsonl`](datasets/store_1_search_eval_90.jsonl) | `90` | **T4 GPU (`n=90`)**: `100.0%` JSON schema, `87.8%` acc, `180.3 tok/s`; Val loss `~0.1889` (`ckpt-40`) |
| **`Neural-1-Verify` (1.5B)** | [`datasets/neural_1_verify_eval_50.jsonl`](datasets/neural_1_verify_eval_50.jsonl) | `50` | **T4 GPU (`n=50`)**: `100.0%` schema, `70.0%` acc vs `58.0%`/`46.0%` base (`163.9 tok/s`) |
| **`Insight-1-ERP` (4B)** | [`datasets/insight_1_erp_eval_50.jsonl`](datasets/insight_1_erp_eval_50.jsonl) | `50` | Multi-modality EN/BN/JSON/SQL (`50/50` scorer verified); Val loss `0.04627`; `2.48×` T4 speedup |
| **`Commerce-1-Order` (8B)** | [`datasets/commerce_1_order_eval_100.jsonl`](datasets/commerce_1_order_eval_100.jsonl) | `100` | **T4 GPU (`n=50`)**: `100.0%` `<tool_call>` acc (`+24 pp` vs raw), `188.5 MB` less VRAM; Val `0.1258` |
| **`Kanban-1-Planner` (14B)** | [`datasets/kanban_1_planner_eval_80.jsonl`](datasets/kanban_1_planner_eval_80.jsonl) | `80` | **2× T4 unseen probe**: **`100%`** Export v1 pass vs Base fail; Val loss `0.17946` (`ckpt-30`); `261.7 MB` saved |
| **`Store-1-Publisher` (24B)** | [`datasets/store_1_publisher_eval_60.jsonl`](datasets/store_1_publisher_eval_60.jsonl) | `60` | Val loss `4.5429` → **`3.1287`** (`Step 36`, `FSDP2`); zero-placeholder compliance check |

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
