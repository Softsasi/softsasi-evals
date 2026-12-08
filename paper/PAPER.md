# Softsasi Enterprise AI Suite (v3): Purpose-Sized Open-Weight LLMs (0.8B to 24B) for English, Bangla, and Romanized Banglish Software Systems

**Author:** [MD. Shakil Anower Samrat](https://orcid.org/0009-0009-1843-9357) — [Softsasi NextGen Research](https://research.softsasi.com) ([Softsasi](https://www.softsasi.com))  
**Version:** `v3` (December 8, 2026 — Empirical Tesla T4 GPU Release)  
**Concept DOI (All Versions):** [10.5281/zenodo.24757015](https://doi.org/10.5281/zenodo.24757015)  
**PDF:** [`Softsasi_Enterprise_AI_Suite_Technical_Report.pdf`](Softsasi_Enterprise_AI_Suite_Technical_Report.pdf)

## Verified Tesla T4 GPU Results (`Stock Raw` vs. `Stock Fair Baseline` vs. `Softsasi Fine-Tune`)

| Task (Cases) | Model (`mode`) | Valid Schema % | Task Acc % | Speed (`tok/s`) | Avg Latency | Avg Tokens |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Search (`0.8B`, T4) | `qwen3.5:0.8b` (raw) | **0.0%** | **0.0%** | `104.1` | `6.89s` | `512.0` |
| Search (`0.8B`, T4) | `qwen3.5:0.8b` (fair) | **0.0%** | **0.0%** | `112.7` | `1.11s` | `99.5` |
| Search (`0.8B`, T4) | `softsasi/store-1-search` (softsasi) | **100.0%** | **87.8%** | `180.3` | `1.02s` | `16.4` |
| Verify (`1.5B`, T4) | `qwen2.5:1.5b` (raw) | **100.0%** | **58.0%** | `7.9` | `1.68s` | `4.2` |
| Verify (`1.5B`, T4) | `qwen2.5:1.5b` (fair) | **100.0%** | **46.0%** | `155.0` | `0.07s` | `4.4` |
| Verify (`1.5B`, T4) | `Softsasi/neural-1-verify` (softsasi) | **100.0%** | **70.0%** | `163.9` | `0.09s` | `4.1` |
| Commerce (`8B`, T4) | `qwen3:8b` (raw) | **76.0%** | **76.0%** | `22.0` | `21.85s` | `449.3` |
| Commerce (`8B`, T4) | `qwen3:8b` (fair) | **100.0%** | **100.0%** | `21.8` | `7.65s` | `159.5` |
| Commerce (`8B`, T4) | `Softsasi/commerce-1-order` (softsasi) | **100.0%** | **100.0%** | `22.1` | `9.64s` | `195.6` |

Also includes T4 latency/VRAM telemetry on `4B Insight-1-ERP` (`5.14s` vs `12.75s` raw, `2.48x` faster), `14B Kanban-1-Planner` (`8,947.8 MB` vs `9,209.5 MB` + `2x T4` Export v1 probe `100%`), and `24B` `mistral-small:24b` `raw` (`15/15` `100%` at `4.4 tok/s`).
