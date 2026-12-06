# Looped Qwen4-35B-A3B: Experimental Notes on 4-Parameter Loop-2 Pullback (`B2+`)

- **Date**: 2026-12-06
- **License**: [MIT](LICENSE) (Strata-derived patch retains original MIT notice: `Copyright (c) 2026 Niko1221 and the Strata contributors`)

## Upstream Projects & Credits

> **Disclaimer**: This repository is an **independent experimental report** and is **not an official project** affiliated with or endorsed by Qwen, Unsloth, `Looped-Qwen4-35B-A3B`, or Strata.

- **Base model**: [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (quantized GGUF: [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF), `UD-Q4_K_M`)
- **Loop adapter**: [sliderforthewin/Looped-Qwen4-35B-A3B](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B) — `ckpt_best_alesha_v3.safetensors` (revision `7b08957d6bf36562a825e3c248285c37f6c361b6`)
- **Inference engine**: [Niko1221/Strata](https://github.com/Niko1221/Strata) — v`0.1.74`, upstream commit `4b13772d7b0a` (MIT License, `Copyright (c) 2026 Niko1221 and the Strata contributors`; patch built on local research branch `exp/adaptive-loop`, base `b8967f61e7260f4418e4b1678411fc547c271cbe`)

---

**Summary**: **Qwen4-35B-A3B** uses a `L0–L11 Prelude → L12–L27 Core ×T → L28– Coda` looped architecture with 4 HyperConnection residual streams ($T=3$ default). **`B2+`** (`E_stream_t2`) runs fixed 2 passes and applies a 4-scalar linear interpolation/damping $R_{\text{out}}[s] = (1 + c_s)h_2[s] - c_s h_1[s]$ ($c_s < 0$) once at Coda entry, maintaining accuracy on par with fixed `T3` while reducing total wall-clock time by ~31% (AIME 2025: -32.5%).

**Measurement conditions**: `batch = 1` sequential single-query execution on a single RTX 5090 (32 GB); base model `unsloth/Qwen4-35B-A3B-GGUF` (`UD-Q4_K_M`, Strata `0.1.74` Q4 build); loop adapter `sliderforthewin/Looped-Qwen4-35B-A3B` (`ckpt_best_alesha_v3.safetensors`, rev `7b08957`, converted to Strata `gated_workspace_v4`, `T = 3`, `cd_omega = 0.0`); `MTP OFF`, `Vision OFF`, `QLoRA OFF`, Greedy (`temperature = 0.0, top_k = 1`); wall-clock = prefill + decode total; `solvable = 201` denotes the subset of the 210 queries solved by at least one of `B1`, `B2`, or `B3` (excluding 9 queries missed by all three).

---

## 1. Key Observation: Negative Cosine Similarity Between Pass-2 and Pass-3 Updates

Let $h_0$ denote the Prelude-exit state (L11) and $h_1, h_2, h_3$ denote the 4-stream HyperConnection residual states ($s \in \{0, 1, 2, 3\}$) after Core pass 1, pass 2, and pass 3, respectively. Inspecting $\Delta_2 = h_2 - h_1$ and $\Delta_3 = h_3 - h_2$ across 17,077 tokens (32 document records from 27 general EN/JA prompts, prefill + decode):

- **Cosine similarity $\cos(\Delta_3, \Delta_2)$**: negative across the distribution — median **`-0.352`**, mean **`-0.380`**.
- **Forward linear extrapolation** ($h_2 + \Delta_2$) increased the error relative to the observed 3rd-pass state $h_3$ on **`99.76%`** of general test tokens (`99.94%` on AIME tokens; median relative update error $E_{\text{update}} = 1.927$ vs. $1.000$ for plain $h_2$ skip).

![Phase 2 Extrapolation Error](plots/phase2_extrapolation_e_update.png)

---

## 2. Method: `B2+` (`E_stream_t2`: Fixed `T2` + 4-Parameter Coda-Entry Pullback)

Ordinary least-squares fitting ($\min_{c_s} \sum \|h_2[s] + c_s (h_2[s] - h_1[s]) - h_3[s]\|_2^2$) yields 4 negative per-stream pullback coefficients applied once at Coda entry (L28 input) under fixed 2-pass execution (`--loop-passes 2`):

$$R_{\text{out}}[s] = h_2[s] + c_s \cdot (h_2[s] - h_1[s]) = (1 + c_s) h_2[s] - c_s h_1[s], \quad s \in \{0, 1, 2, 3\}$$

$$c = [-0.380894,\ -0.435584,\ -0.400372,\ -0.216942]$$

- **Data separation (no evaluation leakage)**: The 4 coefficients $c$ were fit exclusively on the **train split (`6,754` tokens)** of the Phase 1/2 general corpus (document-level split of 27 general EN/JA explanation, history, tech, medical, story, code, and textbook-math prompts; `32` records / `17,077` tokens total). The fit set contains **zero AIME 2025 problems** and **zero queries from the 180-query evaluation suite**.
- **Execution properties**: Fixed 2-pass Core execution without token-level loop skipping; the 4-parameter pullback is applied once at Coda entry with no runtime router.
- **Patch & provenance**: See [b2plus_e_stream_t2.patch](b2plus_e_stream_t2.patch) (`E_stream_t2`, dedicated in-place CUDA kernel with pass-count/stream-count/finite-coefficient guards and one-time warning on guard skip). Generated on experimental branch `exp/adaptive-loop` against base commit `b8967f61e7260f4418e4b1678411fc547c271cbe` (`git apply --check` verified).

---

## 3. Measured Results

![B2+ vs Fixed Loop Passes Summary](plots/x_summary_b2plus.png)

### AIME 2025 (30 Problems, `max_new = 28672`)

| Config | Accuracy | Total Wall-Clock | vs. `B3` Time | Mean Tokens | Mean / Median Decode |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `B1` (`T1` fixed) | 23/30 (76.67%) | 787.9 s | -49.5% | 7,901.1 | 294.4 / 292.3 tok/s |
| `B2` (`T2` fixed) | 25/30 (83.33%) | 1,046.3 s | -32.9% | 7,020.1 | 197.0 / 196.2 tok/s |
| **`B2+` (`T2` + `E_stream_t2`)** | **28/30 (93.33%)** | **1,052.8 s** | **-32.5%** | **6,999.0** | **194.8 / 193.2 tok/s** |
| `B3` (`T3` fixed) | 28/30 (93.33%) | 1,560.1 s | 0.0% | 8,144.7 | 154.3 / 152.6 tok/s |

### Full Evaluation Suite (210 Problems: AIME 2025 + 6 Domains, `max_new = 6144` for non-AIME)

| Config | Accuracy | Total Wall-Clock | vs. `B3` Time | Mean Tokens | Mean / Median Decode |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `B1` (`T1` fixed) | 185/210 (88.10%) | 1,418.1 s | -48.8% | 1,975.7 | 280.1 / 282.1 tok/s |
| `B2` (`T2` fixed) | 184/210 (87.62%) | 2,002.5 s | -27.8% | 1,851.2 | 187.7 / 188.3 tok/s |
| **`B2+` (`T2` + `E_stream_t2`)** | **191/210 (90.95%)** | **1,916.6 s** | **-30.9%** | **1,786.5** | **189.5 / 189.1 tok/s** |
| `B3` (`T3` fixed) | 188/210 (89.52%) | 2,772.1 s | 0.0% | 1,995.7 | 146.1 / 145.6 tok/s |

### Paired Statistical Tests (Exact Two-Sided McNemar) & Per-Domain Notes

- **All 210 — `B2+` vs. `B3` (`191 vs. 188`)**: discordant `(11 vs. 8)`, **`p = 0.6476`** (not statistically significant; accuracy is on par with `B3`).
- **All 210 — `B2+` vs. `B2` (`191 vs. 184`)**: discordant `(13 vs. 6)`, **`p = 0.1671`** (not significant at $\alpha = 0.05$).
- **AIME 2025 (30) — `B2+` vs. `B2` (`28 vs. 25`)**: discordant `(4 vs. 1)`, **`p = 0.3750`** (`B2+` vs. `B3`: `28 vs. 28`, discordant `1 vs. 1`, `p = 1.0000`; `B2+` vs. `B1`: `28 vs. 23`, discordant `5 vs. 0`, `p = 0.0625`).
- **Per-domain trade-offs**: On `code_easy` (30 unit-tested Python problems), fixed `T2`/`T3` dropped from `26/30` (`B1`) to `21/30`, whereas `B2+` recovered to `25/30`. On `qa_easy` (`39/40` vs. `40/40`) and `math_hard` (`33/35` vs. `34/35`), `B2+` solved 1 fewer query than `B3`.

---

## 4. Negative & Null Results

1. **Forward Linear Extrapolation (Rejected)**: Increased error relative to observed $h_3$ on `99.76%` of general test tokens due to negative $\cos(\Delta_3, \Delta_2)$.
2. **Token-Level Adaptive Loop Skipping (No-Go on Recurrent Cache)**: Skipping loops per token desynchronizes GDN recurrent state across passes and breaks static CUDA Graph capture.
3. **H5 Shallow-Layer Query-Level Routing (`T1 / T2 / T3`, No-Go / Pivot)**:
   - A linear probe on Prelude-exit (L11) Stream 1 mean features achieved `AUROC = 0.8345` for predicting `T1`-sufficiency (5-fold Stratified CV on `201` solvable queries, with $\lambda$ selected on out-of-fold predictions of the same 5 folds), exceeding prompt length (`0.7395`) by `+0.095` but exceeding a `BoW TF-IDF` negative control (`0.8128`) by only **`+0.0216`** (below the pre-registered `+0.05` Go threshold).
   - At matched average loop depth ($\bar{T} = 1.20$, `frac_t1 = 90.0%`), the **prompt-length control (`95.02%`) outperformed the Stream 1 probe (`93.53%`)** (paired bootstrap 95% CI `[-4.48, +1.49] pp`), largely because sending short/medium `code_easy` prompts to `T1` avoided `T3` degradation.
   - Because the loop-required minority class is small (`n = 16` out of `201`), thresholded operating points such as `q = 0.15` carry substantial finite-sample uncertainty and post-hoc selection bias.
   - On the 201 solvable queries, router-free **`B2+` fixed** (`94.53%`, `1,557.0 s`) outperformed the highest-accuracy operating point of the compared `T1 / T3` probe curve (`q = 0.15`: `94.03%`, `1,574.7 s` offline estimate excluding router inference time) on both accuracy and wall-clock time (see [plots/h5_query_pareto.png](plots/h5_query_pareto.png) and [plots/h5_query_auroc.png](plots/h5_query_auroc.png)). All H5 routing times are offline simulation sums of per-query measured runs and exclude router inference overhead.

---

## 5. Reproducibility & Limitations

- **Model & Adapter**: Base `unsloth/Qwen4-35B-A3B-GGUF` (`UD-Q4_K_M`, Strata `0.1.74` Q4); Loop Adapter `sliderforthewin/Looped-Qwen4-35B-A3B` (`ckpt_best_alesha_v3.safetensors`, rev `7b08957d6bf36562a825e3c248285c37f6c361b6`, `gated_workspace_v4`, `t_max = 3`, `cd_omega = 0.0`).
- **Engine & Env**: Experimental Strata `0.1.74` Q4 branch `exp/adaptive-loop`, base commit `b8967f61e7260f4418e4b1678411fc547c271cbe` + [b2plus_e_stream_t2.patch](b2plus_e_stream_t2.patch); `STRATA_ADAPT_INTERVENE=E_stream_t2:-0.380894,-0.435584,-0.400372,-0.216942`, `STRATA_ADAPT_INTERVENE_PHASE=both`.
- **Limitations**:
  - Single model (`Qwen4-35B-A3B`), single quantization (Strata Q4), single GPU (RTX 5090), and single greedy run per query (no multi-seed variance).
  - The 180 non-AIME queries are custom-constructed and domain-imbalanced; accuracy differences across arms are not statistically significant under exact McNemar tests (`p = 0.6476` for `B2+` vs. `B3`).
  - No ablation of individual stream coefficients ($c_0 \dots c_3$) or uniform scalar pullback (`E1_scalar`) has been run end-to-end on the 210-query suite.
  - Perplexity, `MTP ON`, non-greedy sampling, and Japanese / long-context workloads have not yet been verified with `E_stream_t2`.
  - The included kernel patch (`b2plus_e_stream_t2.patch`) targets our local experimental branch (`exp/adaptive-loop`, base `b8967f61e7260f4418e4b1678411fc547c271cbe`) derived from [Niko1221/Strata](https://github.com/Niko1221/Strata) (`v0.1.74` / `4b13772d7b0a`), so applying it directly to upstream `main` may require minor adaptation.

---

## 6. Files in This Bundle

- `README.md` — This summary note.
- `LICENSE` — MIT License.
- `REPORT_H5_QUERY.md` — Full Japanese report of the H5 query-level routing study and `B2+` (`E_stream_t2`) evaluation.
- `results_h5_query.json` — Complete CV, negative-control, Pareto, per-domain `B2+`, McNemar exact test, and unified arm summary metrics.
- `manifest_h5_query.json` — Sanitized experiment metadata (including list of excluded raw inputs).
- `queries.json` — 180 custom evaluation prompts + ID/source references for AIME 2025 (full AIME 2025 problem text omitted for MAA copyright).
- `b2plus_e_stream_t2.patch` — Minimal LF CUDA kernel patch implementing `E_stream_t2`.
- `plots/x_summary_b2plus.png` — Two-panel AIME 2025 & 210-problem summary chart.
- `plots/phase2_extrapolation_e_update.png` — Phase 2 extrapolation error distribution.
- `plots/h5_query_pareto.png` — Accuracy vs. wall-clock Pareto frontier (`B1 / B2 / B2+ / B3` & offline routing curves).
- `plots/h5_query_auroc.png` — H5 probe AUROC vs. negative controls and residual streams.
