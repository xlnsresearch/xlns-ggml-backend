# Accumulator width

How many fraction bits does the running sum need when everything else in the
model is xlns16? sum32 answers "23 is enough", but a 32-bit LNS adder is
expensive in hardware. xlnscpp also ships xlns32 with F = 9, 11, 13 and 15
(18 to 24 bits in total), so this experiment uses those as the accumulator.

Results: [results/REPORT.md](results/REPORT.md)

![The steps of one reduction and the bit fields of the running sum](results/figures/overview.svg)

## Method

- **What changes.** Only the accumulator of the reductions: the mat-mul dot
  products, the softmax sum and the RMS-norm sum of squares. Terms are widened
  exactly from F = 7, added with `xlns32d_add` at the chosen F, and rounded
  back to xlns16 once at the end. Weights, activations, products and all other
  additions stay xlns16. F = 7 is the `base` mode and F = 23 is `sum32`.
- **Two conversion tables.** The float to xlns16 table in xlnscpp truncates,
  which shrinks values a little on every conversion. Each width is run with
  that table and with one rounded to nearest (`round-table.py`), because the
  truncation error hides the effect of the accumulator. The submodule itself
  is not changed.
- **Two adders.** The wider adders of xlnscpp interpolate in tables. To
  separate the width from the adder, F = 9, 11 and 13 are also run with one
  that rounds every sum to nearest (`nearest-add.h`).
- **One sum at a time.** Everything stays at F = 7 and only mat-mul, softmax
  or RMS norm gets the F = 23 accumulator.
- **Sums on their own.** The backend's mat-mul adds 16 to 65536 random terms,
  all positive or with mixed signs, at every width and with both adders.
- **WikiText-2.** 24 windows of 512 tokens spread evenly over the test set,
  12288 positions per model, every position scored. The intervals in the
  report come from resampling the windows. The perplexities are not full
  WikiText-2 scores; only the change from F32 on the same windows matters.
  Part of the runs also store the KL by position and its distribution.
- **bfloat16 baseline.** The same kernels with bfloat16 values and a float
  accumulator of F = 7, 11, 13 or 23 fraction bits (`float-kernels.cu`).
  Products are exact when they enter the sum, as they are in LNS.
- **Reference.** F32 arithmetic on the same Q4_K_M weights, so stock
  llama.cpp's own activation rounding is not in it. For WikiText-2 it is the
  same kernels with F32 values, which avoids a dequantized GGUF.
- **Short prompts.** The 7 passages and `logit-probe.cpp` of op-sensitivity,
  about 450 positions per model, against stock llama.cpp on a dequantized F32
  GGUF. They cover more configurations but are a small sample.
- **Length rule.** `length-rule.cpp` sums random positive terms with ideal
  adders to show how the loss depends on K and F.

## Checks made on every run

- F = 7 and F = 23 with the stock table must give exactly the logits of
  `build-lns-base` and `build-lns-sum32`.
- Every width and table must produce a different library, so a build that
  silently failed cannot be measured twice.
- For each F, CPU and GPU must agree on 4 million random additions, and the
  nearest adder must be within 0.51 units in the last place of the exact sum,
  also at the ends of the range (`adder-check.cu`).
- The F32 kernels must match stock llama.cpp on the CPU (KL under 1e-4; it is
  below 1e-6 on both models).
- The float rounding used by the bfloat16 runs is checked on 2 million values.

## Files

| File | Role |
|---|---|
| `run.sh` | Everything: builds the trees, downloads the models, runs, writes the report, removes the temporary files. |
| `run.py` | Builds the backend per table and the accumulator per F, runs the checks, the sums, the 14 short-prompt and the 18 WikiText-2 configurations per model; resumable. |
| `round-table.py` | Writes the round-to-nearest conversion table. |
| `float-kernels.cu`, `float-round.h` | F32 and bfloat16 arithmetic for the backend's kernels. |
| `nearest-add.h` | LNS adder that rounds every sum to nearest. |
| `window-probe.cpp` | Scores windows of a text against saved F32 logits, also by position. |
| `length-rule.cpp` | Simulates sums of 16 to 65536 positive terms. |
| `adder-check.cu` | CPU against GPU, adder error and drift, for one F. |
| `report.py` | `results/` to `results/REPORT.md` and its figures. |
| `figures.py` | Draws the figures as SVG and, with Chrome, as PDF. |
| `results/figures/paper/` | The figures as vector PDF without titles, for `\textwidth` and (`-column`) `\columnwidth`. |

## How to run

```bash
experiments/accumulator-width/run.sh                 # build, download, run, report
SKIP_SETUP=1 experiments/accumulator-width/run.sh    # trees already built
```

It needs an NVIDIA GPU. A first run takes about two and a half hours on an RTX
2050, most of it Qwen on WikiText-2, and up to 2 GB of temporary disk. Finished
runs are kept if it is stopped, and the next `run.sh` continues from there.
`KEEP_WORK=1` keeps `build/exp-acc`. `KERNEL_JOBS` (default 3) limits how many
CUDA kernels compile at once. The PDFs need Google Chrome; `PAPER_PDF=0` skips
them.

## Findings

WikiText-2, rounded conversion table, against F32 on the same weights.
Brackets are 95% intervals.

| values and accumulator | SmolLM2 KL | SmolLM2 perplexity | Qwen KL | Qwen perplexity |
|---|---|---|---|---|
| xlns16, F = 7 (16 bits) | 0.1595 | +18.9% [17.7, 20.2] | 0.3106 | +35.9% [33.0, 38.9] |
| xlns16, F = 9 (18 bits) | 0.0131 | +1.6% [1.2, 2.0] | 0.0506 | +5.2% [4.5, 6.1] |
| xlns16, F = 11 (20 bits) | 0.0018 | +0.27% [0.18, 0.38] | 0.0075 | +0.77% [0.48, 1.08] |
| xlns16, F = 13 (22 bits) | 0.0011 | +0.14% [0.05, 0.23] | 0.0051 | +0.51% [0.25, 0.76] |
| xlns16, exact adder, F = 9 (18 bits) | 0.0098 | +1.2% [0.9, 1.5] | 0.0261 | +2.0% [1.4, 2.6] |
| xlns16, exact adder, F = 11 (20 bits) | 0.0016 | +0.18% [0.11, 0.27] | 0.0059 | +0.54% [0.26, 0.82] |
| xlns16, exact adder, F = 13 (22 bits) | 0.0011 | +0.19% [0.11, 0.26] | 0.0050 | +0.52% [0.31, 0.72] |
| xlns16, F = 23 (32 bits) | 0.0010 | +0.06% [-0.02, 0.15] | 0.0052 | +0.45% [0.22, 0.68] |
| bfloat16, F = 7 (16 bits) | 0.1763 | +20.4% [19.0, 21.9] | 0.3159 | +37.0% [34.3, 39.7] |
| bfloat16, F = 11 (20 bits) | 0.0018 | +0.05% [-0.09, 0.19] | 0.0039 | +0.24% [0.03, 0.45] |
| bfloat16, F = 13 (22 bits) | 0.0013 | +0.11% [0.00, 0.23] | 0.0031 | +0.20% [0.02, 0.39] |
| bfloat16, F = 23 (32 bits) | 0.0013 | +0.11% [-0.00, 0.21] | 0.0032 | +0.44% [0.26, 0.62] |

![Perplexity above F32 with 95% intervals against accumulator width](results/figures/perplexity-by-width.svg)

1. With the adder of xlnscpp, 22 bits are enough on these two models. It is the
   narrowest width tested whose perplexity interval stays below 1% on both.
   Against 32 bits its KL is 6% higher on SmolLM2 and not measurably different
   on Qwen.
2. A better adder saves 2 bits by that measure. With exact rounding, 20 bits
   already stay below 1% on both, although the KL is still a little above that
   of 32 bits. With the adder of xlnscpp 20 bits just miss it on Qwen (the
   interval ends at 1.08%). At 22 bits the two adders give the same result.
3. The reason is a drift in the wider adders of xlnscpp. Their errors for
   same-sign and opposite-sign additions do not cancel once the sum is much
   larger than the term, so a long mixed-sign sum moves away slowly. At 4096
   terms the 18-bit sum is off by 7.8%, no better than 16 bits (7.1%), against
   1.75% with exact rounding.

![Relative error of mixed-sign sums against length for the two adders](results/figures/adder-bias.svg)

4. The narrow sum is the problem, not LNS. bfloat16 with a 16-bit sum loses
   about as much as xlns16, and with 20 bits it is below 1% too (18 bits was
   not run for bfloat16). With a wide sum neither format wins on both models:
   the KL of xlns16 is lower on SmolLM2 and about 1.6 times higher on Qwen.
5. The length rule explains the loss of positive sums. It depends only on
   K / K_s with K_s = 2^(F+1) / ln 2, and the backend follows it to within 3.5
   points. The longest sum in these models has 4864 terms. All positive, it
   would lose about 60% at F = 7 and under 0.5% at F = 13.
6. Mat-mul and RMS norm both need the wide sum. Widening only mat-mul removes
   61% (SmolLM2) and 66% (Qwen) of the KL, only RMS norm 52% and 51%. Either
   one alone leaves the perplexity 7% to 17% above F32. Widening only softmax
   does not help.

![KL when only one kind of reduction gets a wide accumulator](results/figures/which-sum.svg)

7. The conversion has to be fixed too. With the truncating table a 22-bit sum
   still leaves the perplexity 4.6% (SmolLM2) and 3.8% (Qwen) above F32.
8. Qwen's error at 22 bits grows 2.8 times from tokens 32-127 to 384-511 of the
   512-token window. The exact adder shows the same growth and SmolLM2 shows
   none. The cause was not tested.
9. The adder tables of xlnscpp take 33 Kbit at 22 bits and 479 Kbit at 32. This
   is only a proxy for the hardware cost.

Two small models and windows of 512 tokens. Larger hidden sizes have longer
sums, and the length rule says they may need more bits.
