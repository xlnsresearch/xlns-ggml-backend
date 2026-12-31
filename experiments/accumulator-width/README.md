# Accumulator width

How many fraction bits does the running sum need when everything else in the
model is xlns16? sum32 answers "23 is enough", but a 32-bit LNS adder is
expensive in hardware. xlnscpp also ships xlns32 with F = 9, 11, 13 and 15
(18 to 24 bits in total), so this experiment uses those as the accumulator.

Results: [results/REPORT.md](results/REPORT.md)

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
- **RMS norm alone.** One extra run per table keeps F = 7 everywhere and only
  gives RMS norm the F = 23 accumulator.
- **Reference.** F32 arithmetic on the same Q4_K_M weights, dequantized to an
  F32 GGUF, so stock llama.cpp's own activation rounding is not in it.
- **Prompts and metrics** come from op-sensitivity (`logit-probe.cpp`,
  `prompts.txt`): 7 short passages, every position scored. This is a small
  sample, so perplexity differences of a few tenths of a percent mean little.

## Checks made on every run

- F = 7 and F = 23 with the stock table must give exactly the logits of
  `build-lns-base` and `build-lns-sum32`.
- Every width and table must produce a different library, so a build that
  silently failed cannot be measured twice.
- For each F, CPU and GPU must agree on 4 million random additions
  (`adder-check.cu`).

## Files

| File | Role |
|---|---|
| `run.sh` | Everything: builds the trees, downloads the models, runs, writes the report, removes the temporary files. |
| `run.py` | Builds the backend per table and the accumulator per F, runs the checks and the 14 configurations per model; resumable. |
| `round-table.py` | Writes the round-to-nearest conversion table. |
| `adder-check.cu` | CPU against GPU, and adder error, for one F. |
| `report.py` | `results/` to `results/REPORT.md` and its figure. |

## How to run

```bash
experiments/accumulator-width/run.sh                 # build, download, run, report
SKIP_SETUP=1 experiments/accumulator-width/run.sh    # trees already built
```

It needs an NVIDIA GPU. Finished runs are kept if it is stopped, and the next
`run.sh` continues from there. `KEEP_WORK=1` keeps `build/exp-acc`.
`KERNEL_JOBS` (default 3) limits how many CUDA kernels compile at once.

## Findings

With the rounded conversion table, against F32 on the same weights:

| accumulator | SmolLM2 KL | SmolLM2 perplexity | Qwen KL | Qwen perplexity |
|---|---|---|---|---|
| F = 7 (16 bits) | 0.1759 | +23.6% | 0.3040 | +35.6% |
| F = 9 (18 bits) | 0.0135 | +3.6% | 0.0758 | +4.3% |
| F = 11 (20 bits) | 0.0020 | +1.2% | 0.0051 | +0.5% |
| F = 13 (22 bits) | 0.0014 | +0.75% | 0.0024 | +0.4% |
| F = 15 (24 bits) | 0.0014 | +0.4% | 0.0027 | +0.35% |
| F = 23 (32 bits) | 0.0014 | +0.4% | 0.0027 | +0.3% |

1. 22 bits are enough on these two models. From F = 13 on, the KL hardly
   changes, and what is left comes from the xlns16 values around the sum.
2. At F = 13 the KL is 39 times (SmolLM2) and 12 times (Qwen) smaller than the
   KL of Q4_K_M quantization itself.
3. The conversion has to be fixed too. With the truncating table the
   perplexity stays about 4% (SmolLM2) and 11 to 12% (Qwen) above F32 from
   F = 11 up, whatever the accumulator.
4. Widening RMS norm alone removes about half of the KL of the 16-bit
   accumulator (53% and 49%).

Two small models and about 450 positions each, so this says nothing yet about
longer contexts or larger hidden sizes, where the sums are longer.
