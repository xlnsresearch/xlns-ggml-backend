# Accumulator width: how many fraction bits does the LNS running sum need?

Every value, product and other operation is xlns16 (F = 7). Only the running sum inside each reduction (mat-mul dot products, the softmax sum, the RMS-norm sum of squares) uses F fraction bits, so its width is F + 9 bits. F = 7 is the `base` mode, F = 23 is `sum32`.

## WikiText-2

24 windows of 512 tokens spread evenly over the test set, 12288 positions per model, every position scored. Brackets are 95% intervals from resampling the windows. Perplexity is the change from F32 on the same windows.

![KL by accumulator width on WikiText-2](figures/wikitext-kl.svg)

### SmolLM2-135M (F32 perplexity 21.57)

| values and accumulator | KL | top-1 | perplexity change |
|---|---|---|---|
| xlns16, LNS sum F = 7 (16 bits) | 0.15947 [0.15540, 0.16354] | 74.6% | +18.88% [+17.66, +20.17] |
| xlns16, LNS sum F = 9 (18 bits) | 0.01307 [0.01259, 0.01360] | 92.3% | +1.55% [+1.18, +1.95] |
| xlns16, LNS sum F = 11 (20 bits) | 0.00178 [0.00172, 0.00183] | 96.6% | +0.27% [+0.18, +0.38] |
| xlns16, LNS sum F = 13 (22 bits) | 0.00110 [0.00106, 0.00113] | 97.2% | +0.14% [+0.05, +0.23] |
| xlns16, LNS sum F = 15 (24 bits) | 0.00104 [0.00101, 0.00106] | 97.3% | +0.19% [+0.13, +0.26] |
| xlns16, LNS sum F = 23 (32 bits) | 0.00104 [0.00101, 0.00107] | 97.3% | +0.06% [-0.02, +0.15] |
| xlns16 truncated, LNS sum F = 7 (16 bits) | 0.23234 [0.22510, 0.23929] | 70.1% | +27.94% [+26.29, +29.63] |
| xlns16 truncated, LNS sum F = 13 (22 bits) | 0.04212 [0.04093, 0.04328] | 88.4% | +4.55% [+4.03, +5.08] |
| bfloat16, float sum F = 7 (16 bits) | 0.17634 [0.17153, 0.18114] | 72.9% | +20.42% [+19.03, +21.89] |
| bfloat16, float sum F = 11 (20 bits) | 0.00176 [0.00171, 0.00180] | 96.7% | +0.05% [-0.09, +0.19] |
| bfloat16, float sum F = 13 (22 bits) | 0.00131 [0.00128, 0.00134] | 96.9% | +0.11% [+0.00, +0.23] |
| bfloat16, float sum F = 23 (32 bits) | 0.00129 [0.00125, 0.00132] | 96.9% | +0.11% [-0.00, +0.21] |

### Qwen2.5-0.5B (F32 perplexity 18.78)

| values and accumulator | KL | top-1 | perplexity change |
|---|---|---|---|
| xlns16, LNS sum F = 7 (16 bits) | 0.31060 [0.29841, 0.32402] | 68.4% | +35.95% [+33.00, +38.86] |
| xlns16, LNS sum F = 9 (18 bits) | 0.05057 [0.04783, 0.05318] | 87.8% | +5.24% [+4.45, +6.12] |
| xlns16, LNS sum F = 11 (20 bits) | 0.00753 [0.00685, 0.00828] | 94.8% | +0.77% [+0.48, +1.08] |
| xlns16, LNS sum F = 13 (22 bits) | 0.00510 [0.00448, 0.00576] | 96.1% | +0.51% [+0.25, +0.76] |
| xlns16, LNS sum F = 15 (24 bits) | 0.00491 [0.00422, 0.00573] | 96.0% | +0.56% [+0.36, +0.77] |
| xlns16, LNS sum F = 23 (32 bits) | 0.00523 [0.00453, 0.00599] | 96.0% | +0.45% [+0.22, +0.68] |
| xlns16 truncated, LNS sum F = 7 (16 bits) | 0.35620 [0.34096, 0.37372] | 66.5% | +40.80% [+37.32, +45.16] |
| xlns16 truncated, LNS sum F = 13 (22 bits) | 0.04148 [0.03997, 0.04315] | 91.5% | +3.80% [+3.17, +4.45] |
| bfloat16, float sum F = 7 (16 bits) | 0.31589 [0.30307, 0.33024] | 67.8% | +37.02% [+34.33, +39.68] |
| bfloat16, float sum F = 11 (20 bits) | 0.00386 [0.00354, 0.00422] | 96.4% | +0.24% [+0.03, +0.45] |
| bfloat16, float sum F = 13 (22 bits) | 0.00309 [0.00279, 0.00338] | 96.7% | +0.20% [+0.02, +0.39] |
| bfloat16, float sum F = 23 (32 bits) | 0.00315 [0.00285, 0.00349] | 96.4% | +0.44% [+0.26, +0.62] |

Paired differences in KL on the same windows (positive means the first is worse):

| | SmolLM2-135M | Qwen2.5-0.5B |
|---|---|---|
| LNS F = 11 - LNS F = 23 | +0.00074 [+0.00069, +0.00079] | +0.00230 [+0.00187, +0.00271] |
| LNS F = 13 - LNS F = 23 | +0.00006 [+0.00003, +0.00008] | -0.00013 [-0.00047, +0.00017] |
| LNS F = 7 - bfloat16 F = 7 | -0.01687 [-0.02004, -0.01362] | -0.00529 [-0.01492, +0.00454] |
| LNS F = 13 - bfloat16 F = 13 | -0.00022 [-0.00025, -0.00019] | +0.00201 [+0.00135, +0.00271] |
| LNS F = 13 - bfloat16 F = 23 | -0.00019 [-0.00023, -0.00015] | +0.00195 [+0.00128, +0.00262] |

## Length rule

Once the sum of K positive terms is more than 2^(F+1)/ln 2 times a new term, that term rounds away. Call that length K_s. Bias of a simulated sum of |N(0,1)| x |N(0,1)|, with an adder that rounds to nearest, in percent of the exact sum. The measured column is the xlns16 backend, from dot-product-scaling.

| K | measured F = 7 | LNS F = 7 | LNS F = 9 | LNS F = 11 | LNS F = 13 | LNS F = 15 | float F = 7 | float F = 13 |
|---|---|---|---|---|---|---|---|---|
| 16 | -0.01 | -0.04 | 0.00 | -0.00 | -0.00 | 0.00 | -0.01 | 0.00 |
| 32 | -0.08 | -0.10 | -0.01 | -0.00 | 0.00 | -0.00 | -0.09 | 0.00 |
| 64 | -0.30 | -0.26 | -0.04 | -0.01 | -0.00 | -0.00 | -0.37 | -0.00 |
| 128 | -0.96 | -0.88 | -0.10 | -0.01 | -0.00 | -0.00 | -1.13 | -0.00 |
| 256 | -2.92 | -2.89 | -0.31 | -0.03 | -0.00 | 0.00 | -3.36 | -0.00 |
| 512 | -8.48 | -8.41 | -0.99 | -0.09 | -0.01 | -0.00 | -9.49 | -0.01 |
| 1024 | -20.38 | -20.16 | -2.99 | -0.29 | -0.03 | -0.00 | -20.03 | -0.02 |
| 2048 | -37.64 | -37.90 | -8.47 | -0.96 | -0.09 | -0.01 | -40.28 | -0.09 |
| 4096 | -56.69 | -56.68 | -20.23 | -2.99 | -0.29 | -0.02 | -58.57 | -0.35 |
| 8192 | -72.53 | -72.25 | -37.96 | -8.49 | -0.95 | -0.08 | -75.30 | -1.13 |
| 16384 | -83.20 | -83.14 | -56.78 | -20.21 | -3.00 | -0.29 | -83.60 | -3.52 |
| 32768 | - | -90.13 | -72.26 | -37.93 | -8.49 | -0.95 | -90.11 | -9.57 |
| 65536 | - | -94.36 | -83.15 | -56.77 | -20.22 | -2.99 | -94.94 | -19.86 |

K_s: 369 for F = 7, 1477 for F = 9, 5909 for F = 11, 23637 for F = 13, 94548 for F = 15.

![Loss against scaled length](figures/length-rule.svg)

## Short prompts

Reference: F32 arithmetic on the same Q4_K_M weights, dequantized. Metrics are averaged over every position of the 7 op-sensitivity prompts (447 positions for SmolLM2-135M, 458 positions for Qwen2.5-0.5B).

![KL by accumulator width](figures/kl-by-width.svg)

### Conversion rounded

The float to xlns16 conversion table rounds to nearest.

| accumulator | SmolLM2-135M KL | SmolLM2-135M top-1 | SmolLM2-135M perplexity | Qwen2.5-0.5B KL | Qwen2.5-0.5B top-1 | Qwen2.5-0.5B perplexity |
|---|---|---|---|---|---|---|
| F = 7 (16 bits) | 0.1759 | 74.3% | 10.421 (+23.55%) | 0.3040 | 75.8% | 7.926 (+35.60%) |
| F = 9 (18 bits) | 0.0135 | 93.1% | 8.741 (+3.64%) | 0.0758 | 89.3% | 6.093 (+4.25%) |
| F = 11 (20 bits) | 0.0020 | 97.1% | 8.536 (+1.21%) | 0.0051 | 96.3% | 5.871 (+0.45%) |
| F = 13 (22 bits) | 0.0014 | 97.8% | 8.498 (+0.75%) | 0.0024 | 97.6% | 5.867 (+0.38%) |
| F = 15 (24 bits) | 0.0014 | 98.4% | 8.465 (+0.36%) | 0.0027 | 96.9% | 5.865 (+0.35%) |
| F = 23 (32 bits) | 0.0014 | 98.0% | 8.467 (+0.39%) | 0.0027 | 96.9% | 5.860 (+0.26%) |
| F = 7, RMS norm alone at F = 23 | 0.0823 | 82.1% | 8.828 (+4.67%) | 0.1548 | 81.4% | 6.517 (+11.49%) |

### Conversion truncated

The table shipped in xlnscpp, which truncates.

| accumulator | SmolLM2-135M KL | SmolLM2-135M top-1 | SmolLM2-135M perplexity | Qwen2.5-0.5B KL | Qwen2.5-0.5B top-1 | Qwen2.5-0.5B perplexity |
|---|---|---|---|---|---|---|
| F = 7 (16 bits) | 0.2531 | 73.2% | 10.890 (+29.12%) | 0.4743 | 72.7% | 9.479 (+62.18%) |
| F = 9 (18 bits) | 0.0716 | 85.9% | 9.197 (+9.04%) | 0.2023 | 86.9% | 6.716 (+14.91%) |
| F = 11 (20 bits) | 0.0530 | 87.5% | 8.772 (+4.01%) | 0.1673 | 91.0% | 6.487 (+10.99%) |
| F = 13 (22 bits) | 0.0525 | 87.9% | 8.744 (+3.67%) | 0.1656 | 91.9% | 6.532 (+11.76%) |
| F = 15 (24 bits) | 0.0521 | 87.5% | 8.759 (+3.86%) | 0.1665 | 92.6% | 6.516 (+11.48%) |
| F = 23 (32 bits) | 0.0524 | 87.9% | 8.782 (+4.13%) | 0.1665 | 91.7% | 6.531 (+11.74%) |
| F = 7, RMS norm alone at F = 23 | 0.1399 | 81.9% | 9.464 (+12.22%) | 0.2811 | 76.6% | 6.987 (+19.54%) |

### Derived figures

| | SmolLM2-135M | Qwen2.5-0.5B |
|---|---|---|
| KL of Q4_K_M quantization alone (quant-lns) | 0.0554 | 0.0282 |
| that KL / KL at F = 13, rounded | 39x | 12x |
| KL at F = 7 / KL at F = 13, rounded | 124x | 129x |
| KL truncated / rounded at F = 23 | 39x | 61x |
| base KL removed by widening RMS norm alone, rounded | 53% | 49% |

The quant-lns models were quantized from F16 there, so their Q4_K_M weights are not byte-identical to the ones used here.

## Reference check

The WikiText-2 reference and the bfloat16 runs use the same kernels with F32 or bfloat16 values. Here the F32 version is compared with stock llama.cpp on the CPU, on the 7 prompts.

| model | KL | top-1 | relative logit error |
|---|---|---|---|
| SmolLM2-135M | 4.82e-07 | 100.0% | 4.21e-04 |
| Qwen2.5-0.5B | 7.63e-07 | 100.0% | 5.30e-04 |

## Adder check

Random additions through xlnscpp on the CPU and xlnscuda on the GPU. Errors are in units of the last place of each F.

| F | additions | CPU/GPU mismatches | same-sign rms | same-sign bias | opposite-sign rms |
|---|---|---|---|---|---|
| 9 | 4194304 | 0 | 0.331 | +0.069 | 0.412 |
| 11 | 4194304 | 0 | 0.335 | +0.046 | 0.421 |
| 13 | 4194304 | 0 | 0.344 | +0.032 | 0.425 |
| 15 | 4194304 | 0 | 0.353 | +0.030 | 0.441 |
| 23 | 4194304 | 0 | 0.579 | -0.435 | 1.344 |

