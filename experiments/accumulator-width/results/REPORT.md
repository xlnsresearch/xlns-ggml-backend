# Accumulator width: how many fraction bits does the LNS running sum need?

Every value, product and other operation is xlns16 (F = 7). Only the running sum inside each reduction (mat-mul dot products, the softmax sum, the RMS-norm sum of squares) uses F fraction bits, so its width is F + 9 bits. 16 bits is the backend's `base` mode, 32 bits is `sum32`. Unless noted, the float to xlns16 conversion rounds to nearest.

Every figure is also in `figures/paper/` as a vector PDF without a title, side by side for `\textwidth` and stacked (`-column`) for `\columnwidth`.

## 1. How wide must the sum be?

WikiText-2, 24 windows of 512 tokens spread evenly over the test set: 12288 positions per model, every position scored. Brackets are 95% intervals from resampling the windows. Perplexity is the change from F32 on the same windows. The exact adder rows replace the table adder of xlnscpp by one that rounds every sum to nearest (`nearest-add.h`). The bfloat16 rows run the same kernels with bfloat16 values and a float accumulator.

![KL from F32 against accumulator width for both models, LNS and bfloat16](figures/kl-by-width.svg)

![Perplexity above F32 with 95% intervals against accumulator width](figures/perplexity-by-width.svg)

- Narrowest width tested whose perplexity interval stays below 1% on both models, with xlnscpp's adder: **22 bits**.
- Narrowest width tested whose perplexity interval stays below 1% on both models, with the exactly rounding adder: **20 bits**.
- Narrowest width tested whose perplexity interval stays below 1% on both models, with bfloat16: **20 bits**.

### SmolLM2-135M (F32 perplexity 21.57)

| values and accumulator | KL | top-1 | perplexity change |
|---|---|---|---|
| xlns16, LNS sum, F = 7 (16 bits) | 0.15947 [0.15540, 0.16354] | 74.6% | +18.88% [+17.66, +20.17] |
| xlns16, LNS sum, F = 9 (18 bits) | 0.01307 [0.01259, 0.01360] | 92.3% | +1.55% [+1.18, +1.95] |
| xlns16, LNS sum, F = 11 (20 bits) | 0.00178 [0.00172, 0.00183] | 96.6% | +0.27% [+0.18, +0.38] |
| xlns16, LNS sum, F = 13 (22 bits) | 0.00110 [0.00106, 0.00113] | 97.2% | +0.14% [+0.05, +0.23] |
| xlns16, LNS sum, F = 15 (24 bits) | 0.00104 [0.00101, 0.00106] | 97.3% | +0.19% [+0.13, +0.26] |
| xlns16, LNS sum, F = 23 (32 bits) | 0.00104 [0.00101, 0.00107] | 97.3% | +0.06% [-0.02, +0.15] |
| xlns16, LNS sum, exact adder, F = 9 (18 bits) | 0.00983 [0.00952, 0.01014] | 93.1% | +1.21% [+0.94, +1.48] |
| xlns16, LNS sum, exact adder, F = 11 (20 bits) | 0.00156 [0.00151, 0.00161] | 96.9% | +0.18% [+0.11, +0.27] |
| xlns16, LNS sum, exact adder, F = 13 (22 bits) | 0.00108 [0.00105, 0.00111] | 97.4% | +0.19% [+0.11, +0.26] |
| xlns16 truncated, LNS sum, F = 7 (16 bits) | 0.23234 [0.22510, 0.23929] | 70.1% | +27.94% [+26.29, +29.63] |
| xlns16 truncated, LNS sum, F = 13 (22 bits) | 0.04212 [0.04093, 0.04328] | 88.4% | +4.55% [+4.03, +5.08] |
| bfloat16, float sum, F = 7 (16 bits) | 0.17634 [0.17153, 0.18114] | 72.9% | +20.42% [+19.03, +21.89] |
| bfloat16, float sum, F = 11 (20 bits) | 0.00176 [0.00171, 0.00180] | 96.7% | +0.05% [-0.09, +0.19] |
| bfloat16, float sum, F = 13 (22 bits) | 0.00131 [0.00128, 0.00134] | 96.9% | +0.11% [+0.00, +0.23] |
| bfloat16, float sum, F = 23 (32 bits) | 0.00129 [0.00125, 0.00132] | 96.9% | +0.11% [-0.00, +0.21] |

### Qwen2.5-0.5B (F32 perplexity 18.78)

| values and accumulator | KL | top-1 | perplexity change |
|---|---|---|---|
| xlns16, LNS sum, F = 7 (16 bits) | 0.31060 [0.29841, 0.32402] | 68.4% | +35.95% [+33.00, +38.86] |
| xlns16, LNS sum, F = 9 (18 bits) | 0.05057 [0.04783, 0.05318] | 87.8% | +5.24% [+4.45, +6.12] |
| xlns16, LNS sum, F = 11 (20 bits) | 0.00753 [0.00685, 0.00828] | 94.8% | +0.77% [+0.48, +1.08] |
| xlns16, LNS sum, F = 13 (22 bits) | 0.00510 [0.00448, 0.00576] | 96.1% | +0.51% [+0.25, +0.76] |
| xlns16, LNS sum, F = 15 (24 bits) | 0.00491 [0.00422, 0.00573] | 96.0% | +0.56% [+0.36, +0.77] |
| xlns16, LNS sum, F = 23 (32 bits) | 0.00523 [0.00453, 0.00599] | 96.0% | +0.45% [+0.22, +0.68] |
| xlns16, LNS sum, exact adder, F = 9 (18 bits) | 0.02611 [0.02429, 0.02789] | 90.7% | +1.96% [+1.36, +2.62] |
| xlns16, LNS sum, exact adder, F = 11 (20 bits) | 0.00588 [0.00518, 0.00663] | 95.7% | +0.54% [+0.26, +0.82] |
| xlns16, LNS sum, exact adder, F = 13 (22 bits) | 0.00505 [0.00440, 0.00576] | 96.1% | +0.52% [+0.31, +0.72] |
| xlns16 truncated, LNS sum, F = 7 (16 bits) | 0.35620 [0.34096, 0.37372] | 66.5% | +40.80% [+37.32, +45.16] |
| xlns16 truncated, LNS sum, F = 13 (22 bits) | 0.04148 [0.03997, 0.04315] | 91.5% | +3.80% [+3.17, +4.45] |
| bfloat16, float sum, F = 7 (16 bits) | 0.31589 [0.30307, 0.33024] | 67.8% | +37.02% [+34.33, +39.68] |
| bfloat16, float sum, F = 11 (20 bits) | 0.00386 [0.00354, 0.00422] | 96.4% | +0.24% [+0.03, +0.45] |
| bfloat16, float sum, F = 13 (22 bits) | 0.00309 [0.00279, 0.00338] | 96.7% | +0.20% [+0.02, +0.39] |
| bfloat16, float sum, F = 23 (32 bits) | 0.00315 [0.00285, 0.00349] | 96.4% | +0.44% [+0.26, +0.62] |

Paired differences in KL on the same windows (positive means the first is worse; an interval that contains 0 means no measurable difference):

|  | SmolLM2-135M | Qwen2.5-0.5B |
|---|---|---|
| LNS 20 bits - LNS 32 bits | +0.00074 [+0.00069, +0.00079] | +0.00230 [+0.00187, +0.00271] |
| LNS 22 bits - LNS 32 bits | +0.00006 [+0.00003, +0.00008] | -0.00013 [-0.00047, +0.00017] |
| LNS 18 bits, xlnscpp adder - exact adder | +0.00323 [+0.00285, +0.00364] | +0.02446 [+0.02261, +0.02656] |
| LNS 20 bits, xlnscpp adder - exact adder | +0.00022 [+0.00019, +0.00026] | +0.00164 [+0.00127, +0.00203] |
| LNS 22 bits, xlnscpp adder - exact adder | +0.00002 [-0.00001, +0.00005] | +0.00005 [-0.00017, +0.00027] |
| LNS 20 bits, exact adder - LNS 32 bits | +0.00052 [+0.00048, +0.00056] | +0.00066 [+0.00023, +0.00100] |
| LNS 16 bits - bfloat16 with 16 bits | -0.01687 [-0.02004, -0.01362] | -0.00529 [-0.01492, +0.00454] |
| LNS 22 bits - bfloat16 with 22 bits | -0.00022 [-0.00025, -0.00019] | +0.00201 [+0.00135, +0.00271] |

KL in windows where each width is worse than 32 bits:

|  | SmolLM2-135M | Qwen2.5-0.5B |
|---|---|---|
| 20 bits | 24 of 24 | 23 of 24 |
| 22 bits | 19 of 24 | 9 of 24 |
| 24 bits | 14 of 24 | 7 of 24 |

## 2. Why: the length rule

When a sum of positive terms is more than 2^(F+1)/ln 2 times larger than the next term, that term changes the logarithm by less than half a unit in the last place and is lost. For equal terms this happens after K_s = 2^(F+1)/ln 2 of them. Points are sums of |N(0,1)| x |N(0,1)| done by the backend's own mat-mul on the GPU; lines are a simulation with an adder that rounds to nearest.

![Share of a positive sum lost against its length, and against length divided by K_s](figures/length-rule.svg)

Share of the positive sum lost, measured on the backend (simulated), in percent:

| K | 16 bits | 18 bits | 20 bits | 22 bits | 24 bits |
|---|---|---|---|---|---|
| 16 | 0.00 (0.04) | -0.32 (-0.00) | -0.06 (0.00) | -0.02 (0.00) | -0.01 (-0.00) |
| 32 | 0.08 (0.10) | -0.40 (0.01) | -0.06 (0.00) | -0.01 (-0.00) | -0.00 (0.00) |
| 64 | 0.26 (0.26) | -0.45 (0.04) | -0.07 (0.01) | -0.01 (0.00) | -0.00 (0.00) |
| 128 | 0.92 (0.88) | -0.40 (0.10) | -0.05 (0.01) | -0.01 (0.00) | -0.01 (0.00) |
| 256 | 2.88 (2.89) | 0.00 (0.31) | -0.05 (0.03) | 0.01 (0.00) | 0.00 (-0.00) |
| 512 | 8.62 (8.41) | 1.07 (0.99) | -0.01 (0.09) | 0.02 (0.01) | 0.01 (0.00) |
| 1024 | 20.10 (20.16) | 3.29 (2.99) | 0.28 (0.29) | -0.01 (0.03) | 0.01 (0.00) |
| 2048 | 37.89 (37.90) | 7.73 (8.47) | 1.20 (0.96) | -0.06 (0.09) | 0.01 (0.01) |
| 4096 | 56.98 (56.68) | 17.77 (20.23) | 3.20 (2.99) | -0.02 (0.29) | 0.00 (0.02) |
| 8192 | 72.13 (72.25) | 34.46 (37.96) | 8.09 (8.49) | 0.52 (0.95) | 0.03 (0.08) |
| 16384 | 83.12 (83.14) | 53.92 (56.78) | 19.11 (20.21) | 2.45 (3.00) | 0.21 (0.29) |
| 32768 | 90.14 (90.13) | 70.39 (72.26) | 36.66 (37.93) | 7.91 (8.49) | 0.86 (0.95) |
| 65536 | 94.36 (94.36) | 81.97 (83.15) | 55.76 (56.77) | 19.77 (20.22) | 2.94 (2.99) |
| **K_s** | **369** | **1477** | **5909** | **23637** | **94548** |

Largest gap between measurement and simulation: 3.50 points (18 bits, K = 8192).

bfloat16 behaves the same way. Loss of the same sums with a float accumulator, measured: 16 bits 19.95% at K = 1024, 58.71% at K = 4096, 83.51% at K = 16384; 22 bits 0.02% at K = 1024, 0.33% at K = 4096, 3.49% at K = 16384.

What the rule says about these models. Each entry is K / K_s, and in brackets the loss measured at the next power of two at or above K. It is a worst case for mat-mul, whose terms have mixed signs; the RMS-norm and softmax sums really are all positive.

| sum | 16 bits | 18 bits | 20 bits | 22 bits | 24 bits |
|---|---|---|---|---|---|
| SmolLM2-135M, RMS norm, K = 576 | 1.56 (20.10%) | 0.39 (3.29%) | 0.10 (0.28%) | 0.02 (-0.01%) | 0.01 (0.01%) |
| SmolLM2-135M, mat-mul, K = 1536 | 4.16 (37.89%) | 1.04 (7.73%) | 0.26 (1.20%) | 0.06 (-0.06%) | 0.02 (0.01%) |
| Qwen2.5-0.5B, RMS norm, K = 896 | 2.43 (20.10%) | 0.61 (3.29%) | 0.15 (0.28%) | 0.04 (-0.01%) | 0.01 (0.01%) |
| Qwen2.5-0.5B, mat-mul, K = 4864 | 13.17 (72.13%) | 3.29 (34.46%) | 0.82 (8.09%) | 0.21 (0.52%) | 0.05 (0.03%) |
| softmax, K = 512 | 1.39 (8.62%) | 0.35 (1.07%) | 0.09 (-0.01%) | 0.02 (0.02%) | 0.01 (0.01%) |

### Mixed signs: the adder matters as much as the width

Most mat-mul sums have mixed signs. There is no stalling then, and rounding errors should average out, so the relative error should grow like the square root of K and shrink 4 times for every 2 bits. It does with an adder that rounds to nearest. With the table adders of xlnscpp the errors of same-sign and opposite-sign additions do not cancel when the sum is much larger than the term (the drift column in Checks). The sum drifts slightly at every step, and over thousands of steps the bias wins.

![Relative error of mixed-sign sums against length for the two adders](figures/adder-bias.svg)

Relative L2 error of mixed-sign sums, N(0,1) x N(0,1), in percent. The last narrowing to 16 bits alone gives about 0.15.

| K | 16 bits | 18 bits | 20 bits | 22 bits | 24 bits | 32 bits | 18 bits, exact adder | 20 bits, exact adder | 22 bits, exact adder |
|---|---|---|---|---|---|---|---|---|---|
| 16 | 0.45 | 0.40 | 0.17 | 0.16 | 0.16 | 0.16 | 0.19 | 0.16 | 0.16 |
| 256 | 1.79 | 1.10 | 0.26 | 0.16 | 0.16 | 0.15 | 0.52 | 0.18 | 0.16 |
| 1024 | 3.58 | 1.75 | 0.46 | 0.19 | 0.17 | 0.16 | 0.92 | 0.27 | 0.17 |
| 4096 | 7.11 | 7.78 | 1.78 | 0.22 | 0.17 | 0.15 | 1.75 | 0.48 | 0.18 |
| 16384 | 14.17 | 30.98 | 7.59 | 0.96 | 0.59 | 0.17 | 3.52 | 0.94 | 0.27 |
| 65536 | 29.50 | 71.02 | 28.37 | 6.22 | 2.74 | 0.32 | 6.74 | 1.67 | 0.49 |

## 3. Which sums need the width?

All sums stay at 16 bits except the one named, which gets 32 bits.

![KL when only one kind of reduction gets a wide accumulator](figures/which-sum.svg)

| widened to 32 bits | SmolLM2-135M KL | SmolLM2-135M KL removed | SmolLM2-135M perplexity | Qwen2.5-0.5B KL | Qwen2.5-0.5B KL removed | Qwen2.5-0.5B perplexity |
|---|---|---|---|---|---|---|
| nothing | 0.1595 [0.1554, 0.1635] | 0% | +18.88% | 0.3106 [0.2984, 0.3240] | 0% | +35.95% |
| mat-mul | 0.0619 [0.0593, 0.0642] | 61% | +6.97% | 0.1051 [0.0999, 0.1102] | 66% | +9.51% |
| softmax | 0.1751 [0.1703, 0.1802] | -10% | +21.67% | 0.3218 [0.3084, 0.3355] | -4% | +36.95% |
| RMS norm | 0.0772 [0.0741, 0.0804] | 52% | +8.40% | 0.1516 [0.1454, 0.1583] | 51% | +16.55% |
| all | 0.0010 [0.0010, 0.0011] | 99% | +0.06% | 0.0052 [0.0045, 0.0060] | 98% | +0.45% |

## 4. Where in the text, and how is it spread?

![KL against the position in the window for three accumulator widths](figures/kl-by-position.svg)

| model, width | KL at tokens 32-127 | KL at tokens 384-511 | ratio |
|---|---|---|---|
| SmolLM2-135M, 16 bits | 0.1655 | 0.1487 | 0.90 [0.81, 0.97] |
| SmolLM2-135M, 18 bits | 0.0136 | 0.0127 | 0.93 [0.79, 1.07] |
| SmolLM2-135M, 22 bits | 0.0011 | 0.0010 | 0.92 [0.80, 1.06] |
| Qwen2.5-0.5B, 16 bits | 0.3305 | 0.2824 | 0.85 [0.77, 0.96] |
| Qwen2.5-0.5B, 18 bits | 0.0463 | 0.0466 | 1.01 [0.91, 1.13] |
| Qwen2.5-0.5B, 22 bits | 0.0029 | 0.0080 | 2.78 [2.26, 3.40] |

With the exactly rounding adder at 22 bits the ratios are 0.93 (SmolLM2-135M), 2.75 (Qwen2.5-0.5B), so the growth on Qwen does not come from the adder of xlnscpp. A 32-bit sum has the same mean KL there (section 1), which suggests that it does not come from the width either. The 32-bit and bfloat16 runs did not record positions, so the cause is open. Windows longer than 512 tokens may have a larger error.

![Share of positions above each KL for three accumulator widths](figures/kl-spread.svg)

| model, width | median KL | 90th percentile | 99th percentile | positions with KL over 0.1 |
|---|---|---|---|---|
| SmolLM2-135M, 16 bits | 0.13 | 0.31 | 0.81 | 62.5% |
| SmolLM2-135M, 18 bits | 0.0099 | 0.027 | 0.07 | 0.3% |
| SmolLM2-135M, 22 bits | 0.00079 | 0.0023 | 0.0063 | 0.0% |
| Qwen2.5-0.5B, 16 bits | 0.22 | 0.62 | 1.9 | 77.5% |
| Qwen2.5-0.5B, 18 bits | 0.031 | 0.094 | 0.31 | 8.4% |
| Qwen2.5-0.5B, 22 bits | 0.0019 | 0.01 | 0.058 | 0.4% |

Percentiles are read from a histogram with four bins per decade.

## 5. The conversion matters too

xlnscpp's float to xlns16 table truncates. ggml stores F32 between operations, so every operation converts again. Short prompts, all widths; WikiText-2 below for 16 and 22 bits.

![KL against accumulator width with the truncating and the rounded conversion table](figures/conversion.svg)

| WikiText-2 perplexity change | SmolLM2-135M, rounded | SmolLM2-135M, truncated | Qwen2.5-0.5B, rounded | Qwen2.5-0.5B, truncated |
|---|---|---|---|---|
| 16 bits | +18.88% [+17.66, +20.17] | +27.94% [+26.29, +29.63] | +35.95% [+33.00, +38.86] | +40.80% [+37.32, +45.16] |
| 22 bits | +0.14% [+0.05, +0.23] | +4.55% [+4.03, +5.08] | +0.51% [+0.25, +0.76] | +3.80% [+3.17, +4.45] |

## 6. What the width costs

Lookup-table storage of the adders in xlnscpp, counting each entry at the accumulator width. The 16-bit adder looks its result up directly; the wider ones interpolate, so they also need a small multiplier. This is a proxy for hardware cost, not a synthesis result.

| accumulator | table entries | Kbit | against 32 bits |
|---|---|---|---|
| 16 bits | 2560 | 40.0 | 0.08 |
| 18 bits | 386 | 6.8 | 0.01 |
| 20 bits | 770 | 15.0 | 0.03 |
| 22 bits | 1538 | 33.0 | 0.07 |
| 24 bits | 3074 | 72.0 | 0.15 |
| 32 bits | 15336 | 479.2 | 1.00 |

## 7. Short prompts, every configuration

Reference: stock llama.cpp in F32 on the CPU with the same Q4_K_M weights, dequantized. The 7 op-sensitivity prompts, 447 positions for SmolLM2-135M, 458 positions for Qwen2.5-0.5B.

### Conversion rounded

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

| accumulator | SmolLM2-135M KL | SmolLM2-135M top-1 | SmolLM2-135M perplexity | Qwen2.5-0.5B KL | Qwen2.5-0.5B top-1 | Qwen2.5-0.5B perplexity |
|---|---|---|---|---|---|---|
| F = 7 (16 bits) | 0.2531 | 73.2% | 10.890 (+29.12%) | 0.4743 | 72.7% | 9.479 (+62.18%) |
| F = 9 (18 bits) | 0.0716 | 85.9% | 9.197 (+9.04%) | 0.2023 | 86.9% | 6.716 (+14.91%) |
| F = 11 (20 bits) | 0.0530 | 87.5% | 8.772 (+4.01%) | 0.1673 | 91.0% | 6.487 (+10.99%) |
| F = 13 (22 bits) | 0.0525 | 87.9% | 8.744 (+3.67%) | 0.1656 | 91.9% | 6.532 (+11.76%) |
| F = 15 (24 bits) | 0.0521 | 87.5% | 8.759 (+3.86%) | 0.1665 | 92.6% | 6.516 (+11.48%) |
| F = 23 (32 bits) | 0.0524 | 87.9% | 8.782 (+4.13%) | 0.1665 | 91.7% | 6.531 (+11.74%) |
| F = 7, RMS norm alone at F = 23 | 0.1399 | 81.9% | 9.464 (+12.22%) | 0.2811 | 76.6% | 6.987 (+19.54%) |

|  | SmolLM2-135M | Qwen2.5-0.5B |
|---|---|---|
| KL of Q4_K_M quantization alone, same prompts (quant-lns) | 0.0554 | 0.0282 |
| that KL / KL with a 22-bit sum | 39x | 12x |

The quant-lns models were quantized from F16 there, so their Q4_K_M weights are not byte-identical to the ones used here.

## 8. Checks

The WikiText-2 reference uses the backend's kernels with F32 values. Against stock llama.cpp on the CPU, on the 7 prompts:

| model | KL | top-1 | relative logit error |
|---|---|---|---|
| SmolLM2-135M | 4.82e-07 | 100.0% | 4.21e-04 |
| Qwen2.5-0.5B | 7.63e-07 | 100.0% | 5.30e-04 |

Random additions. For xlnscpp, wrong means that CPU and GPU differ; for the nearest adder, that the result is more than 0.51 units in the last place from the exact sum. Errors are in those units. Drift is the mean of the same-sign and opposite-sign error when the operands differ by 2^5 to 2^10, the usual case late in a long sum.

| adder | additions | wrong | same-sign rms | same-sign bias | opposite-sign rms | opposite-sign bias | drift |
|---|---|---|---|---|---|---|---|
| xlnscpp, F = 9 | 4194304 | 0 | 0.331 | +0.069 | 0.412 | +0.074 | -0.0424 |
| xlnscpp, F = 11 | 4194304 | 0 | 0.335 | +0.046 | 0.421 | +0.056 | -0.0357 |
| xlnscpp, F = 13 | 4194304 | 0 | 0.344 | +0.032 | 0.425 | +0.058 | +0.0087 |
| xlnscpp, F = 15 | 4194304 | 0 | 0.353 | +0.030 | 0.441 | +0.047 | -0.0165 |
| xlnscpp, F = 23 | 4194304 | 0 | 0.579 | -0.435 | 1.344 | -1.221 | -0.9757 |
| nearest, F = 9 | 4194304 | 0 | 0.231 | -0.024 | 0.231 | +0.025 | +0.0001 |
| nearest, F = 11 | 4194304 | 0 | 0.249 | -0.024 | 0.249 | +0.025 | -0.0002 |
| nearest, F = 13 | 4194304 | 0 | 0.265 | -0.024 | 0.265 | +0.025 | +0.0000 |

