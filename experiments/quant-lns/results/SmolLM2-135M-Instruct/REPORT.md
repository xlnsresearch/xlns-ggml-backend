# Weight quantization x LNS arithmetic: SmolLM2-135M-Instruct

447 scored positions over 7 prompts. Truth: F32 arithmetic with F16 weights (perplexity 8.210). For a run with weights in format q, the logit error splits exactly into

- `quant`: F32 arithmetic on q weights minus truth (what quantization alone does)
- `lns`: the run minus F32 arithmetic on q weights (what the arithmetic alone does)
- `total` = quant + lns, so total² = quant² + lns² + 2·cos·quant·lns

Softmax ignores a constant added to every logit of a position, so the decomposition is reported on **centered** logits (per-position mean removed); the raw numbers are kept in the tables. Relative errors are ||d|| / ||truth logits||. `cos` is the cosine between the two error vectors: 0 = independent (they add in quadrature), > 0 = compounding, < 0 = cancelling; the interval is a 95% bootstrap over positions. `native` is stock llama.cpp on the CPU, which rounds activations to F16 / Q8 inside its dot products.

## Summary

- **Quantization alone (Q8_0).** KL 0.0015, top-1 agreement 97.3%, perplexity 8.210 -> 8.218 (+0.1%).
- **Quantization alone (Q4_K_M).** KL 0.0554, top-1 agreement 86.6%, perplexity 8.210 -> 8.527 (+3.9%).
- **Arithmetic vs weights (Q4_K_M).** The xlns16 modes add 0.94x (sum32) to 29.5x (lpvip) the KL that Q4_K_M quantization adds; xlns32 adds 9.1e-06x.
- **Independence.** On the softmax-relevant (centered) logits the largest |cosine| between the two errors is +0.152 (Q4_K_M/lpvip); 10 of 12 runs have a 95% interval that excludes 0. The total error stays within 3.9% of the quadrature prediction (Q4_K_M/monte).
- **KL additivity.** KL(total) / (KL quant + KL lns) ranges 0.94 to 1.08.
- **Format dependence.** The LNS arithmetic error changes by at most 4.9% (sum32) between F16, Q8_0 and Q4_K_M weights.
- **Common-mode share.** 72-89% of the raw LNS logit error energy is a per-position constant shift, which leaves the probabilities unchanged.
- **Early tokens.** The first 4 tokens of each prompt are 6% of the positions but carry 8% (base), 11% (monte), 4% (lpvip), 17% (sum32) of the arithmetic KL on Q4_K_M.
- **Confidence.** Entropy change from the arithmetic (nats, Q4_K_M): base +0.109, monte +0.063, lpvip +2.478, sum32 +0.072, xlns32 +0.000.

| weights | config | KL quant | KL lns | KL total | lns / quant | top-1 | top-5 | perplexity |
|---|---|---|---|---|---|---|---|---|
| F16 | native | 0 | 2.26e-06 | 2.26e-06 | - | 100.0% | 100.0% | 8.210 |
| F16 | base | 0 | 0.2537 | 0.2537 | - | 74.0% | 98.2% | 11.030 |
| F16 | monte | 0 | 0.1755 | 0.1755 | - | 77.4% | 98.2% | 9.597 |
| F16 | lpvip | 0 | 1.6514 | 1.6514 | - | 42.5% | 73.2% | 32.445 |
| F16 | sum32 | 0 | 0.0544 | 0.0544 | - | 88.6% | 99.8% | 8.626 |
| F16 | xlns32 | 0 | 4.61e-07 | 4.61e-07 | - | 100.0% | 100.0% | 8.210 |
| Q8_0 | native | 0.0015 | 0.0027 | 0.0039 | 1.79x | 96.0% | 100.0% | 8.249 |
| Q8_0 | base | 0.0015 | 0.2574 | 0.2590 | 173x | 73.2% | 98.2% | 11.261 |
| Q8_0 | monte | 0.0015 | 0.1820 | 0.1811 | 122x | 77.2% | 98.0% | 9.519 |
| Q8_0 | lpvip | 0.0015 | 1.6494 | 1.6530 | 1106x | 42.3% | 73.8% | 32.525 |
| Q8_0 | sum32 | 0.0015 | 0.0521 | 0.0523 | 34.9x | 88.4% | 99.8% | 8.613 |
| Q8_0 | xlns32 | 0.0015 | 4.83e-07 | 0.0015 | 0.00032x | 97.1% | 100.0% | 8.219 |
| Q4_K_M | native | 0.0554 | 0.0047 | 0.0602 | 0.085x | 87.7% | 99.6% | 8.479 |
| Q4_K_M | base | 0.0554 | 0.2695 | 0.3394 | 4.87x | 70.7% | 96.2% | 11.421 |
| Q4_K_M | monte | 0.0554 | 0.1954 | 0.2603 | 3.53x | 74.0% | 97.3% | 9.843 |
| Q4_K_M | lpvip | 0.0554 | 1.6312 | 1.7022 | 29.5x | 42.3% | 73.6% | 34.157 |
| Q4_K_M | sum32 | 0.0554 | 0.0521 | 0.1164 | 0.94x | 83.9% | 98.4% | 8.943 |
| Q4_K_M | xlns32 | 0.0554 | 5.05e-07 | 0.0554 | 9.1e-06x | 86.6% | 99.6% | 8.527 |

## 1. Error budget: which error dominates?

![error budget](figures/budget.svg)

Above 1 the arithmetic is the larger error and a better weight format cannot help; below 1 the weights dominate.

## 2. Do the two errors add independently?

![cosine](figures/cos.svg)

![total vs quadrature](figures/quadrature.svg)

Centered logits (what softmax sees). `common` is the share of the raw LNS error energy that is a per-position constant; `top-32` repeats the cosine on the 32 most likely truth tokens of each position.

| weights | config | quant | lns | total | sqrt(q²+l²) | total / quadrature | cos [95% CI] | cos top-32 | cos raw | common |
|---|---|---|---|---|---|---|---|---|---|---|
| Q8_0 | native | 2.54% | 3.03% | 3.97% | 3.95% | 1.003 | +0.007 [-0.006, +0.019] | -0.007 | -0.085 | 74% |
| Q8_0 | base | 2.54% | 26.36% | 26.38% | 26.48% | 0.996 | -0.039 [-0.053, -0.024] | -0.021 | -0.032 | 76% |
| Q8_0 | monte | 2.54% | 18.48% | 18.50% | 18.65% | 0.992 | -0.060 [-0.077, -0.043] | -0.075 | +0.087 | 78% |
| Q8_0 | lpvip | 2.54% | 63.29% | 63.38% | 63.34% | 1.001 | +0.016 [+0.001, +0.030] | +0.010 | +0.408 | 89% |
| Q8_0 | sum32 | 2.54% | 13.18% | 13.23% | 13.42% | 0.985 | -0.079 [-0.096, -0.062] | -0.078 | -0.192 | 83% |
| Q8_0 | xlns32 | 2.54% | 0.04% | 2.53% | 2.54% | 1.000 | -0.024 [-0.038, -0.009] | -0.024 | +0.041 | 70% |
| Q4_K_M | native | 14.81% | 4.03% | 15.45% | 15.35% | 1.007 | +0.026 [+0.010, +0.043] | +0.015 | +0.289 | 73% |
| Q4_K_M | base | 14.81% | 25.82% | 29.80% | 29.76% | 1.001 | +0.003 [-0.013, +0.019] | +0.005 | +0.237 | 74% |
| Q4_K_M | monte | 14.81% | 17.89% | 24.12% | 23.22% | 1.039 | +0.080 [+0.063, +0.096] | +0.025 | +0.344 | 77% |
| Q4_K_M | lpvip | 14.81% | 61.00% | 64.92% | 62.78% | 1.034 | +0.152 [+0.135, +0.168] | -0.037 | +0.627 | 89% |
| Q4_K_M | sum32 | 14.81% | 12.78% | 20.02% | 19.56% | 1.024 | +0.048 [+0.028, +0.067] | +0.037 | +0.052 | 76% |
| Q4_K_M | xlns32 | 14.81% | 0.04% | 14.81% | 14.81% | 1.000 | +0.025 [+0.007, +0.045] | -0.004 | +0.192 | 72% |

## 3. Is the effect on the output distribution additive?

![KL additivity](figures/kl-additivity.svg)

| weights | config | KL quant | KL lns | sum | KL total | total / sum |
|---|---|---|---|---|---|---|
| Q8_0 | native | 0.0015 | 0.0027 | 0.0042 | 0.0039 | 0.936 |
| Q8_0 | base | 0.0015 | 0.2574 | 0.2589 | 0.2590 | 1.000 |
| Q8_0 | monte | 0.0015 | 0.1820 | 0.1835 | 0.1811 | 0.987 |
| Q8_0 | lpvip | 0.0015 | 1.6494 | 1.6509 | 1.6530 | 1.001 |
| Q8_0 | sum32 | 0.0015 | 0.0521 | 0.0536 | 0.0523 | 0.975 |
| Q8_0 | xlns32 | 0.0015 | 4.83e-07 | 0.0015 | 0.0015 | 1.001 |
| Q4_K_M | native | 0.0554 | 0.0047 | 0.0601 | 0.0602 | 1.002 |
| Q4_K_M | base | 0.0554 | 0.2695 | 0.3249 | 0.3394 | 1.045 |
| Q4_K_M | monte | 0.0554 | 0.1954 | 0.2508 | 0.2603 | 1.038 |
| Q4_K_M | lpvip | 0.0554 | 1.6312 | 1.6866 | 1.7022 | 1.009 |
| Q4_K_M | sum32 | 0.0554 | 0.0521 | 0.1074 | 0.1164 | 1.083 |
| Q4_K_M | xlns32 | 0.0554 | 5.05e-07 | 0.0554 | 0.0554 | 1.000 |

## 4. Does the arithmetic error depend on the weight format?

![arithmetic error by weight format](figures/lns-by-format.svg)

Flat rows mean the arithmetic error does not depend on the weight precision. `native` is expected to grow with the format, because ggml quantizes its activations to match Q8_0 / Q4_K weights.

| config | F16 lns / KL | Q8_0 lns / KL | Q4_K_M lns / KL | spread |
|---|---|---|---|---|
| native | 0.09% / 2.26e-06 | 3.03% / 0.0027 | 4.03% / 0.0047 | 165.4% |
| base | 26.82% / 0.2537 | 26.36% / 0.2574 | 25.82% / 0.2695 | 3.8% |
| monte | 18.12% / 0.1755 | 18.48% / 0.1820 | 17.89% / 0.1954 | 3.2% |
| lpvip | 63.23% / 1.6514 | 63.29% / 1.6494 | 61.00% / 1.6312 | 3.7% |
| sum32 | 13.43% / 0.0544 | 13.18% / 0.0521 | 12.78% / 0.0521 | 4.9% |
| xlns32 | 0.04% / 4.61e-07 | 0.04% / 4.83e-07 | 0.04% / 5.05e-07 | 2.1% |

## 5. Where does the error concentrate? (Q4_K_M)

![KL by position](figures/kl-position.svg)

![KL tail](figures/kl-tail.svg)

| config | pos 0+ | pos 4+ | pos 8+ | pos 16+ | pos 32+ | pos 64+ | share in pos 0-3 | p50 | p90 | p99 | max | max / mean |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| native | 0.0150 | 0.0050 | 0.0047 | 0.0039 | 0.0039 | 0.0026 | 20% | 0.0033 | 0.0100 | 0.0213 | 0.0612 | 13.0 |
| base | 0.3600 | 0.2272 | 0.2285 | 0.2620 | 0.2874 | 0.1883 | 8% | 0.2102 | 0.5857 | 1.2692 | 2.2862 | 8.5 |
| monte | 0.3566 | 0.2047 | 0.1825 | 0.1791 | 0.1908 | 0.1369 | 11% | 0.1459 | 0.3985 | 0.9851 | 1.5305 | 7.8 |
| lpvip | 1.0129 | 1.8295 | 1.9079 | 1.6562 | 1.6300 | 1.3453 | 4% | 1.3247 | 3.2058 | 6.3233 | 7.1046 | 4.4 |
| sum32 | 0.1378 | 0.0456 | 0.0296 | 0.0560 | 0.0465 | 0.0389 | 17% | 0.0324 | 0.1078 | 0.3933 | 1.4127 | 27.1 |
| xlns32 | 5.14e-07 | 2.97e-07 | 4.07e-07 | 5.19e-07 | 5.68e-07 | 3.72e-07 | 6% | 3.04e-07 | 1.11e-06 | 3.58e-06 | 5.33e-06 | 10.5 |
| Q4_K_M weights | 0.1290 | 0.0708 | 0.0412 | 0.0469 | 0.0537 | 0.0361 | 15% | - | - | - | - | - |
| positions | 28 | 28 | 56 | 112 | 201 | 22 | 6% of all | | | | | |

`share in pos 0-3` is the share of the run's total KL that comes from the first 4 tokens of each prompt; compare it with the share of positions in the last row.

Per prompt (KL of the arithmetic, one column per prompt; `cv` = standard deviation / mean):

| config | p1 | p2 | p3 | p4 | p5 | p6 | p7 | cv |
|---|---|---|---|---|---|---|---|---|
| native | 0.0047 | 0.0050 | 0.0042 | 0.0053 | 0.0042 | 0.0033 | 0.0061 | 0.18 |
| base | 0.2558 | 0.2695 | 0.2115 | 0.2373 | 0.3455 | 0.2300 | 0.3518 | 0.19 |
| monte | 0.1585 | 0.2306 | 0.1382 | 0.1669 | 0.2253 | 0.1622 | 0.2951 | 0.26 |
| lpvip | 1.7454 | 1.2432 | 1.9672 | 1.7357 | 1.6806 | 1.5827 | 1.4718 | 0.13 |
| sum32 | 0.0429 | 0.0429 | 0.0328 | 0.0575 | 0.0918 | 0.0481 | 0.0524 | 0.33 |
| xlns32 | 3.70e-07 | 7.42e-07 | 4.33e-07 | 6.33e-07 | 5.23e-07 | 3.72e-07 | 4.72e-07 | 0.25 |

## 6. Does the arithmetic change the model's confidence?

![entropy change](figures/entropy.svg)

`gain` is the part of the arithmetic error that is a rescaling of the centered logits (negative = logits shrink, like a higher softmax temperature) and `scale share` the fraction of the error energy it explains.

| weights | config | entropy truth | entropy F32 on q | entropy run | gain | scale share |
|---|---|---|---|---|---|---|
| F16 | native | 1.727 | 1.727 | 1.727 | -0.0000 | 0.0% |
| F16 | base | 1.727 | 1.727 | 1.812 | +0.0087 | 0.1% |
| F16 | monte | 1.727 | 1.727 | 1.818 | -0.0503 | 7.7% |
| F16 | lpvip | 1.727 | 1.727 | 3.971 | -0.4284 | 45.9% |
| F16 | sum32 | 1.727 | 1.727 | 1.785 | -0.0198 | 2.2% |
| F16 | xlns32 | 1.727 | 1.727 | 1.727 | -0.0000 | 0.0% |
| Q8_0 | native | 1.727 | 1.741 | 1.741 | +0.0002 | 0.0% |
| Q8_0 | base | 1.727 | 1.741 | 1.858 | +0.0054 | 0.0% |
| Q8_0 | monte | 1.727 | 1.741 | 1.779 | -0.0499 | 7.3% |
| Q8_0 | lpvip | 1.727 | 1.741 | 3.998 | -0.4294 | 46.0% |
| Q8_0 | sum32 | 1.727 | 1.741 | 1.803 | -0.0205 | 2.4% |
| Q8_0 | xlns32 | 1.727 | 1.741 | 1.741 | -0.0000 | 0.5% |
| Q4_K_M | native | 1.727 | 1.881 | 1.884 | -0.0017 | 0.2% |
| Q4_K_M | base | 1.727 | 1.881 | 1.990 | +0.0087 | 0.1% |
| Q4_K_M | monte | 1.727 | 1.881 | 1.945 | -0.0516 | 7.8% |
| Q4_K_M | lpvip | 1.727 | 1.881 | 4.360 | -0.4218 | 45.1% |
| Q4_K_M | sum32 | 1.727 | 1.881 | 1.953 | -0.0211 | 2.6% |
| Q4_K_M | xlns32 | 1.727 | 1.881 | 1.881 | -0.0000 | 0.9% |

