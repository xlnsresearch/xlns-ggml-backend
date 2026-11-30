# Weight quantization x LNS arithmetic: Qwen2.5-0.5B-Instruct

458 scored positions over 7 prompts. Truth: F32 arithmetic with F16 weights (perplexity 5.745). For a run with weights in format q, the logit error splits exactly into

- `quant`: F32 arithmetic on q weights minus truth (what quantization alone does)
- `lns`: the run minus F32 arithmetic on q weights (what the arithmetic alone does)
- `total` = quant + lns, so total² = quant² + lns² + 2·cos·quant·lns

Softmax ignores a constant added to every logit of a position, so the decomposition is reported on **centered** logits (per-position mean removed); the raw numbers are kept in the tables. Relative errors are ||d|| / ||truth logits||. `cos` is the cosine between the two error vectors: 0 = independent (they add in quadrature), > 0 = compounding, < 0 = cancelling; the interval is a 95% bootstrap over positions. `native` is stock llama.cpp on the CPU, which rounds activations to F16 / Q8 inside its dot products.

## Summary

- **Quantization alone (Q8_0).** KL 7.13e-04, top-1 agreement 98.3%, perplexity 5.745 -> 5.758 (+0.2%).
- **Quantization alone (Q4_K_M).** KL 0.0282, top-1 agreement 91.3%, perplexity 5.745 -> 6.004 (+4.5%).
- **Arithmetic vs weights (Q4_K_M).** The xlns16 modes add 6.10x (sum32) to 190x (lpvip) the KL that Q4_K_M quantization adds; xlns32 adds 4.3e-05x.
- **Independence.** On the softmax-relevant (centered) logits the largest |cosine| between the two errors is -0.072 (Q8_0/lpvip); 5 of 12 runs have a 95% interval that excludes 0. The total error stays within 1.7% of the quadrature prediction (Q8_0/native).
- **KL additivity.** KL(total) / (KL quant + KL lns) ranges 0.99 to 1.09.
- **Format dependence.** The LNS arithmetic error changes by at most 8.8% (lpvip) between F16, Q8_0 and Q4_K_M weights.
- **Common-mode share.** 20-38% of the raw LNS logit error energy is a per-position constant shift, which leaves the probabilities unchanged.
- **Early tokens.** The first 4 tokens of each prompt are 6% of the positions but carry 28% (base), 51% (monte), 5% (lpvip), 90% (sum32) of the arithmetic KL on Q4_K_M.
- **Confidence.** Entropy change from the arithmetic (nats, Q4_K_M): base +0.152, monte +0.132, lpvip +2.413, sum32 +0.093, xlns32 -0.000.

| weights | config | KL quant | KL lns | KL total | lns / quant | top-1 | top-5 | perplexity |
|---|---|---|---|---|---|---|---|---|
| F16 | native | 0 | 5.24e-06 | 5.24e-06 | - | 99.8% | 100.0% | 5.745 |
| F16 | base | 0 | 0.4297 | 0.4297 | - | 72.5% | 96.5% | 8.192 |
| F16 | monte | 0 | 0.3242 | 0.3242 | - | 77.5% | 98.3% | 7.246 |
| F16 | lpvip | 0 | 5.3129 | 5.3129 | - | 14.8% | 32.5% | 1170.210 |
| F16 | sum32 | 0 | 0.1722 | 0.1722 | - | 90.2% | 98.5% | 6.447 |
| F16 | xlns32 | 0 | 1.06e-06 | 1.06e-06 | - | 99.8% | 100.0% | 5.745 |
| Q8_0 | native | 7.13e-04 | 0.0015 | 0.0024 | 2.14x | 96.1% | 100.0% | 5.777 |
| Q8_0 | base | 7.13e-04 | 0.4034 | 0.4023 | 566x | 72.9% | 95.4% | 7.999 |
| Q8_0 | monte | 7.13e-04 | 0.3204 | 0.3206 | 449x | 74.5% | 97.8% | 7.383 |
| Q8_0 | lpvip | 7.13e-04 | 5.0852 | 5.0838 | 7134x | 16.2% | 35.2% | 975.634 |
| Q8_0 | sum32 | 7.13e-04 | 0.1717 | 0.1725 | 241x | 88.6% | 98.5% | 6.475 |
| Q8_0 | xlns32 | 7.13e-04 | 9.41e-07 | 7.17e-04 | 0.0013x | 98.3% | 100.0% | 5.759 |
| Q4_K_M | native | 0.0282 | 0.0023 | 0.0320 | 0.083x | 89.7% | 100.0% | 6.065 |
| Q4_K_M | base | 0.0282 | 0.4199 | 0.4686 | 14.9x | 69.4% | 95.2% | 8.461 |
| Q4_K_M | monte | 0.0282 | 0.3282 | 0.3540 | 11.6x | 76.9% | 98.0% | 7.684 |
| Q4_K_M | lpvip | 0.0282 | 5.3501 | 5.4306 | 190x | 13.8% | 33.6% | 1334.420 |
| Q4_K_M | sum32 | 0.0282 | 0.1721 | 0.2034 | 6.10x | 87.3% | 98.5% | 6.769 |
| Q4_K_M | xlns32 | 0.0282 | 1.22e-06 | 0.0282 | 4.3e-05x | 91.3% | 100.0% | 6.005 |

## 1. Error budget: which error dominates?

![error budget](figures/budget.svg)

Above 1 the arithmetic is the larger error and a better weight format cannot help; below 1 the weights dominate.

## 2. Do the two errors add independently?

![cosine](figures/cos.svg)

![total vs quadrature](figures/quadrature.svg)

Centered logits (what softmax sees). `common` is the share of the raw LNS error energy that is a per-position constant; `top-32` repeats the cosine on the 32 most likely truth tokens of each position.

| weights | config | quant | lns | total | sqrt(q²+l²) | total / quadrature | cos [95% CI] | cos top-32 | cos raw | common |
|---|---|---|---|---|---|---|---|---|---|---|
| Q8_0 | native | 2.13% | 3.01% | 3.75% | 3.69% | 1.017 | +0.037 [-0.006, +0.089] | +0.028 | +0.032 | 12% |
| Q8_0 | base | 2.13% | 38.40% | 38.42% | 38.45% | 0.999 | -0.014 [-0.032, +0.004] | -0.034 | -0.033 | 20% |
| Q8_0 | monte | 2.13% | 27.63% | 27.65% | 27.71% | 0.998 | -0.030 [-0.050, -0.008] | -0.029 | -0.093 | 31% |
| Q8_0 | lpvip | 2.13% | 79.45% | 79.33% | 79.48% | 0.998 | -0.072 [-0.082, -0.063] | -0.053 | -0.139 | 41% |
| Q8_0 | sum32 | 2.13% | 20.33% | 20.40% | 20.44% | 0.998 | -0.019 [-0.044, +0.015] | -0.030 | -0.049 | 20% |
| Q8_0 | xlns32 | 2.13% | 0.06% | 2.14% | 2.14% | 1.001 | +0.037 [+0.004, +0.073] | -0.009 | +0.067 | 19% |
| Q4_K_M | native | 11.73% | 3.68% | 12.36% | 12.29% | 1.006 | +0.020 [-0.017, +0.062] | +0.027 | +0.033 | 14% |
| Q4_K_M | base | 11.73% | 38.73% | 40.94% | 40.47% | 1.012 | +0.042 [+0.016, +0.067] | +0.046 | +0.030 | 21% |
| Q4_K_M | monte | 11.73% | 28.87% | 31.04% | 31.16% | 0.996 | -0.012 [-0.042, +0.018] | -0.006 | -0.040 | 28% |
| Q4_K_M | lpvip | 11.73% | 86.73% | 86.87% | 87.51% | 0.993 | -0.055 [-0.063, -0.047] | +0.027 | -0.048 | 38% |
| Q4_K_M | sum32 | 11.73% | 20.46% | 23.58% | 23.58% | 1.000 | +0.000 [-0.037, +0.048] | +0.004 | -0.039 | 22% |
| Q4_K_M | xlns32 | 11.73% | 0.07% | 11.73% | 11.73% | 1.000 | +0.010 [-0.017, +0.039] | -0.020 | +0.014 | 20% |

## 3. Is the effect on the output distribution additive?

![KL additivity](figures/kl-additivity.svg)

| weights | config | KL quant | KL lns | sum | KL total | total / sum |
|---|---|---|---|---|---|---|
| Q8_0 | native | 7.13e-04 | 0.0015 | 0.0022 | 0.0024 | 1.088 |
| Q8_0 | base | 7.13e-04 | 0.4034 | 0.4041 | 0.4023 | 0.995 |
| Q8_0 | monte | 7.13e-04 | 0.3204 | 0.3211 | 0.3206 | 0.999 |
| Q8_0 | lpvip | 7.13e-04 | 5.0852 | 5.0859 | 5.0838 | 1.000 |
| Q8_0 | sum32 | 7.13e-04 | 0.1717 | 0.1724 | 0.1725 | 1.001 |
| Q8_0 | xlns32 | 7.13e-04 | 9.41e-07 | 7.14e-04 | 7.17e-04 | 1.004 |
| Q4_K_M | native | 0.0282 | 0.0023 | 0.0306 | 0.0320 | 1.045 |
| Q4_K_M | base | 0.0282 | 0.4199 | 0.4481 | 0.4686 | 1.046 |
| Q4_K_M | monte | 0.0282 | 0.3282 | 0.3565 | 0.3540 | 0.993 |
| Q4_K_M | lpvip | 0.0282 | 5.3501 | 5.3784 | 5.4306 | 1.010 |
| Q4_K_M | sum32 | 0.0282 | 0.1721 | 0.2004 | 0.2034 | 1.015 |
| Q4_K_M | xlns32 | 0.0282 | 1.22e-06 | 0.0282 | 0.0282 | 1.000 |

## 4. Does the arithmetic error depend on the weight format?

![arithmetic error by weight format](figures/lns-by-format.svg)

Flat rows mean the arithmetic error does not depend on the weight precision. `native` is expected to grow with the format, because ggml quantizes its activations to match Q8_0 / Q4_K weights.

| config | F16 lns / KL | Q8_0 lns / KL | Q4_K_M lns / KL | spread |
|---|---|---|---|---|
| native | 0.15% / 5.24e-06 | 3.01% / 0.0015 | 3.68% / 0.0023 | 154.9% |
| base | 38.60% / 0.4297 | 38.40% / 0.4034 | 38.73% / 0.4199 | 0.9% |
| monte | 27.10% / 0.3242 | 27.63% / 0.3204 | 28.87% / 0.3282 | 6.3% |
| lpvip | 83.14% / 5.3129 | 79.45% / 5.0852 | 86.73% / 5.3501 | 8.8% |
| sum32 | 20.21% / 0.1722 | 20.33% / 0.1717 | 20.46% / 0.1721 | 1.2% |
| xlns32 | 0.07% / 1.06e-06 | 0.06% / 9.41e-07 | 0.07% / 1.22e-06 | 6.6% |

## 5. Where does the error concentrate? (Q4_K_M)

![KL by position](figures/kl-position.svg)

![KL tail](figures/kl-tail.svg)

| config | pos 0+ | pos 4+ | pos 8+ | pos 16+ | pos 32+ | pos 64+ | share in pos 0-3 | p50 | p90 | p99 | max | max / mean |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| native | 0.0105 | 0.0020 | 0.0018 | 0.0020 | 0.0018 | 0.0011 | 27% | 0.0013 | 0.0039 | 0.0222 | 0.0758 | 32.3 |
| base | 1.9471 | 0.3270 | 0.3440 | 0.3128 | 0.3195 | 0.3027 | 28% | 0.2089 | 0.8211 | 5.6142 | 9.5649 | 22.8 |
| monte | 2.7554 | 0.2053 | 0.1763 | 0.1688 | 0.1676 | 0.1449 | 51% | 0.1327 | 0.3593 | 10.0036 | 13.0279 | 39.7 |
| lpvip | 4.1388 | 5.8785 | 5.0681 | 5.8327 | 5.4317 | 3.9031 | 5% | 5.1725 | 9.5666 | 15.2332 | 17.1514 | 3.2 |
| sum32 | 2.5385 | 0.0203 | 0.0210 | 0.0208 | 0.0157 | 0.0161 | 90% | 0.0113 | 0.0466 | 9.7401 | 11.6798 | 67.9 |
| xlns32 | 1.70e-06 | 7.71e-07 | 8.43e-07 | 9.43e-07 | 1.51e-06 | 8.81e-07 | 8% | 6.31e-07 | 2.79e-06 | 9.57e-06 | 4.27e-05 | 34.9 |
| Q4_K_M weights | 0.0839 | 0.0206 | 0.0190 | 0.0278 | 0.0258 | 0.0168 | 18% | - | - | - | - | - |
| positions | 28 | 28 | 56 | 112 | 209 | 25 | 6% of all | | | | | |

`share in pos 0-3` is the share of the run's total KL that comes from the first 4 tokens of each prompt; compare it with the share of positions in the last row.

Per prompt (KL of the arithmetic, one column per prompt; `cv` = standard deviation / mean):

| config | p1 | p2 | p3 | p4 | p5 | p6 | p7 | cv |
|---|---|---|---|---|---|---|---|---|
| native | 0.0022 | 0.0025 | 0.0028 | 0.0020 | 0.0028 | 0.0017 | 0.0027 | 0.17 |
| base | 0.5406 | 0.3715 | 0.3265 | 0.4696 | 0.5024 | 0.3457 | 0.3884 | 0.18 |
| monte | 0.3084 | 0.2972 | 0.3121 | 0.3337 | 0.5199 | 0.2620 | 0.3059 | 0.23 |
| lpvip | 4.9128 | 4.8125 | 7.0619 | 4.8071 | 6.7172 | 4.9329 | 4.7407 | 0.17 |
| sum32 | 0.1740 | 0.1504 | 0.1881 | 0.1502 | 0.2503 | 0.1519 | 0.1615 | 0.19 |
| xlns32 | 8.07e-07 | 1.84e-06 | 1.19e-06 | 1.32e-06 | 1.48e-06 | 1.21e-06 | 7.57e-07 | 0.28 |

## 6. Does the arithmetic change the model's confidence?

![entropy change](figures/entropy.svg)

`gain` is the part of the arithmetic error that is a rescaling of the centered logits (negative = logits shrink, like a higher softmax temperature) and `scale share` the fraction of the error energy it explains.

| weights | config | entropy truth | entropy F32 on q | entropy run | gain | scale share |
|---|---|---|---|---|---|---|
| F16 | native | 1.764 | 1.764 | 1.763 | +0.0000 | 0.0% |
| F16 | base | 1.764 | 1.764 | 1.960 | -0.0267 | 0.5% |
| F16 | monte | 1.764 | 1.764 | 1.937 | -0.0710 | 6.9% |
| F16 | lpvip | 1.764 | 1.764 | 4.140 | -0.5315 | 40.9% |
| F16 | sum32 | 1.764 | 1.764 | 1.858 | -0.0304 | 2.3% |
| F16 | xlns32 | 1.764 | 1.764 | 1.763 | -0.0000 | 0.0% |
| Q8_0 | native | 1.764 | 1.764 | 1.765 | -0.0013 | 0.2% |
| Q8_0 | base | 1.764 | 1.764 | 1.953 | -0.0291 | 0.6% |
| Q8_0 | monte | 1.764 | 1.764 | 1.920 | -0.0698 | 6.4% |
| Q8_0 | lpvip | 1.764 | 1.764 | 3.198 | -0.4847 | 37.3% |
| Q8_0 | sum32 | 1.764 | 1.764 | 1.862 | -0.0320 | 2.5% |
| Q8_0 | xlns32 | 1.764 | 1.764 | 1.763 | -0.0000 | 0.0% |
| Q4_K_M | native | 1.764 | 1.812 | 1.817 | -0.0021 | 0.3% |
| Q4_K_M | base | 1.764 | 1.812 | 1.964 | -0.0277 | 0.5% |
| Q4_K_M | monte | 1.764 | 1.812 | 1.944 | -0.0700 | 5.9% |
| Q4_K_M | lpvip | 1.764 | 1.812 | 4.225 | -0.5529 | 40.5% |
| Q4_K_M | sum32 | 1.764 | 1.812 | 1.905 | -0.0309 | 2.3% |
| Q4_K_M | xlns32 | 1.764 | 1.812 | 1.812 | -0.0000 | 0.0% |

