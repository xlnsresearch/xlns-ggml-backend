# Weight quantization x LNS arithmetic: both models

Cross-model view of the per-model reports ([Qwen2.5-0.5B](Qwen2.5-0.5B-Instruct/REPORT.md), [SmolLM2-135M](SmolLM2-135M-Instruct/REPORT.md)). Figures use the Q4_K_M weights.

## Findings

### Qwen2.5-0.5B

- **Quantization alone (Q8_0).** KL 7.13e-04, top-1 agreement 98.3%, perplexity 5.745 -> 5.758 (+0.2%).
- **Quantization alone (Q4_K_M).** KL 0.0282, top-1 agreement 91.3%, perplexity 5.745 -> 6.004 (+4.5%).
- **Arithmetic vs weights (Q4_K_M).** The xlns16 modes add 6.10x (sum32) to 190x (lpvip) the KL that Q4_K_M quantization adds; xlns32 adds 4.3e-05x.
- **Independence.** On the softmax-relevant (centered) logits the largest |cosine| between the two errors is -0.072 (Q8_0/lpvip); 5 of 12 runs have a 95% interval that excludes 0. The total error stays within 1.7% of the quadrature prediction (Q8_0/native).
- **KL additivity.** KL(total) / (KL quant + KL lns) ranges 0.99 to 1.09.
- **Format dependence.** The LNS arithmetic error changes by at most 8.8% (lpvip) between F16, Q8_0 and Q4_K_M weights.
- **Common-mode share.** 20-38% of the raw LNS logit error energy is a per-position constant shift, which leaves the probabilities unchanged.
- **Early tokens.** The first 4 tokens of each prompt are 6% of the positions but carry 28% (base), 51% (monte), 5% (lpvip), 90% (sum32) of the arithmetic KL on Q4_K_M.
- **Confidence.** Entropy change from the arithmetic (nats, Q4_K_M): base +0.152, monte +0.132, lpvip +2.413, sum32 +0.093, xlns32 -0.000.

### SmolLM2-135M

- **Quantization alone (Q8_0).** KL 0.0015, top-1 agreement 97.3%, perplexity 8.210 -> 8.218 (+0.1%).
- **Quantization alone (Q4_K_M).** KL 0.0554, top-1 agreement 86.6%, perplexity 8.210 -> 8.527 (+3.9%).
- **Arithmetic vs weights (Q4_K_M).** The xlns16 modes add 0.94x (sum32) to 29.5x (lpvip) the KL that Q4_K_M quantization adds; xlns32 adds 9.1e-06x.
- **Independence.** On the softmax-relevant (centered) logits the largest |cosine| between the two errors is +0.152 (Q4_K_M/lpvip); 10 of 12 runs have a 95% interval that excludes 0. The total error stays within 3.9% of the quadrature prediction (Q4_K_M/monte).
- **KL additivity.** KL(total) / (KL quant + KL lns) ranges 0.94 to 1.08.
- **Format dependence.** The LNS arithmetic error changes by at most 4.9% (sum32) between F16, Q8_0 and Q4_K_M weights.
- **Common-mode share.** 72-89% of the raw LNS logit error energy is a per-position constant shift, which leaves the probabilities unchanged.
- **Early tokens.** The first 4 tokens of each prompt are 6% of the positions but carry 8% (base), 11% (monte), 4% (lpvip), 17% (sum32) of the arithmetic KL on Q4_K_M.
- **Confidence.** Entropy change from the arithmetic (nats, Q4_K_M): base +0.109, monte +0.063, lpvip +2.478, sum32 +0.072, xlns32 +0.000.

## Error budget

![error budget](figures/budget-models.svg)

## Independence

![cosine](figures/cos-models.svg)

## Confidence

![entropy change](figures/entropy-models.svg)

| config | Qwen2.5-0.5B lns / quant | Qwen2.5-0.5B cos [95% CI] | Qwen2.5-0.5B total / quadrature | Qwen2.5-0.5B entropy change | SmolLM2-135M lns / quant | SmolLM2-135M cos [95% CI] | SmolLM2-135M total / quadrature | SmolLM2-135M entropy change |
|---|---|---|---|---|---|---|---|---|
| native | 0.083x | +0.020 [-0.017, +0.062] | 1.006 | +0.005 | 0.085x | +0.026 [+0.010, +0.043] | 1.007 | +0.003 |
| base | 14.9x | +0.042 [+0.016, +0.067] | 1.012 | +0.152 | 4.87x | +0.003 [-0.013, +0.019] | 1.001 | +0.109 |
| monte | 11.6x | -0.012 [-0.042, +0.018] | 0.996 | +0.132 | 3.53x | +0.080 [+0.063, +0.096] | 1.039 | +0.063 |
| lpvip | 190x | -0.055 [-0.063, -0.047] | 0.993 | +2.413 | 29.5x | +0.152 [+0.135, +0.168] | 1.034 | +2.478 |
| sum32 | 6.10x | +0.000 [-0.037, +0.048] | 1.000 | +0.093 | 0.94x | +0.048 [+0.028, +0.067] | 1.024 | +0.072 |
| xlns32 | 4.3e-05x | +0.010 [-0.017, +0.039] | 1.000 | -0.000 | 9.1e-06x | +0.025 [+0.007, +0.045] | 1.000 | +0.000 |

