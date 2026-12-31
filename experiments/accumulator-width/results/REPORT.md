# Accumulator width: how many fraction bits does the LNS running sum need?

Every value, product and other operation is xlns16 (F = 7). Only the running sum inside each reduction (mat-mul dot products, the softmax sum, the RMS-norm sum of squares) uses F fraction bits, so its width is F + 9 bits. F = 7 is the `base` mode, F = 23 is `sum32`.

Reference: F32 arithmetic on the same Q4_K_M weights, dequantized. Metrics are averaged over every position of the 7 op-sensitivity prompts (447 positions for SmolLM2-135M, 458 positions for Qwen2.5-0.5B).

![KL by accumulator width](figures/kl-by-width.svg)

## Conversion rounded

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

## Conversion truncated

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

## Derived figures

| | SmolLM2-135M | Qwen2.5-0.5B |
|---|---|---|
| KL of Q4_K_M quantization alone (quant-lns) | 0.0554 | 0.0282 |
| that KL / KL at F = 13, rounded | 39x | 12x |
| KL at F = 7 / KL at F = 13, rounded | 124x | 129x |
| KL truncated / rounded at F = 23 | 39x | 61x |
| base KL removed by widening RMS norm alone, rounded | 53% | 49% |

The quant-lns models were quantized from F16 there, so their Q4_K_M weights are not byte-identical to the ones used here.

## Adder check

Random additions through xlnscpp on the CPU and xlnscuda on the GPU. Errors are in units of the last place of each F.

| F | additions | CPU/GPU mismatches | same-sign rms | same-sign bias | opposite-sign rms |
|---|---|---|---|---|---|
| 9 | 4194304 | 0 | 0.331 | +0.069 | 0.412 |
| 11 | 4194304 | 0 | 0.335 | +0.046 | 0.421 |
| 13 | 4194304 | 0 | 0.344 | +0.032 | 0.425 |
| 15 | 4194304 | 0 | 0.353 | +0.030 | 0.441 |
| 23 | 4194304 | 0 | 0.579 | -0.435 | 1.344 |

