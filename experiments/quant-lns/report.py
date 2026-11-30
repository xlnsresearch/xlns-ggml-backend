#!/usr/bin/env python3

import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import runlib  # noqa: E402
import plot  # noqa: E402

QUANTS = ["F16", "Q8_0", "Q4_K_M"]
CONFIGS = ["native", "base", "monte", "lpvip", "sum32", "xlns32"]
LNS = ["base", "monte", "lpvip", "sum32", "xlns32"]
QUANT_SLOT = {"F16": 5, "Q8_0": 6, "Q4_K_M": 7}
CONFIG_SLOT = {**plot.MODE_SLOT, "native": 5}
MODEL_SLOT = [0, 7]
PCTS = [("p50", 0), ("p90", 3), ("p99", 6), ("max", 7)]


def figure(w, made, name, alt):
    if made:
        w(f"![{alt}](figures/{name}.svg)\n")


def short_name(d):
    return os.path.basename(os.path.normpath(d)).split("-Instruct")[0]


def load(d):
    return {r["id"]: r for r in runlib.load_jsonl(os.path.join(d, "runs.jsonl"))}


def quad_c(r):
    return math.sqrt(r["rel_quant_c"] ** 2 + r["rel_lns_c"] ** 2)


def excess_c(r):
    q = quad_c(r)
    return (r["rel_total_c"] / q - 1) * 100 if q > 0 else None


def kl_ratio(r):
    return r["kl_lns"] / r["kl_quant"] if r["kl_quant"] > 0 else None


def kl_additivity(r):
    s = r["kl_quant"] + r["kl_lns"]
    return r["kl_total"] / s if s > 0 else None


def series_by_quant(runs, quants, key):
    return [(q, QUANT_SLOT[q], [key(runs[f"{q}/{c}"]) if f"{q}/{c}" in runs else None for c in CONFIGS]) for q in quants]


def pct(v, digits=2):
    return f"{v * 100:.{digits}f}%"


def fmt_ratio(v):
    if v is None:
        return "-"
    if v >= 100:
        return f"{v:.0f}x"
    if v >= 10:
        return f"{v:.1f}x"
    return f"{v:.2f}x" if v >= 0.1 else f"{v:.2g}x"


def fk(v):
    if v == 0:
        return "0"
    return f"{v:.4f}" if abs(v) >= 0.001 else f"{v:.2e}"


def first_share(r, key):
    n, v = r["pos_bin_n"], r[key]
    total = sum(a * b for a, b in zip(n, v))
    return n[0] * v[0] / total if total > 0 else 0.0


def cos_ci(r):
    return f"{r['cos_quant_lns_c']:+.3f} [{r['cos_quant_lns_c_lo']:+.3f}, {r['cos_quant_lns_c_hi']:+.3f}]"


def ci_excludes_zero(r):
    return r["cos_quant_lns_c_lo"] > 0 or r["cos_quant_lns_c_hi"] < 0


def findings(runs):
    out = []
    lossy = [q for q in ("Q8_0", "Q4_K_M") if f"{q}/base" in runs]
    for q in lossy:
        r = runs[f"{q}/base"]
        out.append(f"**Quantization alone ({q}).** KL {fk(r['kl_quant'])}, top-1 agreement {pct(r['top1_quant'], 1)}, "
                   f"perplexity {r['ppl_truth']:.3f} -> {r['ppl_quant']:.3f} "
                   f"({(r['ppl_quant'] / r['ppl_truth'] - 1) * 100:+.1f}%).")
    q = "Q4_K_M" if "Q4_K_M/base" in runs else (lossy[-1] if lossy else None)
    if q:
        xl16 = [(c, kl_ratio(runs[f"{q}/{c}"])) for c in LNS if c != "xlns32" and f"{q}/{c}" in runs]
        xl16 = [(c, v) for c, v in xl16 if v is not None]
        if xl16:
            lo, hi = min(xl16, key=lambda t: t[1]), max(xl16, key=lambda t: t[1])
            line = (f"**Arithmetic vs weights ({q}).** The xlns16 modes add {fmt_ratio(lo[1])} ({lo[0]}) to "
                    f"{fmt_ratio(hi[1])} ({hi[0]}) the KL that {q} quantization adds")
            r32 = runs.get(f"{q}/xlns32")
            if r32 and kl_ratio(r32) is not None:
                line += f"; xlns32 adds {fmt_ratio(kl_ratio(r32))}"
            out.append(line + ".")
    pairs = [(f"{q}/{c}", runs[f"{q}/{c}"]) for q in lossy for c in CONFIGS if f"{q}/{c}" in runs]
    if pairs:
        cmax = max(pairs, key=lambda t: abs(t[1]["cos_quant_lns_c"]))
        sig = [k for k, r in pairs if ci_excludes_zero(r)]
        emax = max(pairs, key=lambda t: abs(excess_c(t[1]) or 0))
        out.append(f"**Independence.** On the softmax-relevant (centered) logits the largest |cosine| between the "
                   f"two errors is {cmax[1]['cos_quant_lns_c']:+.3f} ({cmax[0]}); {len(sig)} of {len(pairs)} runs "
                   f"have a 95% interval that excludes 0. The total error stays within "
                   f"{abs(excess_c(emax[1])):.1f}% of the quadrature prediction ({emax[0]}).")
        adds = [kl_additivity(r) for _, r in pairs if kl_additivity(r) is not None]
        if adds:
            out.append(f"**KL additivity.** KL(total) / (KL quant + KL lns) ranges {min(adds):.2f} to {max(adds):.2f}.")
    spreads = []
    for c in LNS:
        vals = [runs[f"{fq}/{c}"]["rel_lns_c"] for fq in QUANTS if f"{fq}/{c}" in runs]
        if len(vals) > 1:
            spreads.append((c, (max(vals) - min(vals)) / (sum(vals) / len(vals))))
    if spreads:
        smax = max(spreads, key=lambda t: t[1])
        out.append(f"**Format dependence.** The LNS arithmetic error changes by at most {smax[1] * 100:.1f}% "
                   f"({smax[0]}) between F16, Q8_0 and Q4_K_M weights.")
    if q:
        common = [runs[f"{q}/{c}"]["common_share_lns"] for c in LNS if f"{q}/{c}" in runs]
        if common:
            out.append(f"**Common-mode share.** {min(common) * 100:.0f}-{max(common) * 100:.0f}% of the raw LNS logit "
                       f"error energy is a per-position constant shift, which leaves the probabilities unchanged.")
        early = [(c, first_share(runs[f"{q}/{c}"], "pos_kl_lns")) for c in LNS if c != "xlns32" and f"{q}/{c}" in runs]
        if early:
            r0 = runs[f"{q}/{early[0][0]}"]
            b, n = r0["pos_bins"], r0["pos_bin_n"]
            out.append(f"**Early tokens.** The first {b[1]} tokens of each prompt are {n[0] / sum(n) * 100:.0f}% of the "
                       f"positions but carry " + ", ".join(f"{v * 100:.0f}% ({c})" for c, v in early)
                       + f" of the arithmetic KL on {q}.")
        dh = [(c, runs[f"{q}/{c}"]["entropy"] - runs[f"{q}/{c}"]["entropy_quant"]) for c in LNS if f"{q}/{c}" in runs]
        if dh:
            out.append("**Confidence.** Entropy change from the arithmetic (nats, " + q + "): "
                       + ", ".join(f"{c} {v:+.3f}" for c, v in dh) + ".")
    return out


def per_model(d):
    runs = load(d)
    short = short_name(d)
    figs = os.path.join(d, "figures")
    any_run = next(iter(runs.values()))
    quants = [q for q in QUANTS if any(f"{q}/{c}" in runs for c in CONFIGS)]
    lossy = [q for q in quants if q != "F16"]
    focus = "Q4_K_M" if "Q4_K_M" in quants else quants[-1]
    out = []
    w = out.append

    w(f"# Weight quantization x LNS arithmetic: {os.path.basename(os.path.normpath(d))}\n")
    w(f"{any_run['positions']} scored positions over {len(any_run['prompt_kl_total'])} prompts. Truth: F32 arithmetic "
      f"with F16 weights (perplexity {any_run['ppl_truth']:.3f}). For a run with weights in format q, the logit error "
      f"splits exactly into\n")
    w("- `quant`: F32 arithmetic on q weights minus truth (what quantization alone does)")
    w("- `lns`: the run minus F32 arithmetic on q weights (what the arithmetic alone does)")
    w("- `total` = quant + lns, so total² = quant² + lns² + 2·cos·quant·lns\n")
    w("Softmax ignores a constant added to every logit of a position, so the decomposition is reported on "
      "**centered** logits (per-position mean removed); the raw numbers are kept in the tables. Relative errors are "
      "||d|| / ||truth logits||. `cos` is the cosine between the two error vectors: 0 = independent (they add in "
      "quadrature), > 0 = compounding, < 0 = cancelling; the interval is a 95% bootstrap over positions. `native` "
      "is stock llama.cpp on the CPU, which rounds activations to F16 / Q8 inside its dot products.\n")

    w("## Summary\n")
    for line in findings(runs):
        w(f"- {line}")
    w("")
    w("| weights | config | KL quant | KL lns | KL total | lns / quant | top-1 | top-5 | perplexity |")
    w("|---|---|---|---|---|---|---|---|---|")
    for q in quants:
        for c in CONFIGS:
            r = runs.get(f"{q}/{c}")
            if r:
                w(f"| {q} | {c} | {fk(r['kl_quant'])} | {fk(r['kl_lns'])} | {fk(r['kl_total'])} | "
                  f"{fmt_ratio(kl_ratio(r))} | {pct(r['top1_total'], 1)} | {pct(r['top5_total'], 1)} | {r['ppl']:.3f} |")
    w("")

    w("## 1. Error budget: which error dominates?\n")
    figure(w, plot.bar_chart(
        os.path.join(figs, "budget.svg"), f"{short}: arithmetic error relative to quantization error",
        "KL(F32 on q || run) / KL(truth || F32 on q), log scale; > 1 = the arithmetic hurts more than the weight format",
        CONFIGS, series_by_quant(runs, lossy, kl_ratio), "arithmetic KL / quantization KL", xlog=True,
        ref=[("1", 1.0)]), "budget", "error budget")
    w("Above 1 the arithmetic is the larger error and a better weight format cannot help; below 1 the weights "
      "dominate.\n")

    w("## 2. Do the two errors add independently?\n")
    figure(w, plot.bar_chart(
        os.path.join(figs, "cos.svg"), f"{short}: correlation of quantization and LNS errors",
        "cosine between the two centered logit error vectors: 0 = independent, > 0 = compounding, < 0 = cancelling",
        CONFIGS, series_by_quant(runs, lossy, lambda r: r["cos_quant_lns_c"]), "cosine", ref=[("0", 0.0)]),
        "cos", "cosine")
    figure(w, plot.bar_chart(
        os.path.join(figs, "quadrature.svg"), f"{short}: total error against the quadrature prediction",
        "||total|| / sqrt(||quant||^2 + ||lns||^2) - 1 on centered logits, in %: 0 = independent", CONFIGS,
        series_by_quant(runs, lossy, excess_c), "total error above the quadrature prediction (%)", ref=[("0", 0.0)]),
        "quadrature", "total vs quadrature")
    w("Centered logits (what softmax sees). `common` is the share of the raw LNS error energy that is a "
      "per-position constant; `top-32` repeats the cosine on the 32 most likely truth tokens of each position.\n")
    w("| weights | config | quant | lns | total | sqrt(q²+l²) | total / quadrature | cos [95% CI] | cos top-32 | cos raw | common |")
    w("|---|---|---|---|---|---|---|---|---|---|---|")
    for q in lossy:
        for c in CONFIGS:
            r = runs.get(f"{q}/{c}")
            if r:
                e = excess_c(r)
                w(f"| {q} | {c} | {pct(r['rel_quant_c'])} | {pct(r['rel_lns_c'])} | {pct(r['rel_total_c'])} | "
                  f"{pct(quad_c(r))} | {1 + e / 100 if e is not None else float('nan'):.3f} | {cos_ci(r)} | "
                  f"{r['cos_quant_lns_topk']:+.3f} | {r['cos_quant_lns']:+.3f} | {pct(r['common_share_lns'], 0)} |")
    w("")

    w("## 3. Is the effect on the output distribution additive?\n")
    pts = []
    for i, c in enumerate(CONFIGS):
        p = [(r["kl_quant"] + r["kl_lns"], r["kl_total"], q.split("_")[0])
             for q in lossy for r in [runs.get(f"{q}/{c}")] if r]
        if p:
            pts.append((c, CONFIG_SLOT[c], p))
    figure(w, plot.scatter(
        os.path.join(figs, "kl-additivity.svg"), f"{short}: KL of the combined error against the sum of its parts",
        "one point per config and lossy weight format (values in the table below); on the diagonal the KLs add",
        pts, "KL quant + KL lns", "KL total", xlog=True, ylog=True, label_top=0, diag=True),
        "kl-additivity", "KL additivity")
    w("| weights | config | KL quant | KL lns | sum | KL total | total / sum |")
    w("|---|---|---|---|---|---|---|")
    for q in lossy:
        for c in CONFIGS:
            r = runs.get(f"{q}/{c}")
            if r:
                a = kl_additivity(r)
                w(f"| {q} | {c} | {fk(r['kl_quant'])} | {fk(r['kl_lns'])} | {fk(r['kl_quant'] + r['kl_lns'])} | "
                  f"{fk(r['kl_total'])} | {a if a is not None else float('nan'):.3f} |")
    w("")

    w("## 4. Does the arithmetic error depend on the weight format?\n")
    figure(w, plot.bar_chart(
        os.path.join(figs, "lns-by-format.svg"), f"{short}: arithmetic error on each weight format",
        "relative centered logit error of the run against F32 arithmetic on the same weights (%, log scale)", CONFIGS,
        series_by_quant(runs, quants, lambda r: r["rel_lns_c"] * 100), "arithmetic error (%)", xlog=True),
        "lns-by-format", "arithmetic error by weight format")
    w("Flat rows mean the arithmetic error does not depend on the weight precision. `native` is expected to grow "
      "with the format, because ggml quantizes its activations to match Q8_0 / Q4_K weights.\n")
    w("| config | " + " | ".join(f"{q} lns / KL" for q in quants) + " | spread |")
    w("|---|" + "---|" * (len(quants) + 1))
    for c in CONFIGS:
        cells, vals = [], []
        for q in quants:
            r = runs.get(f"{q}/{c}")
            cells.append(f"{pct(r['rel_lns_c'])} / {fk(r['kl_lns'])}" if r else "-")
            if r:
                vals.append(r["rel_lns_c"])
        spread = (max(vals) - min(vals)) / (sum(vals) / len(vals)) if len(vals) > 1 and sum(vals) > 0 else 0
        w(f"| {c} | " + " | ".join(cells) + f" | {spread * 100:.1f}% |")
    w("")

    w(f"## 5. Where does the error concentrate? ({focus})\n")
    bins = any_run["pos_bins"]
    xs = [(a + b) / 2 for a, b in zip(bins, bins[1:])] + [bins[-1] * 1.125]
    lines = []
    for c in CONFIGS:
        r = runs.get(f"{focus}/{c}")
        if r:
            lines.append((c, CONFIG_SLOT[c], list(zip(xs, r["pos_kl_lns"]))))
    rq = runs.get(f"{focus}/base")
    if rq and focus != "F16":
        lines.append((f"{focus} weights", 6, list(zip(xs, rq["pos_kl_quant"]))))
    figure(w, plot.line_chart(
        os.path.join(figs, "kl-position.svg"), f"{short}: error against position in the prompt ({focus})",
        "mean KL per position bin; the arithmetic of each config, and the quantization of the weights",
        lines, f"token position (middle of each bin; the last bin is {bins[-1]} and later)", "mean KL", xlog=True,
        ylog=True, xbase=2, xticks=xs), "kl-position", "KL by position")
    tails = [(name, s, [runs[f"{focus}/{c}"][f"kl_lns_{name}"] if f"{focus}/{c}" in runs else None for c in CONFIGS])
             for name, s in PCTS]
    figure(w, plot.bar_chart(
        os.path.join(figs, "kl-tail.svg"), f"{short}: spread of the arithmetic error over positions ({focus})",
        "percentiles of the per-position KL(F32 on q || run), log scale; a long tail means rare bad tokens",
        CONFIGS, tails, "per-position KL", xlog=True), "kl-tail", "KL tail")
    first = f"share in pos {bins[0]}-{bins[1] - 1}"
    w("| config | " + " | ".join(f"pos {b}+" for b in bins) + f" | {first} | p50 | p90 | p99 | max | max / mean |")
    w("|---|" + "---|" * (len(bins) + 6))
    for c in CONFIGS:
        r = runs.get(f"{focus}/{c}")
        if r:
            w(f"| {c} | " + " | ".join(fk(v) for v in r["pos_kl_lns"]) + f" | {pct(first_share(r, 'pos_kl_lns'), 0)}"
              f" | {fk(r['kl_lns_p50'])} | {fk(r['kl_lns_p90'])} | {fk(r['kl_lns_p99'])} | {fk(r['kl_lns_max'])} | "
              f"{r['kl_lns_max'] / r['kl_lns'] if r['kl_lns'] > 0 else 0:.1f} |")
    if rq and focus != "F16":
        w(f"| {focus} weights | " + " | ".join(fk(v) for v in rq["pos_kl_quant"]) +
          f" | {pct(first_share(rq, 'pos_kl_quant'), 0)} | - | - | - | - | - |")
    n = any_run["pos_bin_n"]
    w(f"| positions | " + " | ".join(f"{v:.0f}" for v in n) + f" | {pct(n[0] / sum(n), 0)} of all | | | | | |")
    w("")
    w(f"`{first}` is the share of the run's total KL that comes from the first {bins[1]} tokens of each prompt; "
      f"compare it with the share of positions in the last row.\n")
    w("Per prompt (KL of the arithmetic, one column per prompt; `cv` = standard deviation / mean):\n")
    n_prompts = len(any_run["prompt_kl_lns"]) if "prompt_kl_lns" in any_run else 0
    w("| config | " + " | ".join(f"p{i + 1}" for i in range(n_prompts)) + " | cv |")
    w("|---|" + "---|" * (n_prompts + 1))
    for c in CONFIGS:
        r = runs.get(f"{focus}/{c}")
        if r:
            v = r["prompt_kl_lns"]
            m = sum(v) / len(v)
            sd = math.sqrt(sum((x - m) ** 2 for x in v) / len(v))
            w(f"| {c} | " + " | ".join(fk(x) for x in v) + f" | {sd / m if m > 0 else 0:.2f} |")
    w("")

    w("## 6. Does the arithmetic change the model's confidence?\n")
    figure(w, plot.bar_chart(
        os.path.join(figs, "entropy.svg"), f"{short}: change in prediction entropy from the arithmetic",
        "mean entropy of the run minus F32 arithmetic on the same weights (nats); > 0 = flatter, less confident",
        CONFIGS, series_by_quant(runs, quants, lambda r: r["entropy"] - r["entropy_quant"]), "entropy change (nats)",
        ref=[("0", 0.0)]), "entropy", "entropy change")
    w("`gain` is the part of the arithmetic error that is a rescaling of the centered logits (negative = logits "
      "shrink, like a higher softmax temperature) and `scale share` the fraction of the error energy it explains.\n")
    w("| weights | config | entropy truth | entropy F32 on q | entropy run | gain | scale share |")
    w("|---|---|---|---|---|---|---|")
    for q in quants:
        for c in CONFIGS:
            r = runs.get(f"{q}/{c}")
            if r:
                w(f"| {q} | {c} | {r['entropy_truth']:.3f} | {r['entropy_quant']:.3f} | {r['entropy']:.3f} | "
                  f"{r['gain_lns']:+.4f} | {pct(r['scale_share_lns'], 1)} |")
    w("")
    return "\n".join(out)


def summary(results):
    models = sorted(d for d in os.listdir(results) if os.path.isfile(os.path.join(results, d, "runs.jsonl")))
    data = [(m, short_name(m), load(os.path.join(results, m))) for m in models]
    figs = os.path.join(results, "figures")
    q = "Q4_K_M"
    out = []
    w = out.append
    w("# Weight quantization x LNS arithmetic: both models\n")
    w("Cross-model view of the per-model reports (" +
      ", ".join(f"[{s}]({m}/REPORT.md)" for m, s, _ in data) + "). Figures use the Q4_K_M weights.\n")

    def model_series(key):
        return [(s, MODEL_SLOT[i % len(MODEL_SLOT)],
                 [key(runs[f"{q}/{c}"]) if f"{q}/{c}" in runs else None for c in CONFIGS])
                for i, (_, s, runs) in enumerate(data)]

    w("## Findings\n")
    for _, s, runs in data:
        w(f"### {s}\n")
        for line in findings(runs):
            w(f"- {line}")
        w("")
    w("## Error budget\n")
    figure(w, plot.bar_chart(
        os.path.join(figs, "budget-models.svg"), "Arithmetic error relative to Q4_K_M quantization error",
        "KL(F32 on Q4_K_M || run) / KL(truth || F32 on Q4_K_M), log scale", CONFIGS, model_series(kl_ratio),
        "arithmetic KL / quantization KL", xlog=True, ref=[("1", 1.0)]), "budget-models", "error budget")
    w("## Independence\n")
    figure(w, plot.bar_chart(
        os.path.join(figs, "cos-models.svg"), "Correlation of quantization and LNS errors, Q4_K_M",
        "cosine between the two centered logit error vectors: 0 = independent", CONFIGS,
        model_series(lambda r: r["cos_quant_lns_c"]), "cosine", ref=[("0", 0.0)]), "cos-models", "cosine")
    w("## Confidence\n")
    figure(w, plot.bar_chart(
        os.path.join(figs, "entropy-models.svg"), "Change in prediction entropy from the arithmetic, Q4_K_M",
        "mean entropy of the run minus F32 arithmetic on the same weights (nats)", CONFIGS,
        model_series(lambda r: r["entropy"] - r["entropy_quant"]), "entropy change (nats)", ref=[("0", 0.0)]),
        "entropy-models", "entropy change")
    head = " | ".join(f"{s} lns / quant | {s} cos [95% CI] | {s} total / quadrature | {s} entropy change"
                      for _, s, _ in data)
    w("| config | " + head + " |")
    w("|---|" + "---|" * (4 * len(data)))
    for c in CONFIGS:
        cells = []
        for _, _, runs in data:
            r = runs.get(f"{q}/{c}")
            if r:
                e = excess_c(r)
                cells += [fmt_ratio(kl_ratio(r)), cos_ci(r), f"{1 + e / 100 if e is not None else float('nan'):.3f}",
                          f"{r['entropy'] - r['entropy_quant']:+.3f}"]
            else:
                cells += ["-"] * 4
        w(f"| {c} | " + " | ".join(cells) + " |")
    w("")
    return "\n".join(out)


def main():
    if sys.argv[1] == "--summary":
        print(summary(sys.argv[2]))
    else:
        print(per_model(sys.argv[1]))


if __name__ == "__main__":
    main()
