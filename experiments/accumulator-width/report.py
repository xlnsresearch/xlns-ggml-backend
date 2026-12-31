#!/usr/bin/env python3

import glob
import math
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import runlib  # noqa: E402
import plot  # noqa: E402

WIDTHS = [7, 9, 11, 13, 15, 23]
TABLES = ["truncated", "rounded"]
MODEL_SLOT = [0, 7]
HERE = os.path.dirname(os.path.abspath(__file__))
STALL = {f: 2 ** (f + 1) / math.log(2) for f in WIDTHS}
WIKI = [(f"xlns16, LNS sum F = {f} ({f + 9} bits)", f"rounded/F{f}") for f in WIDTHS]
WIKI += [(f"xlns16 truncated, LNS sum F = {f} ({f + 9} bits)", f"truncated/F{f}") for f in (7, 13)]
WIKI += [(f"bfloat16, float sum F = {f} ({f + 9} bits)", f"bf16-F{f}") for f in (7, 11, 13, 23)]


def mean(v):
    return sum(v) / len(v)


def interval(stat, n, reps=4000):
    g = random.Random(1)
    v = sorted(stat([g.randrange(n) for _ in range(n)]) for _ in range(reps))
    return v[int(0.025 * reps)], v[int(0.975 * reps)]


def kl_stat(rows):
    return lambda idx: mean([rows[i]["kl"] for i in idx])


def rise_stat(rows):
    return lambda idx: 100 * (math.exp(mean([rows[i]["nll"] - rows[i]["nll_ref"] for i in idx])) - 1)


def load_wiki(root, names):
    out = {}
    for n in names:
        runs = {}
        for r in runlib.load_jsonl(os.path.join(root, n, "wikitext.jsonl")):
            runs.setdefault(r["id"], {})[r["window"]] = r
        if runs:
            out[n] = {k: [v[i] for i in sorted(v)] for k, v in runs.items()}
    return out


def wiki_section(root, wiki):
    w = print
    first = next(iter(next(iter(wiki.values())).values()))
    n, size = len(first), first[0]["positions"]
    w("## WikiText-2\n")
    w(f"{n} windows of {size} tokens spread evenly over the test set, {n * size} positions per model, every position scored. "
      "Brackets are 95% intervals from resampling the windows. Perplexity is the change from F32 on the same windows.\n")
    made = plot.line_chart(os.path.join(root, "figures", "wikitext-kl.svg"), "Error against accumulator width, WikiText-2",
                           "KL from F32; conversion rounded to nearest",
                           [(f"{short(m)} {label}", slot + 3 * i, [(f, mean([r["kl"] for r in runs[key.format(f)]])) for f in fs if key.format(f) in runs])
                            for i, (m, runs) in enumerate(wiki.items())
                            for label, slot, key, fs in (("LNS", 0, "rounded/F{}", WIDTHS), ("bfloat16", 1, "bf16-F{}", (7, 11, 13, 23)))],
                           "accumulator fraction bits F", "KL (nats)", ylog=True, xticks=WIDTHS)
    if made:
        w("![KL by accumulator width on WikiText-2](figures/wikitext-kl.svg)\n")
    for m, runs in wiki.items():
        ref = math.exp(mean([r["nll_ref"] for r in next(iter(runs.values()))]))
        w(f"### {short(m)} (F32 perplexity {ref:.2f})\n")
        w("| values and accumulator | KL | top-1 | perplexity change |")
        w("|---|---|---|---|")
        for label, rid in WIKI:
            rows = runs.get(rid)
            if not rows:
                continue
            everything = range(len(rows))
            k, p = kl_stat(rows), rise_stat(rows)
            kl, kh = interval(k, len(rows))
            pl, ph = interval(p, len(rows))
            w(f"| {label} | {k(everything):.5f} [{kl:.5f}, {kh:.5f}] | {100 * mean([r['top1'] for r in rows]):.1f}% | "
              f"{p(everything):+.2f}% [{pl:+.2f}, {ph:+.2f}] |")
        w("")
    w("Paired differences in KL on the same windows (positive means the first is worse):\n")
    w("| | " + " | ".join(short(m) for m in wiki) + " |")
    w("|---|" + "---|" * len(wiki))
    pairs = [("LNS F = 11 - LNS F = 23", "rounded/F11", "rounded/F23"), ("LNS F = 13 - LNS F = 23", "rounded/F13", "rounded/F23"),
             ("LNS F = 7 - bfloat16 F = 7", "rounded/F7", "bf16-F7"), ("LNS F = 13 - bfloat16 F = 13", "rounded/F13", "bf16-F13"),
             ("LNS F = 13 - bfloat16 F = 23", "rounded/F13", "bf16-F23")]
    for label, a, b in pairs:
        cells = []
        for runs in wiki.values():
            if a not in runs or b not in runs:
                cells.append("-")
                continue
            d = [{"kl": x["kl"] - y["kl"]} for x, y in zip(runs[a], runs[b])]
            lo, hi = interval(kl_stat(d), len(d))
            cells.append(f"{mean([x['kl'] for x in d]):+.5f} [{lo:+.5f}, {hi:+.5f}]")
        w(f"| {label} | " + " | ".join(cells) + " |")
    w("")


def rule_section(root):
    w = print
    rows = runlib.load_jsonl(os.path.join(root, "length-rule.jsonl"))
    if not rows:
        return
    measured = {r["K"]: 100 * r["acc"]["bias"] for r in runlib.load_jsonl(os.path.join(HERE, "..", "dot-product-scaling", "results", "synth.jsonl"))
                if r["config"] == "base" and r["dist"] == "positive"}
    sim = {(r["dist"], r["format"], r["F"], r["K"]): 100 * r["bias"] for r in rows}
    w("## Length rule\n")
    w("Once the sum of K positive terms is more than 2^(F+1)/ln 2 times a new term, that term rounds away. "
      "Call that length K_s. Bias of a simulated sum of |N(0,1)| x |N(0,1)|, with an adder that rounds to nearest, in percent of the exact sum. "
      "The measured column is the xlns16 backend, from dot-product-scaling.\n")
    cols = [("lns", f) for f in (7, 9, 11, 13, 15)] + [("float", 7), ("float", 13)]
    w("| K | measured F = 7 | " + " | ".join(f"{'LNS' if a == 'lns' else 'float'} F = {f}" for a, f in cols) + " |")
    w("|---|---|" + "---|" * len(cols))
    for k in sorted({key[3] for key in sim}):
        w(f"| {k} | {f'{measured[k]:.2f}' if k in measured else '-'} | " + " | ".join(f"{sim[('positive', a, f, k)]:.2f}" for a, f in cols) + " |")
    w("\nK_s: " + ", ".join(f"{STALL[f]:.0f} for F = {f}" for f in (7, 9, 11, 13, 15)) + ".\n")
    series = [(f"F = {f}", i, [(k / STALL[f], -b) for (d, a, g, k), b in sorted(sim.items()) if (d, a, g) == ("positive", "lns", f) and 0.04 < k / STALL[f] < 50])
              for i, f in enumerate((7, 9, 11, 13))]
    if plot.line_chart(os.path.join(root, "figures", "length-rule.svg"), "Loss of a positive LNS sum against its scaled length",
                       "Each F is one curve; they overlap when K is divided by K_s", series, "K / K_s", "sum lost (%)", xlog=True):
        w("![Loss against scaled length](figures/length-rule.svg)\n")


def reference_section(root):
    rows = runlib.load_jsonl(os.path.join(root, "reference.jsonl"))
    if not rows:
        return
    w = print
    w("## Reference check\n")
    w("The WikiText-2 reference and the bfloat16 runs use the same kernels with F32 or bfloat16 values. "
      "Here the F32 version is compared with stock llama.cpp on the CPU, on the 7 prompts.\n")
    w("| model | KL | top-1 | relative logit error |")
    w("|---|---|---|---|")
    for r in rows:
        w(f"| {short(r['model'])} | {r['kl']:.2e} | {100 * r['top1']:.1f}% | {r['logit_rel']:.2e} |")
    w("")


def short(name):
    return name.split("-Instruct")[0]


def rise(r):
    return 100 * (r["ppl"] / r["ppl_ref"] - 1)


def quant_kl(name):
    base = name.rsplit("-Q4_K_M", 1)[0]
    rows = runlib.load_jsonl(os.path.join(HERE, "..", "quant-lns", "results", base, "runs.jsonl"))
    for r in rows:
        if r["quant"] == "Q4_K_M":
            return r["kl_quant"]
    return None


def main():
    root = sys.argv[1]
    models = {os.path.basename(os.path.dirname(p)): {r["id"]: r for r in runlib.load_jsonl(p)}
              for p in sorted(glob.glob(os.path.join(root, "*", "runs.jsonl")), reverse=True)}
    w = print
    w("# Accumulator width: how many fraction bits does the LNS running sum need?\n")
    w("Every value, product and other operation is xlns16 (F = 7). Only the running sum inside each reduction "
      "(mat-mul dot products, the softmax sum, the RMS-norm sum of squares) uses F fraction bits, so its width is F + 9 bits. "
      "F = 7 is the `base` mode, F = 23 is `sum32`.\n")
    wiki = load_wiki(root, models)
    if wiki:
        wiki_section(root, wiki)
    rule_section(root)
    w("## Short prompts\n")
    first = [next(iter(runs.values())) for runs in models.values()]
    w("Reference: F32 arithmetic on the same Q4_K_M weights, dequantized. Metrics are averaged over every position of the "
      f"7 op-sensitivity prompts ({', '.join(str(r['positions']) + ' positions for ' + short(n) for n, r in zip(models, first))}).\n")

    made = plot.line_chart(os.path.join(root, "figures", "kl-by-width.svg"), "Error against accumulator width",
                           "KL from F32, everything else xlns16, conversion rounded to nearest",
                           [(short(n), MODEL_SLOT[i % 2], [(f, runs[f"rounded/F{f}"]["kl"]) for f in WIDTHS if f"rounded/F{f}" in runs])
                            for i, (n, runs) in enumerate(models.items())],
                           "accumulator fraction bits F", "KL (nats)", ylog=True, xticks=WIDTHS)
    if made:
        w("![KL by accumulator width](figures/kl-by-width.svg)\n")

    notes = {"rounded": "The float to xlns16 conversion table rounds to nearest.",
             "truncated": "The table shipped in xlnscpp, which truncates."}
    for table in reversed(TABLES):
        w(f"### Conversion {table}\n")
        w(notes[table] + "\n")
        w("| accumulator | " + " | ".join(f"{short(n)} KL | {short(n)} top-1 | {short(n)} perplexity" for n in models) + " |")
        w("|---|" + "---|---|---|" * len(models))
        rows = [(f"F = {f} ({f + 9} bits)", f"{table}/F{f}") for f in WIDTHS]
        rows.append(("F = 7, RMS norm alone at F = 23", f"{table}/F7-rms_norm-F23"))
        for label, rid in rows:
            cells = []
            for runs in models.values():
                r = runs.get(rid)
                cells += [f"{r['kl']:.4f}", f"{100 * r['top1']:.1f}%", f"{r['ppl']:.3f} ({rise(r):+.2f}%)"] if r else ["-"] * 3
            w(f"| {label} | " + " | ".join(cells) + " |")
        w("")

    w("### Derived figures\n")
    w("| | " + " | ".join(short(n) for n in models) + " |")
    w("|---|" + "---|" * len(models))

    def row(label, fn):
        cells = []
        for n, runs in models.items():
            try:
                cells.append(fn(n, runs))
            except (KeyError, TypeError):
                cells.append("-")
        w(f"| {label} | " + " | ".join(cells) + " |")

    row("KL of Q4_K_M quantization alone (quant-lns)", lambda n, r: f"{quant_kl(n):.4f}")
    row("that KL / KL at F = 13, rounded", lambda n, r: f"{quant_kl(n) / r['rounded/F13']['kl']:.0f}x")
    row("KL at F = 7 / KL at F = 13, rounded", lambda n, r: f"{r['rounded/F7']['kl'] / r['rounded/F13']['kl']:.0f}x")
    row("KL truncated / rounded at F = 23", lambda n, r: f"{r['truncated/F23']['kl'] / r['rounded/F23']['kl']:.0f}x")
    row("base KL removed by widening RMS norm alone, rounded",
        lambda n, r: f"{100 * (1 - r['rounded/F7-rms_norm-F23']['kl'] / r['rounded/F7']['kl']):.0f}%")
    w("\nThe quant-lns models were quantized from F16 there, so their Q4_K_M weights are not byte-identical to the ones used here.\n")

    reference_section(root)
    adders = runlib.load_jsonl(os.path.join(root, "adders.jsonl"))
    if adders:
        w("## Adder check\n")
        w("Random additions through xlnscpp on the CPU and xlnscuda on the GPU. Errors are in units of the last place of each F.\n")
        w("| F | additions | CPU/GPU mismatches | same-sign rms | same-sign bias | opposite-sign rms |")
        w("|---|---|---|---|---|---|")
        for r in adders:
            w(f"| {r['F']} | {r['additions']} | {r['mismatches']} | {r['same_rms_ulp']:.3f} | {r['same_bias_ulp']:+.3f} | {r['opposite_rms_ulp']:.3f} |")
        w("")


if __name__ == "__main__":
    main()
