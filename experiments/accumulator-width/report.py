#!/usr/bin/env python3

import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import runlib  # noqa: E402
import plot  # noqa: E402

WIDTHS = [7, 9, 11, 13, 15, 23]
TABLES = ["truncated", "rounded"]
MODEL_SLOT = [0, 7]
HERE = os.path.dirname(os.path.abspath(__file__))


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
        w(f"## Conversion {table}\n")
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

    w("## Derived figures\n")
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
