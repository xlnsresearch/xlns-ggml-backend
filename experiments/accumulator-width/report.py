#!/usr/bin/env python3

import glob
import math
import os
import random
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import runlib  # noqa: E402
from figures import ML, PW, MR, Panel, decades, save  # noqa: E402

WIDTHS = [7, 9, 11, 13, 15, 23]
RULE = [7, 9, 11, 13, 15]
FLOATS = [7, 11, 13, 23]
NEAREST = [9, 11, 13]
TABLES = ["rounded", "truncated"]
RAMP = {7: "o1", 9: "o2", 11: "o3", 13: "o4", 15: "o5"}
DETAIL = [(7, "o1"), (9, "o3"), (13, "o5")]
STALL = {f: 2 ** (f + 1) / math.log(2) for f in WIDTHS}
SHAPE = {"SmolLM2-135M": (576, 1536), "Qwen2.5-0.5B": (896, 4864)}
CONTEXT = 512
OPS = [("mul_mat", "mat-mul"), ("soft_max", "softmax"), ("rms_norm", "RMS norm")]
WIKI = [(f"xlns16, LNS sum, F = {f} ({f + 9} bits)", f"rounded/F{f}") for f in WIDTHS]
WIKI += [(f"xlns16, LNS sum, exact adder, F = {f} ({f + 9} bits)", f"nearest/F{f}") for f in NEAREST]
WIKI += [(f"xlns16 truncated, LNS sum, F = {f} ({f + 9} bits)", f"truncated/F{f}") for f in (7, 13)]
WIKI += [(f"bfloat16, float sum, F = {f} ({f + 9} bits)", f"bf16-F{f}") for f in FLOATS]
w = print


def short(name):
    return name.split("-Instruct")[0]


def mean(v):
    return sum(v) / len(v)


def interval(stat, n, reps=4000):
    g = random.Random(1)
    v = sorted(stat([g.randrange(n) for _ in range(n)]) for _ in range(reps))
    return v[int(0.025 * reps)], v[int(0.975 * reps)]


def estimate(values, transform=lambda v: v):
    lo, hi = interval(lambda idx: transform(mean([values[i] for i in idx])), len(values))
    return transform(mean(values)), lo, hi


def percent(v):
    return 100 * (math.exp(v) - 1)


def kl(rows):
    return estimate([r["kl"] for r in rows])


def rise(rows):
    return estimate([r["nll"] - r["nll_ref"] for r in rows], percent)


def load_wiki(root, names):
    out = {}
    for n in names:
        runs = {}
        for r in runlib.load_jsonl(os.path.join(root, n, "wikitext.jsonl")):
            runs.setdefault(r["id"], {})[r["window"]] = r
        out[n] = {k: [v[i] for i in sorted(v)] for k, v in runs.items()}
    return out


def header(first, names):
    w(f"| {first} | " + " | ".join(names) + " |")
    w("|---|" + "---|" * len(names))


def picture(name, alt):
    w(f"![{alt}](figures/{name}.svg)\n")


BITS = [(f + 9, str(f + 9)) for f in WIDTHS]


def main_section(root, wiki):
    first = next(iter(next(iter(wiki.values())).values()))
    n, size = len(first), first[0]["positions"]
    w("## 1. How wide must the sum be?\n")
    w(f"WikiText-2, {n} windows of {size} tokens spread evenly over the test set: {n * size} positions per model, every position scored. "
      "Brackets are 95% intervals from resampling the windows. Perplexity is the change from F32 on the same windows. "
      "The exact adder rows replace the table adder of xlnscpp by one that rounds every sum to nearest (`nearest-add.h`). The bfloat16 rows run the same kernels with bfloat16 values and a float accumulator.\n")
    def make(height):
        panels = []
        for m, runs in wiki.items():
            p = Panel(short(m), "accumulator width (bits)", "KL from F32 (nats)", (16, 32), (5e-4, 1), BITS, decades(-3, 0), ylog=True, height=height)
            p.rule(22, "22 bits", vertical=True, anchor="start")
            for key, fs, color, mark in (("bf16-F{}", FLOATS, "orange", "square"), ("nearest/F{}", NEAREST, "aqua", "triangle"), ("rounded/F{}", WIDTHS, "blue", "circle")):
                est = [(f + 9, kl(runs[key.format(f)])) for f in fs]
                p.line([(b, e[0]) for b, e in est], color)
                for b, e in est:
                    p.interval(b, e[1], e[2], color)
                    p.dot(b, e[0], color, mark)
            panels.append(p)
        return panels

    legend = [("LNS, xlnscpp adder", "blue", "both"), ("LNS, exactly rounding adder", "aqua", "triangle"), ("bfloat16 values, float sum", "orange", "square")]
    drop = sorted(kl(runs["rounded/F7"])[0] / kl(runs["rounded/F13"])[0] for runs in wiki.values())
    save(root, "kl-by-width", make, legend, f"The error falls {drop[0]:.0f} to {drop[1]:.0f} times between a 16-bit and a 22-bit LNS sum, then stops falling",
         "WikiText-2, 12,288 positions per model. The 95% intervals are no larger than the markers, or just visible behind them.")
    picture("kl-by-width", "KL from F32 against accumulator width for both models, LNS and bfloat16")

    order = [11, 13, 15, 23]
    def make(height):
        panels = []
        for m, runs in wiki.items():
            p = Panel(short(m), "accumulator width (bits)", "perplexity above F32 (%)", (0.6, 4.4), (-0.2, 1.3),
                      [(i + 1, str(f + 9)) for i, f in enumerate(order)], [(v / 4, f"{v / 4:g}") for v in range(0, 5)], height=height)
            p.rule(1, "1%")
            for key, fs, color, mark, dx in (("rounded/F{}", order, "blue", "circle", -11), ("nearest/F{}", [11, 13], "aqua", "triangle", 0), ("bf16-F{}", [11, 13, 23], "orange", "square", 11)):
                for f in fs:
                    e = rise(runs[key.format(f)])
                    p.interval(order.index(f) + 1, e[1], e[2], color, dx)
                    p.dot(order.index(f) + 1, e[0], color, mark, dx)
            panels.append(p)
        return panels

    worst = ["%.1f%% and %.1f%%" % tuple(rise(runs[f"rounded/F{f}"])[0] for f in (7, 9)) for runs in wiki.values()]
    save(root, "perplexity-by-width", make, [(a, c, {"both": "dot"}.get(k, k + "-only")) for a, c, k in legend],
         "Which widths keep the perplexity within 1% of F32",
         "WikiText-2, 95% intervals. Off the scale at 16 and 18 bits (LNS): " + ", ".join(f"{short(m)} {v}" for m, v in zip(wiki, worst)) + ".")
    picture("perplexity-by-width", "Perplexity above F32 with 95% intervals against accumulator width")

    for label, key, fs in (("xlnscpp's adder", "rounded/F{}", WIDTHS), ("the exactly rounding adder", "nearest/F{}", NEAREST), ("bfloat16", "bf16-F{}", FLOATS)):
        good = [f for f in fs if all(rise(runs[key.format(f)])[2] < 1 for runs in wiki.values())]
        w(f"- Narrowest width tested whose perplexity interval stays below 1% on both models, with {label}: **{good[0] + 9} bits**.")
    w("")
    for m, runs in wiki.items():
        ref = math.exp(mean([r["nll_ref"] for r in runs["rounded/F7"]]))
        w(f"### {short(m)} (F32 perplexity {ref:.2f})\n")
        w("| values and accumulator | KL | top-1 | perplexity change |")
        w("|---|---|---|---|")
        for label, rid in WIKI:
            k, p = kl(runs[rid]), rise(runs[rid])
            w(f"| {label} | {k[0]:.5f} [{k[1]:.5f}, {k[2]:.5f}] | {100 * mean([r['top1'] for r in runs[rid]]):.1f}% | "
              f"{p[0]:+.2f}% [{p[1]:+.2f}, {p[2]:+.2f}] |")
        w("")
    w("Paired differences in KL on the same windows (positive means the first is worse; an interval that contains 0 means no measurable difference):\n")
    header("", [short(m) for m in wiki])
    for label, a, b in (("LNS 20 bits - LNS 32 bits", "rounded/F11", "rounded/F23"), ("LNS 22 bits - LNS 32 bits", "rounded/F13", "rounded/F23"),
                        ("LNS 18 bits, xlnscpp adder - exact adder", "rounded/F9", "nearest/F9"), ("LNS 20 bits, xlnscpp adder - exact adder", "rounded/F11", "nearest/F11"),
                        ("LNS 22 bits, xlnscpp adder - exact adder", "rounded/F13", "nearest/F13"), ("LNS 20 bits, exact adder - LNS 32 bits", "nearest/F11", "rounded/F23"),
                        ("LNS 16 bits - bfloat16 with 16 bits", "rounded/F7", "bf16-F7"), ("LNS 22 bits - bfloat16 with 22 bits", "rounded/F13", "bf16-F13")):
        cells = [estimate([x["kl"] - y["kl"] for x, y in zip(runs[a], runs[b])]) for runs in wiki.values()]
        w(f"| {label} | " + " | ".join(f"{e:+.5f} [{lo:+.5f}, {hi:+.5f}]" for e, lo, hi in cells) + " |")
    w("\nKL in windows where each width is worse than 32 bits:\n")
    header("", [short(m) for m in wiki])
    for f in (11, 13, 15):
        w(f"| {f + 9} bits | " + " | ".join(f"{sum(x['kl'] > y['kl'] for x, y in zip(r[f'rounded/F{f}'], r['rounded/F23']))} of {n}" for r in wiki.values()) + " |")
    w("")


def rule_section(root):
    sim = {(r["dist"], r["format"], r["F"], r["K"]): -100 * r["bias"] for r in runlib.load_jsonl(os.path.join(root, "length-rule.jsonl"))}
    got = {(r["id"], r["dist"], r["K"]): r for r in runlib.load_jsonl(os.path.join(root, "sums.jsonl"))}
    loss = {(f, k): -100 * r["acc"]["bias"] for (rid, d, k), r in got.items() if d == "positive" and rid.startswith("lns-F") for f in [int(rid[5:])]}
    ks = sorted({k for _, k in loss})
    longest = max(s[1] for s in SHAPE.values())
    w("## 2. Why: the length rule\n")
    w("When a sum of positive terms is more than 2^(F+1)/ln 2 times larger than the next term, that term changes the logarithm by less than half a "
      "unit in the last place and is lost. For equal terms this happens after K_s = 2^(F+1)/ln 2 of them. "
      "Points are sums of |N(0,1)| x |N(0,1)| done by the backend's own mat-mul on the GPU; lines are a simulation with an adder that rounds to nearest.\n")
    floor = 0.05
    lx = [(16, "16"), (128, "128"), (1024, "1K"), (8192, "8K"), (65536, "64K")]
    ly = [(0.1, "0.1"), (1, "1"), (10, "10"), (100, "100")]
    def make(height):
        a = Panel("(a) Against length", "terms in the sum, K", "sum lost (%)", (16, 65536), (floor, 130), lx, ly, xlog=True, ylog=True, height=height)
        b = Panel("(b) Against length / K_s", "K / K_s", "sum lost (%)", (0.05, 200), (floor, 130), [(0.1, "0.1"), (1, "1"), (10, "10"), (100, "100")], ly, xlog=True, ylog=True, height=height)
        a.rule(longest, "longest sum", vertical=True)
        b.rule(1, "K = K_s", vertical=True)
        for f in RULE:
            curve = [(k, sim[("positive", "lns", f, k)]) for k in ks if sim[("positive", "lns", f, k)] > floor]
            a.line(curve, RAMP[f])
            b.line([(k / STALL[f], v) for k, v in curve if 0.05 <= k / STALL[f]], RAMP[f])
            for k in ks:
                if loss[(f, k)] > floor and k / STALL[f] >= 0.05:
                    a.dot(k, loss[(f, k)], RAMP[f])
                    b.dot(k / STALL[f], loss[(f, k)], RAMP[f])
        panels = [a, b]
        return panels

    save(root, "length-rule", make, [(f"{f + 9} bits", RAMP[f], "both") for f in RULE],
         "Every width loses the same share of a positive sum at the same K / K_s",
         f"Points measured on the backend, lines simulated. The longest sum in these models has {longest:,} terms.")
    picture("length-rule", "Share of a positive sum lost against its length, and against length divided by K_s")
    w("Share of the positive sum lost, measured on the backend (simulated), in percent:\n")
    header("K", [f"{f + 9} bits" for f in RULE])
    for k in ks:
        w(f"| {k} | " + " | ".join(f"{loss[(f, k)]:.2f} ({sim[('positive', 'lns', f, k)]:.2f})" for f in RULE) + " |")
    w("| **K_s** | " + " | ".join(f"**{STALL[f]:.0f}**" for f in RULE) + " |")
    worst = max((abs(loss[(f, k)] - sim[("positive", "lns", f, k)]), f, k) for f in RULE for k in ks)
    w(f"\nLargest gap between measurement and simulation: {worst[0]:.2f} points ({worst[1] + 9} bits, K = {worst[2]}).\n")
    w("bfloat16 behaves the same way. Loss of the same sums with a float accumulator, measured: " +
      "; ".join(f"{f + 9} bits " + ", ".join(f"{-100 * got[(f'bf16-F{f}', 'positive', k)]['acc']['bias']:.2f}% at K = {k}" for k in (1024, 4096, 16384)) for f in (7, 13)) + ".\n")
    w("What the rule says about these models. Each entry is K / K_s, and in brackets the loss measured at the next power of two at or above K. "
      "It is a worst case for mat-mul, whose terms have mixed signs; the RMS-norm and softmax sums really are all positive.\n")
    header("sum", [f"{f + 9} bits" for f in RULE])
    for m, (hidden, ffn) in SHAPE.items():
        for what, k in ((f"RMS norm, K = {hidden}", hidden), (f"mat-mul, K = {ffn}", ffn)):
            up = 2 ** math.ceil(math.log2(k))
            w(f"| {m}, {what} | " + " | ".join(f"{k / STALL[f]:.2f} ({loss[(f, up)]:.2f}%)" for f in RULE) + " |")
    w(f"| softmax, K = {CONTEXT} | " + " | ".join(f"{CONTEXT / STALL[f]:.2f} ({loss[(f, CONTEXT)]:.2f}%)" for f in RULE) + " |")
    w("")
    signed = {(kind, f, k): 100 * got[(f"{kind}-F{f}", "signed", k)]["acc"]["rel_l2"] for kind, fs in (("lns", WIDTHS), ("nearest", NEAREST)) for f in fs for k in ks}
    w("### Mixed signs: the adder matters as much as the width\n")
    w("Most mat-mul sums have mixed signs. There is no stalling then, and rounding errors should average out, so the relative error should grow like the square root of K "
      "and shrink 4 times for every 2 bits. It does with an adder that rounds to nearest. With the table adders of xlnscpp the errors of same-sign and "
      "opposite-sign additions do not cancel when the sum is much larger than the term (the drift column in Checks). The sum drifts slightly at every step, and over thousands of steps the bias wins.\n")

    def make(height):
        panels = []
        for title, kind in (("(a) xlnscpp adder", "lns"), ("(b) exactly rounding adder", "nearest")):
            p = Panel(title, "terms in the sum, K", "relative error of the sum (%)", (16, 65536), (0.1, 100), lx, ly, xlog=True, ylog=True, height=height)
            p.rule(longest, "longest sum", vertical=True)
            for f in (7, 9, 11, 13):
                pts = [(k, signed[("lns" if f == 7 else kind, f, k)]) for k in ks]
                p.line(pts, RAMP[f])
                for x, y in pts:
                    p.dot(x, y, RAMP[f])
            panels.append(p)
        return panels

    save(root, "adder-bias", make, [(f"{f + 9} bits", RAMP[f], "both") for f in (7, 9, 11, 13)],
         "On long mixed-sign sums, an 18-bit sum with the xlnscpp adder is no better than 16 bits",
         "Relative L2 error, measured on the backend. The 16-bit adder is the same in both panels.")
    picture("adder-bias", "Relative error of mixed-sign sums against length for the two adders")
    w("Relative L2 error of mixed-sign sums, N(0,1) x N(0,1), in percent. The last narrowing to 16 bits alone gives about 0.15.\n")
    header("K", [f"{f + 9} bits" for f in WIDTHS] + [f"{f + 9} bits, exact adder" for f in NEAREST])
    for k in (16, 256, 1024, 4096, 16384, 65536):
        w(f"| {k} | " + " | ".join(f"{signed[('lns', f, k)]:.2f}" for f in WIDTHS) + " | " + " | ".join(f"{signed[('nearest', f, k)]:.2f}" for f in NEAREST) + " |")
    w("")


def ops_section(root, wiki):
    w("## 3. Which sums need the width?\n")
    w("All sums stay at 16 bits except the one named, which gets 32 bits.\n")
    rows = {}
    names = [("all 16-bit", "rounded/F7")] + [(f"{label} at 32", f"rounded/F7-{op}-F23") for op, label in OPS] + [("all at 32", "rounded/F23")]
    def make(height):
        panels = []
        for m, runs in wiki.items():
            rows[m] = [(label,) + kl(runs[rid]) for label, rid in names]
            top = max(r[3] for r in rows[m])
            step = 0.05 if top < 0.2 else 0.1
            ticks = [(i * step, f"{i * step:g}") for i in range(int(top / step) + 2) if i * step <= top * 1.25]
            p = Panel(short(m), "KL from F32 (nats)", "", (0, top * 1.3), (0, 1), ticks, [], height=min(height, 230), left=104)
            p.bars([(label, v, lo, hi, f"{v:.3f}") for label, v, lo, hi in rows[m]], "blue")
            panels.append(p)
        return panels

    save(root, "which-sum", make, [], "Mat-mul and RMS norm both need the wide sum, softmax does not", "WikiText-2. Only the named sum gets 32 bits, the others keep 16. KL with 95% intervals.")
    picture("which-sum", "KL when only one kind of reduction gets a wide accumulator")
    header("widened to 32 bits", [f"{short(m)} {c}" for m in wiki for c in ("KL", "KL removed", "perplexity")])
    for i, (label, rid) in enumerate(names):
        cells = []
        for m, runs in wiki.items():
            v, lo, hi = rows[m][i][1:]
            cells += [f"{v:.4f} [{lo:.4f}, {hi:.4f}]", f"{100 * (1 - v / rows[m][0][1]):.0f}%", f"{rise(runs[rid])[0]:+.2f}%"]
        w(f"| {label.replace(' at 32', '').replace('all 16-bit', 'nothing')} | " + " | ".join(cells) + " |")
    w("")


def quantile(spread, q):
    total, seen = sum(spread), 0
    for i, c in enumerate(spread):
        if seen + c >= q * total:
            return 10 ** ((i + (q * total - seen) / c) / 4 - 7)
        seen += c
    return 10 ** (len(spread) / 4 - 7)


def position_section(root, wiki):
    w("## 4. Where in the text, and how is it spread?\n")
    table = {}
    def make(height):
        panels = []
        for m, runs in wiki.items():
            p = Panel(short(m), "position in the window (tokens)", "KL from F32 (nats)", (0, 512), (3e-4, 1), [(v, str(v)) for v in range(0, 513, 128)], decades(-3, 0), ylog=True, height=height)
            for f, color in DETAIL:
                rows = runs[f"rounded/F{f}"]
                pts = [((b + 0.5) * 32,) + estimate([r["kl_by_position"][b] for r in rows]) for b in range(16)]
                p.band([(x, max(lo, 3e-4), hi) for x, _, lo, hi in pts], color)
                p.line([(x, v) for x, v, _, _ in pts], color)
                for x, v, _, _ in pts:
                    p.dot(x, v, color)
                early, late = [mean(r["kl_by_position"][1:4]) for r in rows], [mean(r["kl_by_position"][12:]) for r in rows]
                ratio = interval(lambda idx: mean([late[i] for i in idx]) / mean([early[i] for i in idx]), len(rows))
                spread = [sum(r["kl_spread"][i] for r in rows) for i in range(36)]
                table[(m, f)] = (mean(early), mean(late), mean(late) / mean(early), ratio, spread)
            panels.append(p)
        return panels

    legend = [(f"{f + 9}-bit LNS sum", c, "both") for f, c in DETAIL]
    save(root, "kl-by-position", make, legend, "The error stays flat along the text, except for Qwen with a 22-bit sum", "WikiText-2, mean of each 32 positions over the windows. Bands are 95% intervals.")
    picture("kl-by-position", "KL against the position in the window for three accumulator widths")
    w("| model, width | KL at tokens 32-127 | KL at tokens 384-511 | ratio |")
    w("|---|---|---|---|")
    for (m, f), (a, b, r, (lo, hi), _) in table.items():
        w(f"| {short(m)}, {f + 9} bits | {a:.4f} | {b:.4f} | {r:.2f} [{lo:.2f}, {hi:.2f}] |")
    w("")
    def growth(m, rid):
        rows = wiki[m][rid]
        return mean([mean(r["kl_by_position"][12:]) for r in rows]) / mean([mean(r["kl_by_position"][1:4]) for r in rows])
    w("With the exactly rounding adder at 22 bits the ratios are " + ", ".join(f"{growth(m, 'nearest/F13'):.2f} ({short(m)})" for m in wiki) + ", so the growth on Qwen does not come from "
      "the adder of xlnscpp. A 32-bit sum has the same mean KL there (section 1), which suggests that it does not come from the width either. "
      "The 32-bit and bfloat16 runs did not record positions, so the cause is open. Windows longer than 512 tokens may have a larger error.\n")
    def make(height):
        panels = []
        for m in wiki:
            p = Panel(short(m), "KL at one position (nats)", "positions above that KL (%)", (1e-6, 10), (0, 100), [(10.0 ** e, t) for e, (_, t) in zip(range(-6, 2), decades(-6, 1))],
                      [(v, str(v)) for v in range(0, 101, 25)], xlog=True, height=height)
            for f, color in DETAIL:
                spread = table[(m, f)][4]
                total = sum(spread)
                pts = [(10 ** (i / 4 - 7), 100 * sum(spread[i:]) / total) for i in range(4, 33)]
                p.line(pts, color)
            panels.append(p)
        return panels

    save(root, "kl-spread", make, [(a, c, "line") for a, c, _ in legend], "A wider sum moves the whole distribution of errors, not only the worst positions",
         "WikiText-2. Share of positions whose KL is above the value on the axis.")
    picture("kl-spread", "Share of positions above each KL for three accumulator widths")
    w("| model, width | median KL | 90th percentile | 99th percentile | positions with KL over 0.1 |")
    w("|---|---|---|---|---|")
    for (m, f), (_, _, _, _, s) in table.items():
        w(f"| {short(m)}, {f + 9} bits | {quantile(s, 0.5):.2g} | {quantile(s, 0.9):.2g} | {quantile(s, 0.99):.2g} | {100 * sum(s[24:]) / sum(s):.1f}% |")
    w("\nPercentiles are read from a histogram with four bins per decade.\n")


def conversion_section(root, models, wiki):
    w("## 5. The conversion matters too\n")
    w("xlnscpp's float to xlns16 table truncates. ggml stores F32 between operations, so every operation converts again. Short prompts, all widths; "
      "WikiText-2 below for 16 and 22 bits.\n")
    def make(height):
        panels = []
        for m, runs in models.items():
            p = Panel(short(m), "accumulator width (bits)", "KL from F32 (nats)", (16, 32), (5e-4, 1), BITS, decades(-3, 0), ylog=True, height=height)
            for table, color, mark in (("truncated", "gray", "square"), ("rounded", "blue", "circle")):
                pts = [(f + 9, runs[f"{table}/F{f}"]["kl"]) for f in WIDTHS]
                p.line(pts, color)
                for x, y in pts:
                    p.dot(x, y, color, mark)
            panels.append(p)
        return panels

    save(root, "conversion", make, [("conversion truncates", "gray", "square"), ("conversion rounds to nearest", "blue", "both")],
         "A wide sum alone is not enough: truncation sets a floor", "7 short prompts, about 450 positions per model.")
    picture("conversion", "KL against accumulator width with the truncating and the rounded conversion table")
    header("WikiText-2 perplexity change", [f"{short(m)}, {t}" for m in wiki for t in TABLES])
    for f in (7, 13):
        cells = [rise(runs[f"{t}/F{f}"]) for runs in wiki.values() for t in TABLES]
        w(f"| {f + 9} bits | " + " | ".join(f"{e:+.2f}% [{lo:+.2f}, {hi:+.2f}]" for e, lo, hi in cells) + " |")
    w("")


def cost_section():
    root = os.path.join(HERE, "..", "..", "xlnscpp")
    w("## 6. What the width costs\n")
    w("Lookup-table storage of the adders in xlnscpp, counting each entry at the accumulator width. The 16-bit adder looks its result up directly; "
      "the wider ones interpolate, so they also need a small multiplier. This is a proxy for hardware cost, not a synthesis result.\n")
    w("| accumulator | table entries | Kbit | against 32 bits |")
    w("|---|---|---|---|")
    with open(os.path.join(root, "xlns16sbdbtbl.h")) as fh:
        sizes = {7: sum(int(v) for v in re.findall(r"tbl\[(\d+)\]", fh.read()))}
    for f in WIDTHS[1:]:
        with open(os.path.join(root, f"xlns32F{f}.h")) as fh:
            text = fh.read()
        sizes[f] = sum(eval(re.search(rf"#define\s+xlns32_{name}\s+([\d()*+]+)", text).group(1)) for name in ("tablesize", "db0size", "db1size", "db2size"))
    for f in WIDTHS:
        bits = sizes[f] * (f + 9)
        w(f"| {f + 9} bits | {sizes[f]} | {bits / 1024:.1f} | {bits / (sizes[23] * 32):.2f} |")
    w("")


def quant_kl(name):
    base = name.rsplit("-Q4_K_M", 1)[0]
    for r in runlib.load_jsonl(os.path.join(HERE, "..", "quant-lns", "results", base, "runs.jsonl")):
        if r["quant"] == "Q4_K_M":
            return r["kl_quant"]
    return None


def prompt_section(models):
    first = [next(iter(runs.values())) for runs in models.values()]
    w("## 7. Short prompts, every configuration\n")
    w("Reference: stock llama.cpp in F32 on the CPU with the same Q4_K_M weights, dequantized. The 7 op-sensitivity prompts, "
      + ", ".join(f"{r['positions']} positions for {short(n)}" for n, r in zip(models, first)) + ".\n")
    for table in TABLES:
        w(f"### Conversion {table}\n")
        header("accumulator", [f"{short(n)} {c}" for n in models for c in ("KL", "top-1", "perplexity")])
        rows = [(f"F = {f} ({f + 9} bits)", f"{table}/F{f}") for f in WIDTHS] + [("F = 7, RMS norm alone at F = 23", f"{table}/F7-rms_norm-F23")]
        for label, rid in rows:
            cells = []
            for runs in models.values():
                r = runs[rid]
                cells += [f"{r['kl']:.4f}", f"{100 * r['top1']:.1f}%", f"{r['ppl']:.3f} ({100 * (r['ppl'] / r['ppl_ref'] - 1):+.2f}%)"]
            w(f"| {label} | " + " | ".join(cells) + " |")
        w("")
    header("", [short(n) for n in models])
    w("| KL of Q4_K_M quantization alone, same prompts (quant-lns) | " + " | ".join(f"{quant_kl(n):.4f}" for n in models) + " |")
    w("| that KL / KL with a 22-bit sum | " + " | ".join(f"{quant_kl(n) / r['rounded/F13']['kl']:.0f}x" for n, r in models.items()) + " |")
    w("\nThe quant-lns models were quantized from F16 there, so their Q4_K_M weights are not byte-identical to the ones used here.\n")


def check_section(root):
    w("## 8. Checks\n")
    w("The WikiText-2 reference uses the backend's kernels with F32 values. Against stock llama.cpp on the CPU, on the 7 prompts:\n")
    header("model", ["KL", "top-1", "relative logit error"])
    for r in runlib.load_jsonl(os.path.join(root, "reference.jsonl")):
        w(f"| {short(r['model'])} | {r['kl']:.2e} | {100 * r['top1']:.1f}% | {r['logit_rel']:.2e} |")
    w("\nRandom additions. For xlnscpp, wrong means that CPU and GPU differ; for the nearest adder, that the result is more than 0.51 units in the last place from the exact sum. Errors are in those units. Drift is the mean of the same-sign and opposite-sign error when the operands differ by 2^5 to 2^10, the usual case late in a long sum.\n")
    header("adder", ["additions", "wrong", "same-sign rms", "same-sign bias", "opposite-sign rms", "opposite-sign bias", "drift"])
    for r in runlib.load_jsonl(os.path.join(root, "adders.jsonl")):
        w(f"| {r['adder']}, F = {r['F']} | {r['additions']} | {r['mismatches']} | {r['same_rms_ulp']:.3f} | {r['same_bias_ulp']:+.3f} | {r['opposite_rms_ulp']:.3f} | {r['opposite_bias_ulp']:+.3f} | {r['drift_ulp']:+.4f} |")
    w("")


def main():
    root = sys.argv[1]
    models = {os.path.basename(os.path.dirname(p)): {r["id"]: r for r in runlib.load_jsonl(p)}
              for p in sorted(glob.glob(os.path.join(root, "*", "runs.jsonl")), reverse=True)}
    wiki = load_wiki(root, models)
    w("# Accumulator width: how many fraction bits does the LNS running sum need?\n")
    w("Every value, product and other operation is xlns16 (F = 7). Only the running sum inside each reduction "
      "(mat-mul dot products, the softmax sum, the RMS-norm sum of squares) uses F fraction bits, so its width is F + 9 bits. "
      "16 bits is the backend's `base` mode, 32 bits is `sum32`. Unless noted, the float to xlns16 conversion rounds to nearest.\n")
    w("Every figure is also in `figures/paper/` as a vector PDF without a title, side by side for `\\textwidth` and stacked (`-column`) for `\\columnwidth`.\n")
    main_section(root, wiki)
    rule_section(root)
    ops_section(root, wiki)
    position_section(root, wiki)
    conversion_section(root, models, wiki)
    cost_section()
    prompt_section(models)
    check_section(root)


if __name__ == "__main__":
    main()
