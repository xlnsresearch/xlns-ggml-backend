#!/usr/bin/env python3

import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from html import escape

LIGHT = {"surface": "#ffffff", "ink": "#191919", "ink2": "#4d4d4d", "grid": "#e6e6e6", "axis": "#b8b8b8",
         "blue": "#257de0", "orange": "#f47230", "aqua": "#00b894", "gray": "#8a8a8a",
         "o1": "#84b9f3", "o2": "#519ced", "o3": "#2370cd", "o4": "#1757ac", "o5": "#0e3d7e"}
DARK = {"surface": "#191919", "ink": "#efefef", "ink2": "#b4b4b4", "grid": "#333333", "axis": "#5a5a5a",
        "blue": "#338ced", "orange": "#e76624", "aqua": "#00a888", "gray": "#8f8f8f",
        "o1": "#9dc8f7", "o2": "#6aabf1", "o3": "#338ced", "o4": "#2370cd", "o5": "#1757ac"}
FONT = '"Liberation Sans", Arial, Helvetica, sans-serif'
PW, PH, COLUMN_PH = 380, 290, 215
ML, MR, MT, MB = 58, 16, 30, 46
SUP = str.maketrans("-0123456789", "\u207b\u2070\u00b9\u00b2\u00b3\u2074\u2075\u2076\u2077\u2078\u2079")


def style(dark):
    css = "svg{" + ";".join(f"--{k}:{v}" for k, v in LIGHT.items()) + "}"
    if dark:
        css += "@media (prefers-color-scheme: dark){svg{" + ";".join(f"--{k}:{v}" for k, v in DARK.items()) + "}}"
    css += f"text{{font-family:{FONT};font-size:12px;fill:var(--ink2)}}.t{{font-size:15px;font-weight:700;fill:var(--ink)}}"
    css += ".p{font-size:12.5px;font-weight:700;fill:var(--ink)}.v{fill:var(--ink)}"
    return f"<style>{css}</style>"


def rich(text):
    return re.sub(r"K_s(.?)", lambda m: 'K<tspan dy="3" font-size="75%">s</tspan>' + (f'<tspan dy="-3">{m[1]}</tspan>' if m[1] else ""), escape(text))


def width_of(text, size=12):
    return sum(0.3 if c in " .,:;il|'()[]" else 0.62 if c.isupper() else 0.54 for c in text) * size


class Scale:
    def __init__(self, lo, hi, a, b, log=False):
        self.f = math.log10 if log else float
        self.lo, self.hi, self.a, self.b = self.f(lo), self.f(hi), a, b

    def __call__(self, v):
        return self.a + (self.f(v) - self.lo) / (self.hi - self.lo) * (self.b - self.a)


class Panel:
    def __init__(self, title, xlabel, ylabel, x, y, xticks, yticks, xlog=False, ylog=False, height=PH, left=ML):
        self.title, self.xlabel, self.ylabel, self.height, self.left = title, xlabel, ylabel, height, left
        self.xticks, self.yticks, self.ydomain, self.xdomain = xticks, yticks, y, x
        self.x = Scale(*x, left + 8, PW - MR - 6, xlog)
        self.y = Scale(*y, height - MB, MT + 4, ylog)
        self.back, self.marks, self.front = [], [], []

    def rule(self, value, text, vertical=False, anchor="end"):
        line = 'stroke="var(--ink2)" stroke-width="1.5" stroke-dasharray="6 4"'
        if vertical:
            v = self.x(value)
            self.back.append(f'<line x1="{v:.1f}" y1="{MT + 4}" x2="{v:.1f}" y2="{self.height - MB}" {line}/>')
            dx = -6 if anchor == "end" else 6
            self.front.append(f'<text x="{v + dx:.1f}" y="{MT + 16}" text-anchor="{anchor}">{rich(text)}</text>')
        else:
            v = self.y(value)
            self.back.append(f'<line x1="{self.left}" y1="{v:.1f}" x2="{PW - MR}" y2="{v:.1f}" {line}/>')
            self.front.append(f'<text x="{PW - MR - 2}" y="{v - 6:.1f}" text-anchor="end">{rich(text)}</text>')

    def line(self, pts, color, dx=0):
        d = " ".join(f"{self.x(x) + dx:.1f},{self.y(y):.1f}" for x, y in pts)
        self.marks.append(f'<polyline points="{d}" fill="none" stroke="var(--{color})" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>')

    def band(self, pts, color):
        up = [f"{self.x(x):.1f},{self.y(hi):.1f}" for x, _, hi in pts]
        down = [f"{self.x(x):.1f},{self.y(lo):.1f}" for x, lo, _ in reversed(pts)]
        self.back.append(f'<polygon points="{" ".join(up + down)}" fill="var(--{color})" fill-opacity="0.16"/>')

    def interval(self, x, lo, hi, color, dx=0):
        c, a, b = self.x(x) + dx, self.y(lo), self.y(hi)
        self.marks.append(f'<path d="M{c:.1f},{a:.1f}V{b:.1f}M{c - 4:.1f},{a:.1f}h8M{c - 4:.1f},{b:.1f}h8" fill="none" stroke="var(--{color})" stroke-width="1.5"/>')

    def dot(self, x, y, color, shape="circle", dx=0):
        c, v = self.x(x) + dx, self.y(y)
        look = f'fill="var(--{color})" stroke="var(--surface)" stroke-width="1.5"'
        if shape == "square":
            self.marks.append(f'<rect x="{c - 4.2:.1f}" y="{v - 4.2:.1f}" width="8.4" height="8.4" {look}/>')
        elif shape == "triangle":
            self.marks.append(f'<path d="M{c:.1f},{v - 5.6:.1f}l5.4,9.6h-10.8z" {look}/>')
        else:
            self.marks.append(f'<circle cx="{c:.1f}" cy="{v:.1f}" r="4.6" {look}/>')

    def note(self, x, y, text, anchor="start", dx=0, dy=0):
        self.front.append(f'<text class="v" x="{self.x(x) + dx:.1f}" y="{self.y(y) + dy:.1f}" text-anchor="{anchor}">{rich(text)}</text>')

    def bars(self, rows, color):
        self.grid_y = False
        step = (self.height - MB - MT - 4) / len(rows)
        base = self.x(0)
        for i, (name, value, lo, hi, label) in enumerate(rows):
            mid = MT + 4 + step * (i + 0.5)
            end, r = self.x(value), min(4, max(0.0, self.x(value) - base))
            top, bottom = mid - 8, mid + 8
            self.marks.append(f'<path d="M{base:.1f},{top:.1f}H{end - r:.1f}q{r:.1f},0 {r:.1f},{r:.1f}V{bottom - r:.1f}q0,{r:.1f} {-r:.1f},{r:.1f}H{base:.1f}z" fill="var(--{color})"/>')
            self.front.append(f'<path d="M{self.x(lo):.1f},{mid:.1f}H{self.x(hi):.1f}M{self.x(lo):.1f},{mid - 3:.1f}v6M{self.x(hi):.1f},{mid - 3:.1f}v6" fill="none" stroke="var(--ink)" stroke-width="1.2"/>')
            self.front.append(f'<text class="v" x="{self.x(hi) + 7:.1f}" y="{mid + 4:.1f}">{escape(label)}</text>')
            self.front.append(f'<text x="{self.left - 8}" y="{mid + 4:.1f}" text-anchor="end">{escape(name)}</text>')

    def draw(self, dx, dy):
        h, out = self.height, [f'<g transform="translate({dx},{dy})">']
        out.append(f'<text class="p" x="{self.left}" y="16">{rich(self.title)}</text>')
        for v, text in self.yticks:
            y = self.y(v)
            out.append(f'<line x1="{self.left}" y1="{y:.1f}" x2="{PW - MR}" y2="{y:.1f}" stroke="var(--grid)"/>')
            out.append(f'<text x="{self.left - 8}" y="{y + 4:.1f}" text-anchor="end">{rich(text)}</text>')
        for v, text in self.xticks:
            x = self.x(v)
            if not self.yticks:
                out.append(f'<line x1="{x:.1f}" y1="{MT + 4}" x2="{x:.1f}" y2="{h - MB}" stroke="var(--grid)"/>')
            out.append(f'<line x1="{x:.1f}" y1="{h - MB}" x2="{x:.1f}" y2="{h - MB + 4}" stroke="var(--axis)"/>')
            out.append(f'<text x="{x:.1f}" y="{h - MB + 17}" text-anchor="middle">{rich(text)}</text>')
        out += self.back
        if self.yticks:
            out.append(f'<line x1="{self.left}" y1="{h - MB}" x2="{PW - MR}" y2="{h - MB}" stroke="var(--axis)"/>')
        else:
            out.append(f'<line x1="{self.x(0):.1f}" y1="{MT + 4}" x2="{self.x(0):.1f}" y2="{h - MB}" stroke="var(--axis)"/>')
        out += self.marks + self.front
        out.append(f'<text x="{(self.left + PW - MR) / 2:.1f}" y="{h - 10}" text-anchor="middle">{rich(self.xlabel)}</text>')
        if self.ylabel:
            out.append(f'<text transform="translate(14,{(MT + h - MB) / 2:.1f}) rotate(-90)" text-anchor="middle">{rich(self.ylabel)}</text>')
        return out + ["</g>"]


def legend_rows(items, limit):
    rows, row, x = [], [], 0
    for item in items:
        w = 30 + width_of(item[0]) + 20
        if row and x + w > limit:
            rows.append(row)
            row, x = [], 0
        row.append((x, item))
        x += w
    return rows + [row] if row else rows


def compose(panels, legend, title="", subtitle="", stacked=False, dark=True):
    w = PW if stacked else PW * len(panels)
    y, body = 8, []
    if title:
        body.append(f'<text class="t" x="16" y="26">{rich(title)}</text>')
        y = 34
        for line in subtitle.split("\n"):
            y += 14
            body.append(f'<text x="16" y="{y}">{rich(line)}</text>')
        y += 12
    for row in legend_rows(legend, w - 32):
        y += 14
        for x, (name, color, kind) in row:
            x += 16
            if kind in ("line", "both", "square", "triangle"):
                body.append(f'<line x1="{x}" y1="{y - 4}" x2="{x + 22}" y2="{y - 4}" stroke="var(--{color})" stroke-width="2" stroke-linecap="round"/>')
            if kind in ("square", "square-only"):
                body.append(f'<rect x="{x + 6.8:.1f}" y="{y - 8.2:.1f}" width="8.4" height="8.4" fill="var(--{color})" stroke="var(--surface)" stroke-width="1.5"/>')
            elif kind in ("triangle", "triangle-only"):
                body.append(f'<path d="M{x + 11:.1f},{y - 9.6:.1f}l5.4,9.6h-10.8z" fill="var(--{color})" stroke="var(--surface)" stroke-width="1.5"/>')
            elif kind in ("both", "dot"):
                body.append(f'<circle cx="{x + 11}" cy="{y - 4}" r="4.6" fill="var(--{color})" stroke="var(--surface)" stroke-width="1.5"/>')
            body.append(f'<text x="{x + 28}" y="{y}">{escape(name)}</text>')
        y += 6
    y += 6
    for i, p in enumerate(panels):
        body += p.draw(0 if stacked else PW * i, y)
        if stacked:
            y += p.height + 6
    h = y if stacked else y + max(p.height for p in panels)
    head = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h:.0f}" width="{w}" height="{h:.0f}" role="img">'
    label = f"<title>{escape(title or panels[0].title)}</title><desc>{escape(subtitle)}</desc>"
    return "\n".join([head, label, style(dark), f'<rect width="{w}" height="{h:.0f}" fill="var(--surface)"/>'] + body + ["</svg>"]) + "\n", w, math.ceil(h)


def write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w") as fh:
        fh.write(text)
    os.replace(path + ".tmp", path)


def browser():
    for name in ("google-chrome", "chromium", "chromium-browser"):
        if shutil.which(name):
            return name
    return None


def overview(formats, title="", subtitle="", dark=True):
    boxes = [("F32 tensor", "from ggml", ""), ("convert", "by table", "xlns16"), ("multiply", "exact in LNS", "xlns16"),
             ("running sum", "F = 7 to 23", "16 to 32 bits"), ("round once", "back to F = 7", "xlns16"), ("F32 tensor", "to ggml", "")]
    w, bw, gap, body, y = PW * 2, 108, 16, [], 10
    if title:
        body += [f'<text class="t" x="16" y="26">{rich(title)}</text>', f'<text x="16" y="48">{rich(subtitle)}</text>']
        y = 66
    for i, lines in enumerate(boxes):
        x, hot = 16 + i * (bw + gap), i == 3
        body.append(f'<rect x="{x}" y="{y}" width="{bw}" height="66" rx="6" fill="{"var(--blue)" if hot else "none"}" fill-opacity="{0.14 if hot else 1}" '
                    f'stroke="var(--{"blue" if hot else "axis"})" stroke-width="{2 if hot else 1}"/>')
        for j, text in enumerate(lines):
            body.append(f'<text class="{"p" if j == 0 else ""}" x="{x + bw / 2}" y="{y + 21 + j * 17}" text-anchor="middle">{rich(text)}</text>')
        if i:
            body.append(f'<path d="M{x - gap + 2},{y + 33}h{gap - 5}m-4,-4l4,4l-4,4" fill="none" stroke="var(--ink2)" stroke-width="1.5"/>')
    y += 92
    body.append(f'<text class="p" x="16" y="{y}">Four of the six formats tried for the running sum</text>')
    y += 12
    unit = 18.4
    for f in formats:
        x = 136
        body.append(f'<text x="16" y="{y + 15}">{f + 9} bits, F = {f}</text>')
        for bits, text, blue in ((1, "\u00b1", False), (8, "8 integer bits", False), (f, f"{f} fraction bits", True)):
            body.append(f'<rect x="{x:.1f}" y="{y}" width="{bits * unit - 2:.1f}" height="22" rx="2" fill="var(--{"blue" if blue else "grid"})"/>')
            body.append(f'<text x="{x + (bits * unit - 2) / 2:.1f}" y="{y + 15}" text-anchor="middle" style="fill:{"#ffffff" if blue else "var(--ink)"}">{text}</text>')
            x += bits * unit
        y += 27
    h = y + 8
    head = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img">'
    label = f"<title>{escape(title or 'overview')}</title><desc>{escape(subtitle)}</desc>"
    return "\n".join([head, label, style(dark), f'<rect width="{w}" height="{h}" fill="var(--surface)"/>'] + body + ["</svg>"]) + "\n", w, h


def pdf(path, svg, w, h):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        page = os.path.join(tmp, "page.html")
        with open(page, "w") as fh:
            fh.write(f"<!DOCTYPE html><meta charset=utf-8><title>{os.path.basename(path)[:-4]}</title><style>@page{{size:{w}px {h}px;margin:0}}html,body{{margin:0}}svg{{display:block}}</style>{svg}")
        subprocess.run([browser(), "--headless", "--disable-gpu", "--no-pdf-header-footer", f"--user-data-dir={tmp}/profile",
                        f"--print-to-pdf={path}", page], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=60)


def papers():
    if os.environ.get("PAPER_PDF", "1") == "0":
        return False
    if browser() is None:
        print("no Chrome or Chromium: the paper PDFs are not updated", file=sys.stderr)
        return False
    return True


def save_overview(root, formats, title, subtitle):
    write(os.path.join(root, "figures", "overview.svg"), overview(formats, title, subtitle)[0])
    if papers():
        pdf(os.path.join(root, "figures", "paper", "overview.pdf"), *overview(formats, dark=False))


def save(root, name, make, legend, title, subtitle):
    svg, _, _ = compose(make(PH), legend, title, subtitle)
    write(os.path.join(root, "figures", name + ".svg"), svg)
    if not papers():
        return
    pdf(os.path.join(root, "figures", "paper", name + ".pdf"), *compose(make(PH), legend, dark=False))
    pdf(os.path.join(root, "figures", "paper", name + "-column.pdf"), *compose(make(COLUMN_PH), legend, stacked=True, dark=False))


def decades(lo, hi):
    return [(10.0 ** e, "1" if e == 0 else "10" + str(e).translate(SUP)) for e in range(lo, hi + 1)]
