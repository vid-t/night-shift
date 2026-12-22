"""Draw the figures of the v2 study from results.json. Standard library only.

    python3 runs/v2/figures.py            # rewrite runs/v2/figures/*.svg, a light and a dark copy of each
    python3 runs/v2/figures.py --check    # stop with an error if a figure would change

Every mark is read from results.json, which runs/v2/recount.py writes. Nothing is typed in by hand.
The figures carry no title: the README and the demo page state each finding in a sentence above them.
"""
from __future__ import annotations

import argparse
import json
from html import escape
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "figures"
W = 860
FONT = "system-ui, -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"
# Three series colours per theme, checked for colour-blind readers and for contrast; grey marks a control.
THEMES = {
    "light": {"surface": "#ffffff", "ink": "#111b27", "ink2": "#435163", "ink3": "#5d6b7b", "rule": "#c7d0da",
              "soft": "#e6ebf0", "ours": "#1d4f91", "boost": "#eb6834", "rocket": "#1baf7a", "grey": "#8b97a4"},
    "dark": {"surface": "#0d1117", "ink": "#e6edf3", "ink2": "#b3bbc4", "ink3": "#8e98a3", "rule": "#3d444d",
             "soft": "#21262d", "ours": "#5a9cf0", "boost": "#e76624", "rocket": "#00a888", "grey": "#8b97a4"},
}
RECORDING = {"20.07/test1": "HAI 20.07, test1", "21.03/test1": "HAI 21.03, test1", "21.03/test2": "HAI 21.03, test2",
             "21.03/test3": "HAI 21.03, test3", "22.04/test1": "HAI 22.04, test1", "22.04/test2": "HAI 22.04, test2",
             "23.05/hai-test2": "HAI 23.05, test2"}
# (key, name, note, group) in the order of the rows
SYSTEMS = [
    ("main", "Night Shift", "three runs averaged", None),
    ("matched_hgb", "Gradient boosting", None, "Trained on the same rows as Night Shift"),
    ("matched_rocket", "MiniRocket", None, None),
    ("full_hgb", "Gradient boosting", None, "Trained on all training rows, about five times as many"),
    ("full_rocket", "MiniRocket", None, None),
    ("hints", "Gradient boosting, features only", None, "Control: sees the numbers written beside the curves, never a curve"),
]
COLOR = {"main": "ours", "matched_hgb": "boost", "full_hgb": "boost", "matched_rocket": "rocket", "full_rocket": "rocket", "hints": "grey"}
MINUS = "\u2212"


def num(v: float) -> str:
    return f"{v:.2f}".rstrip("0").rstrip(".")


def ap3(v: float) -> str:
    return f"{v:.3f}"


def signed(v: float) -> str:
    return ("+" if v >= 0 else MINUS) + f"{abs(v):.3f}"


class Svg:
    def __init__(self, height: int, theme: str, title: str):
        self.c, self.h, self.parts, self.title = THEMES[theme], height, [], title

    def col(self, name: str) -> str:
        return self.c.get(name, name)

    def tag(self, name: str, body: str | None = None, **attrs) -> None:
        text = " ".join(f'{k.replace("_", "-")}="{escape(v if isinstance(v, str) else num(v), quote=True)}"'
                        for k, v in attrs.items() if v is not None)
        self.parts.append(f"<{name} {text}/>" if body is None else f"<{name} {text}>{escape(body)}</{name}>")

    def text(self, x, y, s, size=13, weight=400, fill="ink2", anchor="start") -> None:
        self.tag("text", str(s), x=x, y=y, font_size=size, font_weight=str(weight), fill=self.col(fill),
                 text_anchor=None if anchor == "start" else anchor)

    def line(self, x1, y1, x2, y2, stroke="rule", width=1, dash=None, opacity=None) -> None:
        self.tag("line", x1=x1, y1=y1, x2=x2, y2=y2, stroke=self.col(stroke), stroke_width=width,
                 stroke_dasharray=dash, stroke_linecap=None if dash else "round", opacity=opacity)

    def bar(self, x, y, w, h, fill) -> None:
        """A bar that grows to the right: square at the baseline, rounded at the data end."""
        r = min(3, w)
        d = f"M{num(x)} {num(y)}h{num(w - r)}a{r} {r} 0 0 1 {r} {r}v{num(h - 2 * r)}a{r} {r} 0 0 1 -{r} {r}h-{num(w - r)}z"
        self.tag("path", d=d, fill=self.col(fill))

    def mark(self, cx, cy, fill, shape="circle", r=6, hollow=False, opacity=None) -> None:
        """A marker with a ring in the surface colour, so it stays readable where it crosses a line."""
        ink, inside = self.col(fill), self.col("surface") if hollow else self.col(fill)
        ring = {"stroke": ink, "stroke_width": 2.2} if hollow else {"stroke": self.col("surface"), "stroke_width": 2}
        if shape == "circle":
            self.tag("circle", cx=cx, cy=cy, r=r, fill=inside, opacity=opacity, **ring)
        elif shape == "square":
            self.tag("rect", x=cx - r + 0.5, y=cy - r + 0.5, width=2 * r - 1, height=2 * r - 1, rx=1.5, fill=inside, opacity=opacity, **ring)
        else:
            s = r + 1.5
            self.tag("path", d=f"M{num(cx)} {num(cy - s)}L{num(cx + s)} {num(cy)}L{num(cx)} {num(cy + s)}L{num(cx - s)} {num(cy)}z",
                     fill=inside, opacity=opacity, **ring)

    def render(self) -> str:
        head = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {self.h}" width="{W}" height="{self.h}" '
                f'role="img" font-family="{FONT}">\n<title>{escape(self.title)}</title>\n'
                f'<rect width="{W}" height="{self.h}" fill="{self.c["surface"]}"/>\n')
        return head + "\n".join(self.parts) + "\n</svg>\n"


def label(svg: Svg, y: float, name: str, note: str | None = None, bold: bool = False, x: float = 0) -> None:
    svg.text(x, y + (4.5 if note is None else -2), name, size=13, weight=700 if bold else 600, fill="ink")
    if note:
        svg.text(x, y + 13, note, size=11.5, fill="ink3")


def ticks(svg: Svg, x, values, top: float, bottom: float, fmt=num, zero=None) -> None:
    for v in values:
        svg.line(x(v), top, x(v), bottom, stroke="rule" if v == zero else "soft")
        svg.text(x(v), bottom + 16, fmt(v), size=11.5, fill="ink3", anchor="middle")


def layout(rows: list, top: float, row_h: float = 44, group_h: float = 26) -> tuple[list, float]:
    """The centre line of each row. A row that opens a group gets room for the group's heading."""
    ys, y = [], top
    for r in rows:
        if r[3]:
            y += group_h
        ys.append(y + row_h / 2)
        y += row_h
    return ys, y


def groups(svg: Svg, rows: list, ys: list, row_h: float = 44) -> None:
    for r, cy in zip(rows, ys):
        if r[3]:
            top = cy - row_h / 2 - 22
            svg.tag("rect", x=0, y=top, width=W, height=21, fill=svg.col("surface"))   # the grid pauses under a heading
            svg.line(0, top, W, top, stroke="soft")
            svg.text(0, top + 16, r[3], size=11.5, weight=600, fill="ink3")


# ---------------------------------------------------------------- the figures


def held_out(R: dict, theme: str) -> Svg:
    """Left: how well each method ranks the attacked loops. Right: Night Shift minus the method."""
    H = R["held_out"]
    ys, bottom = layout(SYSTEMS, 30)
    svg = Svg(int(bottom + 34), theme, "Held-out recordings: average precision of each method, and Night Shift's lead over each with its 95% range")
    a0, a1, b0, b1 = 236, 470, 540, 716
    xa = lambda v: a0 + v * (a1 - a0)
    xb = lambda v: b0 + (v + 0.2) / 0.4 * (b1 - b0)
    svg.text(a0, 14, "Average precision. 1 is a perfect ranking.", size=12, weight=700, fill="ink2")
    svg.text(b0, 14, "Night Shift minus this method, with its 95% range", size=12, weight=700, fill="ink2")
    ticks(svg, xa, [0, 0.25, 0.5, 0.75, 1], 24, bottom, zero=0)
    ticks(svg, xb, [-0.2, -0.1, 0, 0.1, 0.2], 24, bottom, fmt=lambda v: "0" if v == 0 else signed(v)[:4], zero=0)
    groups(svg, SYSTEMS, ys)
    for (key, name, note, _), cy in zip(SYSTEMS, ys):
        ours = key == "main"
        label(svg, cy, name, note, bold=ours)
        value = H["systems"][key]["ap"]
        if ours:
            for seed in ("main-0", "main-1", "main-2"):
                svg.mark(xa(H["systems"][seed]["ap"]), cy, "ours", r=4, opacity=0.45)
        svg.mark(xa(value), cy, COLOR[key], r=7 if ours else 6, hollow=not ours)
        svg.text(xa(value) + 13, cy + 4.5, ap3(value), size=13.5 if ours else 13, weight=700, fill="ink")
        if ours:
            svg.text(b0, cy + 4.5, "small dots: each of the three runs alone", size=11.5, fill="ink3")
            continue
        c = H["comparisons"][f"main_vs_{key}"]
        lo, hi = c["interval"]
        svg.line(xb(lo), cy, xb(hi), cy, stroke="ink2", width=2)
        for end in (lo, hi):
            svg.line(xb(end), cy - 4, xb(end), cy + 4, stroke="ink2", width=2)
        svg.mark(xb(c["delta"]), cy, "ink", r=4.5)
        clear = c["verdict"] != "no clear difference"
        svg.text(b1 + 14, cy - 1, signed(c["delta"]), size=13, weight=700, fill="ink")
        svg.text(b1 + 14, cy + 13, "Night Shift leads" if clear else "no clear difference", size=11.5, weight=600 if clear else 400, fill="ink" if clear else "ink3")
    return svg


def per_recording(R: dict, theme: str) -> Svg:
    H = R["held_out"]
    rows = [(r["recording"], RECORDING[r["recording"]], f'{r["events"]} attacks', None) for r in H["recordings"]]
    ys, bottom = layout(rows, 40, row_h=40)
    svg = Svg(int(bottom + 34), theme, "Average precision on each of the seven held-out recordings")
    x0, x1 = 196, 836
    x = lambda v: x0 + v * (x1 - x0)
    svg.mark(x0 + 7, 12, "ours")
    svg.text(x0 + 19, 16.5, "Night Shift, three runs averaged", size=12, fill="ink2")
    svg.tag("rect", x=x0 + 216, y=10, width=22, height=4, rx=2, fill=svg.col("ours"), opacity=0.35)
    svg.text(x0 + 244, 16.5, "its three runs alone", size=12, fill="ink2")
    svg.mark(x0 + 372, 12, "boost", shape="square", r=5.5)
    svg.text(x0 + 384, 16.5, "Gradient boosting", size=12, fill="ink2")
    svg.mark(x0 + 506, 12, "rocket", shape="diamond", r=5)
    svg.text(x0 + 519, 16.5, "MiniRocket", size=12, fill="ink2")
    ticks(svg, x, [0, 0.25, 0.5, 0.75, 1], 32, bottom, zero=0)
    for i, ((key, name, note, _), cy) in enumerate(zip(rows, ys)):
        label(svg, cy, name, note)
        alone = [H["systems"][s]["per_recording"][i] for s in ("main-0", "main-1", "main-2")]
        svg.tag("rect", x=x(min(alone)), y=cy - 2, width=max(3, x(max(alone)) - x(min(alone))), height=4, rx=2, fill=svg.col("ours"), opacity=0.35)
        svg.mark(x(H["systems"]["matched_hgb"]["per_recording"][i]), cy, "boost", shape="square", r=5.5)
        svg.mark(x(H["systems"]["matched_rocket"]["per_recording"][i]), cy, "rocket", shape="diamond", r=5)
        svg.mark(x(H["systems"]["main"]["per_recording"][i]), cy, "ours", r=6.5)
    return svg


def curves(R: dict, theme: str) -> Svg:
    H = R["held_out"]
    S = H["swap"]["main"]
    rows = [(r["recording"], RECORDING[r["recording"]], f'{r["events"]} attacks', None) for r in H["recordings"]]
    rows.append(("all", "All seven, weighted by attacks", None, " "))
    ys, bottom = layout(rows, 40, row_h=38, group_h=10)
    svg = Svg(int(bottom + 34), theme, "Average precision with the real curves and with curves swapped in from other windows")
    x0, x1 = 236, 836
    x = lambda v: x0 + v * (x1 - x0)
    svg.mark(x0 + 7, 12, "grey", hollow=True, r=5.5)
    svg.text(x0 + 19, 16.5, "curves swapped in from other windows, text unchanged", size=12, fill="ink2")
    svg.mark(x0 + 356, 12, "ours")
    svg.text(x0 + 368, 16.5, "the real curves", size=12, fill="ink2")
    ticks(svg, x, [0, 0.25, 0.5, 0.75, 1], 32, bottom, zero=0)
    real, swapped = S["real"] + [H["systems"]["main"]["ap"]], S["swapped"] + [S["swapped_ap"]]
    svg.line(0, ys[-1] - 24, W, ys[-1] - 24, stroke="soft")
    for i, ((_, name, note, _), cy) in enumerate(zip(rows, ys)):
        last = i == len(rows) - 1
        label(svg, cy, name, note, bold=last)
        svg.line(x(swapped[i]) + 8, cy, x(real[i]) - 8, cy, stroke="ours", width=2, opacity=0.35)
        svg.mark(x(swapped[i]), cy, "grey", hollow=True, r=5.5)
        svg.mark(x(real[i]), cy, "ours", r=7 if last else 6)
        if last:
            svg.text(x(swapped[i]) - 12, cy + 4.5, ap3(swapped[i]), weight=700, fill="ink", anchor="end")
            svg.text(x(real[i]) + 13, cy + 4.5, ap3(real[i]), size=13.5, weight=700, fill="ink")
    return svg


def historical(R: dict, theme: str) -> Svg:
    X = R["historical"]
    ys, bottom = layout(SYSTEMS, 30, row_h=40)
    svg = Svg(int(bottom + 34), theme, "Historical test: attacks found and false alarms of each method at its preset cutoff")
    a0, a1, b0, b1, bar_h = 236, 500, 588, 800, 14
    limit, attacks = X["false_alarm_limit"]["1pct"], X["attacks"]
    xa = lambda v: a0 + v / attacks * (a1 - a0)
    xb = lambda v: b0 + v / 30 * (b1 - b0)
    svg.text(a0, 14, f"Attacks found, of {attacks}", size=12, weight=700, fill="ink2")
    svg.text(b0, 14, f'False alarms, of {X["normal_rows"]:,} normal rows', size=12, weight=700, fill="ink2")
    ticks(svg, xa, [0, 14, 28, 42, attacks], 24, bottom, zero=0)
    ticks(svg, xb, [0, 10, 20, 30], 24, bottom, zero=0)
    groups(svg, SYSTEMS, ys, row_h=40)
    for (key, name, note, _), cy in zip(SYSTEMS, ys):
        ours = key == "main"
        label(svg, cy, name, note, bold=ours)
        s = X["systems"][key]["1pct"]
        for x, x0, value in ((xa, a0, s["events_found"]), (xb, b0, s["false_alarms"])):
            svg.bar(x0, cy - bar_h / 2, max(3, x(value) - x0), bar_h, COLOR[key])
            svg.text(x(value) + 7, cy + 4.5, str(value), weight=700, fill="ink")
    svg.line(xb(limit), 24, xb(limit), bottom, stroke="ink2", width=1.5, dash="6 4")
    svg.text(xb(limit) + 5, 38, f"limit: {limit}", size=11.5, weight=700, fill="ink2")
    return svg


def tradeoff(R: dict, theme: str) -> Svg:
    X = R["historical"]
    svg = Svg(400, theme, "Historical test: attacks found as more false alarms are allowed")
    x0, x1, y0, y1 = 56, 836, 346, 44
    limit, attacks, most = X["false_alarm_limit"]["1pct"], X["attacks"], len(X["tradeoff"]["main"]) - 1
    x = lambda v: x0 + v / most * (x1 - x0)
    y = lambda v: y0 + v / attacks * (y1 - y0)
    series = [("main", "Night Shift", "ours", "circle"), ("matched_hgb", "Gradient boosting", "boost", "square"), ("matched_rocket", "MiniRocket", "rocket", "diamond")]
    lx = x0
    for key, name, color, shape in series:
        svg.line(lx, 14, lx + 20, 14, stroke=color, width=2.5)
        svg.text(lx + 27, 18.5, name, size=12, fill="ink2")
        lx += 44 + 7 * len(name)
    svg.text(lx, 18.5, "All three trained on the same rows.", size=12, fill="ink3")
    for v in (0, 14, 28, 42, attacks):
        svg.line(x0, y(v), x1, y(v), stroke="rule" if v == 0 else "soft")
        svg.text(x0 - 9, y(v) + 4, str(v), size=11.5, fill="ink3", anchor="end")
    for v in (0, 10, 20, 30, most):
        svg.text(x(v), y0 + 17, str(v), size=11.5, fill="ink3", anchor="middle")
    svg.text(x0, y0 + 40, f'False alarms allowed, of {X["normal_rows"]:,} normal rows', size=12, weight=700, fill="ink2")
    svg.text(x0, 36, f"Attacks found, of {attacks}", size=12, weight=700, fill="ink2")
    svg.line(x(limit), y1, x(limit), y0, stroke="ink2", width=1.5, dash="6 4")
    svg.text(x(limit) + 6, y0 - 8, f"limit: {limit}", size=11.5, weight=700, fill="ink2")
    for key, _, color, _ in series:
        pts, d = X["tradeoff"][key], ""
        for i, row in enumerate(pts):
            d += f"M{num(x(0))} {num(y(row[2]))}" if i == 0 else f"H{num(x(row[0]))}V{num(y(row[2]))}"
        svg.tag("path", d=d, fill="none", stroke=svg.col(color), stroke_width=2.2, stroke_linejoin="round")
    for key, _, color, shape in reversed(series):  # the one value worth reading off: what each finds at the limit
        value = X["tradeoff"][key][limit][2]
        svg.mark(x(limit), y(value), color, shape=shape, r=5)
        below = key == "main"
        svg.text(x(limit) - 10, y(value) + (19 if below else -9), str(value), weight=700, fill="ink", anchor="end")
    return svg


def repeats(R: dict, theme: str) -> Svg:
    X, S = R["historical"], R["same_rows"]["repeats"]
    seeds = [X["single_runs"][k]["attacks_found"] for k in ("main-0", "main-1", "main-2")]
    rows = [
        ("Night Shift, one run alone", "three runs of one recipe", seeds, "ours", "circle", None),
        ("Night Shift, the three averaged", "the design fixed before the test", [X["systems"]["main"]["1pct"]["events_found"]], "ours", "circle", None),
        ("Gradient boosting", "three seeds", [r["attacks_found"] for r in S["hgb"]], "boost", "square", "Classic methods on the same rows, each trained again"),
        ("XGBoost", "rows in three other orders", [r["attacks_found"] for r in S["xgb_row_orders"]], "boost", "square", None),
        ("MiniRocket", "three seeds", [r["attacks_found"] for r in S["rocket"]], "rocket", "diamond", None),
    ]
    shaped = [(r[0], r[0], r[1], r[5]) for r in rows]
    ys, bottom = layout(shaped, 30)
    svg = Svg(int(bottom + 34), theme, "Attacks found on the historical test when each method is trained again")
    x0, x1, attacks = 250, 690, X["attacks"]
    x = lambda v: x0 + v / attacks * (x1 - x0)
    svg.text(x0, 14, f"Attacks found, of {attacks}. Each run at its own preset cutoff.", size=12, weight=700, fill="ink2")
    ticks(svg, x, [0, 14, 28, 42, attacks], 24, bottom, zero=0)
    groups(svg, shaped, ys)
    for (name, note, values, color, shape, _), cy in zip(rows, ys):
        label(svg, cy, name, note, bold=name.startswith("Night Shift, the"))
        lo, hi = min(values), max(values)
        if hi > lo:
            svg.tag("rect", x=x(lo), y=cy - 2, width=x(hi) - x(lo), height=4, rx=2, fill=svg.col(color), opacity=0.35)
        for v in sorted(set(values)):
            svg.mark(x(v), cy, color, shape=shape, r=7 if len(values) == 1 else 5.5)
        text = str(lo) if len(values) == 1 else f"{lo} in all three" if lo == hi else ", ".join(str(v) for v in values)
        svg.text(x1 + 22, cy + 4.5, text, weight=700, fill="ink")
    return svg


def inputs(R: dict, theme: str) -> Svg:
    H, S = R["held_out"], R["same_rows"]["systems"]
    rows = [
        ("hgb", "Gradient boosting (scikit-learn)", None, "Given 39 hand-made numbers per window", "boost", "square"),
        ("xgb", "XGBoost", None, None, "boost", "square"),
        ("rocket", "MiniRocket", None, "Given the raw curves only", "rocket", "diamond"),
        ("xgb_raw", "XGBoost", None, None, "boost", "square"),
        ("main", "Night Shift", "three runs averaged", "Given the raw curves and the computed features as text", "ours", "circle"),
    ]
    ys, bottom = layout(rows, 30)
    svg = Svg(int(bottom + 34), theme, "Held-out recordings: average precision by what each method is given, all trained on the same rows")
    x0, x1 = 250, 800
    x = lambda v: x0 + v * (x1 - x0)
    svg.text(x0, 14, "Average precision on the held-out recordings. 1 is a perfect ranking.", size=12, weight=700, fill="ink2")
    ticks(svg, x, [0, 0.25, 0.5, 0.75, 1], 24, bottom, zero=0)
    groups(svg, rows, ys)
    for (key, name, note, _, color, shape), cy in zip(rows, ys):
        ours = key == "main"
        value = H["systems"]["main"]["ap"] if ours else S[key]["held_out_ap"]
        label(svg, cy, name, note, bold=ours)
        svg.mark(x(value), cy, color, shape=shape, r=7 if ours else 6, hollow=not ours)
        svg.text(x(value) + 13, cy + 4.5, ap3(value), size=13.5 if ours else 13, weight=700, fill="ink")
    return svg


def health(R: dict, theme: str) -> Svg:
    T = R["training"]
    svg = Svg(360, theme, "Encoder health during the 31 training runs")
    x0, x1, y0, y1 = 56, 836, 306, 30
    most = max(s[-1][0] for s in T["separation"].values())
    x = lambda v: x0 + v / most * (x1 - x0)
    y = lambda v: y0 + v * (y1 - y0)
    svg.text(x0, 16, "Separation: how differently the encoder treats two different curves. Near 0 it has gone blind.", size=12, weight=700, fill="ink2")
    for v in (0, 0.25, 0.5, 0.75, 1):
        svg.line(x0, y(v), x1, y(v), stroke="rule" if v == 0 else "soft")
        svg.text(x0 - 9, y(v) + 4, num(v), size=11.5, fill="ink3", anchor="end")
    for v in (0, 5000, 10000, 15000):
        svg.text(x(v), y0 + 17, f"{v:,}", size=11.5, fill="ink3", anchor="middle")
    svg.text(x0, y0 + 40, "Training updates", size=12, weight=700, fill="ink2")
    for points in T["separation"].values():
        d = "M" + "L".join(f"{num(x(step))} {num(y(value))}" for step, value in points)
        svg.tag("path", d=d, fill="none", stroke=svg.col("ours"), stroke_width=1.3, stroke_linejoin="round", opacity=0.5)
    warn = T["warning_below"]
    svg.line(x0, y(warn), x1, y(warn), stroke="ink2", width=1.5, dash="6 4")
    svg.text(x1, y(warn) + 16, f"warning level: {warn:.2f}", size=11.5, weight=700, fill="ink2", anchor="end")
    lowest = min(((value, step) for points in T["separation"].values() for step, value in points))
    svg.mark(x(lowest[1]), y(lowest[0]), "ours", r=5)
    svg.text(x(lowest[1]) + 11, y(lowest[0]) + 18, f'lowest of {T["health_checks"]:,} readings: {lowest[0]:.3f}', weight=700, fill="ink")
    return svg


FIGURES = {"training-health": health, "curves-matter": curves, "held-out": held_out, "per-recording": per_recording,
           "historical-test": historical, "false-alarm-tradeoff": tradeoff, "repeated-runs": repeats, "inputs": inputs}


def build() -> dict[str, str]:
    R = json.loads((HERE / "results.json").read_text())
    return {f"{name}{'' if theme == 'light' else '-dark'}.svg": draw(R, theme).render()
            for name, draw in FIGURES.items() for theme in THEMES}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true", help="stop with an error if a figure would change")
    args = ap.parse_args(argv)
    files = build()
    if args.check:
        stale = [n for n, text in files.items() if not (OUT / n).is_file() or (OUT / n).read_text() != text]
        if stale or {p.name for p in OUT.glob("*.svg")} != set(files):
            raise SystemExit(f"figures out of date: {stale or 'unknown files in figures/'}")
        print(f"{len(files)} figures: unchanged")
        return 0
    OUT.mkdir(exist_ok=True)
    for name, text in files.items():
        (OUT / name).write_text(text)
    print(f"wrote {len(files)} figures to {OUT.relative_to(HERE.parents[1])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
