# /// script
# requires-python = ">=3.12"
# dependencies = ["typst==0.15.2", "matplotlib==3.11.2"]
# ///
"""Build the paper from paper.typ: the PDF, the page's figures and the write-up of the demo page.

    uv run paper/build.py            # rewrite every output
    uv run paper/build.py --check    # stop with an error if one of them would change

One source, two forms, so the PDF and the page cannot say different things:
  demo/night-shift-paper.pdf   the paper
  demo/img/paper-*.svg         the figures, each with its typeface
  demo/index.html              the text between the two paper markers
"""
import base64
import hashlib
import re
import runpy
import sys
from pathlib import Path

import typst

from sources import SOURCES

HERE = Path(__file__).resolve().parent
DEMO = HERE.parent / "demo"
START, END = "<!-- paper:start (written by paper/build.py; do not edit by hand) -->", "<!-- paper:end -->"

# heading -> anchor. The names of the earlier write-up are kept where the content still exists.
IDS = {
    "1 Introduction": "introduction", "2 Related work": "related", "3 Data and task": "data", "4 Method": "method",
    "4.3 Training and encoder monitoring": "training", "4.4 Comparison methods": "baseline",
    "5 Evaluation protocol": "protocol", "6 Results": "results", "6.1 Training is stable": "retrain-training",
    "6.2 The verdicts depend on the curves": "retrain-curves",
    "6.3 No clear winner on held-out recordings": "retrain-heldout",
    "6.4 Fewer attacks found at a strict cutoff": "retrain-test", "6.5 Runs of one recipe diverge": "retrain-runs",
    "7 The exploratory release": "first-release", "8 Discussion and limitations": "limits", "9 Conclusion": "conclusions",
    "Data and code availability": "availability", "Acknowledgements": "acknowledgements", "References": "references",
    "A Example prompt": "appendix-prompt", "B Results per recording": "appendix-results",
}
# figures in the order of the paper: file, alt text
FIGURES = [
    ("example", "Target, measurement and command of the boiler-level loop over 300 seconds. The target is flat. The attack runs from second 112 to second 255. During it the command jumps and falls and the measurement starts to swing."),
    ("model", "Diagram. Curves pass through an encoder and projector into Llama 3.2 1B with LoRA adapters, together with the text. The output is the margin s."),
    ("health", "Line chart of encoder separation over training updates for 31 runs. All lines rise from about 0.55 to between 0.7 and 0.9 and stay above the warning level of 0.30."),
    ("swap", "Average precision for each held-out recording with real and with swapped curves. With swapped curves every recording falls; weighted over all seven the score goes from 0.635 to 0.122."),
    ("tradeoff", "Attacks found on the test set against false alarms allowed, for Night Shift, gradient boosting and MiniRocket. Gradient boosting is at or above Night Shift everywhere."),
]


def figures() -> dict:
    """{name: SVG that needs nothing from the page}: an image cannot use the page's fonts."""
    runpy.run_path(str(HERE / "figures.py"))
    out = {"model": typst.compile(str(HERE / "figures/model.typ"), format="svg", root=str(HERE)).decode()}  # text as outlines
    (HERE / "figures/model.svg").write_text(out["model"])
    font = base64.b64encode((DEMO / "fonts/newcm-regular.woff2").read_bytes()).decode()
    face = f'<style>@font-face{{font-family:"New Computer Modern";src:url(data:font/woff2;base64,{font}) format("woff2")}}</style>'
    for name, _ in FIGURES:
        if name != "model":
            drawn = (HERE / f"figures/{name}.svg").read_text()
            out[name] = re.sub(r"(<svg\b[^>]*>)", lambda m: m[1] + face, drawn, count=1)
    return out


def source_hash() -> str:
    return hashlib.sha256(b"".join((HERE.parent / p).read_bytes() for p in SOURCES)).hexdigest()


def title_block(source: str) -> str:
    title = re.search(r'title: "(.*?)"', source)[1]
    author = re.search(r'author: "(.*?)"', source)[1]
    abstract = re.search(r"first-line-indent: 0em\)\[\n(.*?)\n\s*\]\]", source, re.S)[1].strip().replace("#ns", "Night Shift")
    if re.search(r"[#@*_$\\]", abstract):
        raise ValueError("the abstract holds markup that title_block does not translate")
    return f"""<header class="pp__top" id="top">
<h1>{title}</h1>
<p class="pp__author">{author}</p>
<p class="pp__meta"><a href="https://github.com/vid-t/night-shift">github.com/vid-t/night-shift</a><span>December 2026</span><a href="night-shift-paper.pdf">Download the PDF</a></p>
<div class="pp__abstract"><h2>Abstract</h2><p>{abstract}</p></div>
</header>"""


def write_up(source: str, drawn: dict) -> str:
    html = typst.compile(str(HERE / "paper.typ"), format="html", root=str(HERE)).decode()
    body = re.search(r"<body>(.*)</body>", html, re.S)[1]

    seen = iter(FIGURES)

    def image(_):
        name, alt = next(seen)
        w, h = re.search(r'viewBox="0 0 ([\d.]+) ([\d.]+)"', drawn[name]).groups()  # keeps the place before it loads
        return f'<img src="img/paper-{name}.svg" width="{float(w):.0f}" height="{float(h):.0f}" alt="{alt}" loading="lazy">'

    body = re.sub(r"<img\b[^>]*>", image, body)
    if next(seen, None):
        raise ValueError("fewer images in the export than in FIGURES")

    # Typst's own anchors (loc-12) get a prefix, so they cannot meet an id of the page
    body = re.sub(r'(id="|href="#)loc-', r"\1pp-", body)

    used = set()

    def heading(m):
        level, attrs, text = m[1], m[2], m[3]
        plain = re.sub(r"<[^>]+>", "", text)
        name = IDS.get(plain)
        if name is None:
            return m[0]
        used.add(plain)
        old = re.search(r'id="([^"]+)"', attrs)
        extra = f'<span id="{old[1]}"></span>' if old else ""
        return f'<h{level} id="{name}">{extra}{text}</h{level}>'

    body = re.sub(r"<h([23])([^>]*)>(.*?)</h\1>", heading, body, flags=re.S)
    if used != set(IDS):
        raise ValueError(f"headings not found: {sorted(set(IDS) - used)}")

    body, n = re.subn(r"<div>(<p>You are given 300 seconds.*?</div>)", r'<div class="pp__prompt">\1', body, flags=re.S)
    if n != 1:
        raise ValueError("the example prompt was not found")
    body = re.sub(r"<table>", '<div class="pp__table"><table>', body).replace("</table>", "</table></div>")
    body = re.sub(r'<figure([^>]*)>(?=(?:(?!</figure>).)*Held-out recordings \(110 attacks\))', r'<figure\1 class="pp__wide">', body, flags=re.S)
    body = re.sub(r'(class="pp__wide">.*?<div class="pp__table")', r'\1 tabindex="0" role="region" aria-label="Table 2, scrolls sideways on narrow screens"', body, count=1, flags=re.S)
    number = iter(range(1, 100))
    body = re.sub(r'<math\b([^>]*display="block"[^>]*)>(.*?)</math>',
                  lambda m: f'<div class="pp__eq"><math{m[1]}>{m[2]}</math><span>({next(number)})</span></div>', body, flags=re.S)

    # the reference list comes in a <section> of its own, which the split below would cut in two
    body, n = re.subn(r'<section role="doc-bibliography">(.*?)</section>',
                      lambda m: re.sub(r"<(ul|ol)\b", r'<\1 role="doc-bibliography"', m[1], count=1), body, flags=re.S)
    if n != 1:
        raise ValueError("no reference list in the export")

    head, *parts = re.split(r"(?=<h2 )", body)
    if re.sub(r"<[^>]+>|\s", "", head):
        raise ValueError("text before the first heading was not placed")
    sections = []
    for part in parts:
        name, h, rest = re.match(r'<h2 id="([^"]+)">(.*?</h2>)(.*)', part, re.S).groups()
        sections.append(f'<section class="pp__sec" id="{name}">\n<h2>{h}\n<div class="pp__cols">{rest}</div>\n</section>')
    return re.sub(r"(</p>|</li>|</tr>|</figure>|</h3>)(?=<)", r"\1\n", "\n".join([title_block(source), *sections]))


def main() -> None:
    check = sys.argv[1:] == ["--check"]
    page = DEMO / "index.html"
    old = page.read_text(encoding="utf-8")
    drawn = figures()
    text = write_up((HERE / "paper.typ").read_text(encoding="utf-8"), drawn)
    a, b = old.index(START) + len(START), old.index(END)
    new = f"{old[:a]}\n<!-- sources: {source_hash()} -->\n{text}\n{old[b:]}"
    outputs = {page: new.encode(), DEMO / "night-shift-paper.pdf": typst.compile(str(HERE / "paper.typ"), root=str(HERE))}
    outputs |= {DEMO / f"img/paper-{name}.svg": data.encode() for name, data in drawn.items()}
    if check:
        stale = [p.relative_to(DEMO.parent).as_posix() for p, data in outputs.items() if not p.is_file() or p.read_bytes() != data]
        if stale:
            sys.exit(f"not what paper.typ gives: {', '.join(stale)}. Run uv run paper/build.py")
        print("The write-up, the figures and the PDF match paper.typ.")
        return
    (DEMO / "img").mkdir(exist_ok=True)
    for path, data in outputs.items():
        path.write_bytes(data)
    print("Wrote the PDF, the figures and the write-up.")


if __name__ == "__main__":
    main()
