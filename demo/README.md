# Night Shift: demo page

The demo page of Night Shift (https://github.com/vid-t/night-shift). A static page (no build step, no
framework, no backend). Every path is relative.

Terms. The page calls the numbers that code writes beside each curve "computed features": one or two
numbers computed from the same 300 seconds the model reads, written as a short sentence; code never sees
the label when it computes them. One curve's sentence is a "feature line". The data files, run names and
result records keep the older word "hints" (`hints` in `demo.json` and `scenes.json`, `hint_runs`,
`kimi_hints`, the run family `hints`); none of those keys is shown on the page.

## Rebuild the data

From the repo root:

    uv run python demo/build_data.py
    uv run python demo/build_results.py
    uv run python demo/build_scenes.py

The scripts read files under `runs/`. The result files are in git; the answer files are in the release:
unpack its `answers.tar.gz` at the repository root first (see the main README, "No graphics card?").

`build_data.py` writes `demo/data/demo.json` (about 200 KB) from check-set (validation) files only.
It never opens a test file. It stops with an error if its recount of the vote (101 caught, 11 false
alarms, 90) or of the seven voting runs disagrees with `runs/nebius/summary_source/night_numbers.json`,
or if its recount of the range alarm (`runs/baselines/repaired_validation/predictions_range_alarm.jsonl`
against the check-set labels: 49 caught, 113 false alarms, score -64, in `score.range_alarm`) is off.

`build_results.py` writes `demo/data/results_extra.json` (the test set and the huge-model comparison).
It reads only `runs/final/final_results.json` and `runs/final/results_table_test.md`, never an answer
file. Cost and speed figures for our own model are not in those files; they are quoted in the script
from `runs/final/FACTS.md`. It stops if a count disagrees with FACTS.md.

`build_scenes.py` writes `demo/data/scenes.json` (about 365 KB): six moments of the check set, each one
300-second window with all six loops, their curves, feature lines, the seven recorded answers, the vote and
gradient boosting's call, plus each curve's usual movement over the check set. It reuses `build_data.py`'s
readers and stops if a scene disagrees with the facts it asserts, or if its recount of the vote (101 caught,
11 false alarms) or of gradient boosting (108, 26) is off.

## View it

    cd demo && python3 -m http.server 8765 --bind 127.0.0.1

then open http://127.0.0.1:8765/. Opening `index.html` as a file does not work: the page fetches its JSON.

## Files

| Path | What |
|---|---|
| `index.html` | the page: two views, the control room (default) and the write-up |
| `css/style.css` | Geist fonts, tokens (light and dark), header, switching views, credits |
| `css/paper.css` | the write-up, set as a paper |
| `css/console.css` | the control room |
| `js/views.js` | the Demo / Write-up toggle and the routing by hash, including the old anchors |
| `js/console.js` | the control room: loads `scenes.json` and `results_extra.json`, draws and replays the scenes |
| `js/writeup.js` | keeps the section links in the header in step with the write-up |
| `fonts/geist-latin.woff2`, `fonts/geist-mono-latin.woff2` | Geist and Geist Mono, SIL Open Font License, self-hosted |
| `fonts/OFL.txt` | their licence text; it goes out with the fonts |
| `fonts/newcm-*.woff2`, `fonts/NEWCM-LICENSE.txt` | New Computer Modern (Book, Book Italic, Bold), latin subset, GUST Font License, for the write-up |
| `img/paper-*.svg`, `night-shift-paper.pdf` | the paper's figures and its PDF, built by `../paper/build.py` |
| `data/demo.json` | built by `build_data.py` |
| `data/results_extra.json` | test set and huge-model results, built by `build_results.py` |
| `data/scenes.json` | the control room's six scenes, built by `build_scenes.py` |
| `build_data.py` | builds `demo.json` |
| `build_results.py` | builds `results_extra.json` |
| `build_scenes.py` | builds `scenes.json` |

## Publish list

Publish exactly these seven entries and nothing else:

    index.html
    css/
    js/
    fonts/
    img/
    data/
    night-shift-paper.pdf

Everything else in this folder is a working file (`README.md`, `build_data.py`, `build_results.py`, `build_scenes.py`). To make a clean copy to upload, run from this folder:

    rm -rf ../demo-publish && mkdir ../demo-publish && cp -R index.html css js fonts img data night-shift-paper.pdf ../demo-publish/

and upload the contents of `../demo-publish/`.

The page is deployed on Vercel from this folder (root directory `demo`, no build step), at
<https://nightshift-opentslm.vercel.app>. `.vercelignore` keeps the working files out, so exactly this list goes out.

## `data/results_extra.json`

Built by `build_results.py`; do not edit by hand. Two keys: `test` (whole test set: the systems,
the single-model repeats, the range alarm, attacks found, start times and the constant guess, the test rows answered again with shuffled seconds, plus
the check-set scores for the drop from check to test) and `big_model` (the 811 shared windows, the
thinking side run, cost rows; the cost chart leaves out the thinking row, which the page text no longer covers). The control room reads its test-set and check-set lines from it.

## The write-up

The second view is the paper "Night Shift: Does a Time-Series Language Model Improve Attack Detection in an
Industrial Control Testbed?". It is static: text, tables, equations (MathML) and figures are in `index.html`
and `img/`, and need no JavaScript. The page and the PDF come from one source, `../paper/paper.typ`:

    uv run paper/build.py            # from the repo root: figures, PDF, and the write-up in index.html
    uv run paper/build.py --check    # writes nothing; stops if index.html would change

Do not edit the text between the two `paper:` markers in `index.html`; the next build overwrites it. The
script needs only `uv`: it installs Typst and Matplotlib for itself. The figures are drawn from
`runs/v2/results.json` and, for Figure 1, one window of `data/demo.json`.

`tests/test_v2_results.py` stops a page that is older than its sources, and checks Tables 2 to 5 (the
MiniRocket and gradient boosting rows of Table 3, and the single models and range alarm of Table 4, are not
covered) and the abstract against the records.

Two columns from 980 px, one below. On a phone Table 2 scrolls sideways in its own box.

Anchors: `#introduction`, `#related`, `#data`, `#method`, `#protocol`, `#results`, `#first-release`, `#limits`,
`#conclusions`, `#references` and others (`IDS` in `../paper/build.py`). Anchors of the earlier write-ups still
work (`js/views.js`, `ALIAS`): `#test`, `#score`, `#night`, `#big` and `#kimi` open the first release, `#reads`
the curve-swap test, `#retrain` the results, `#conclusion` the conclusion, and `#try` the demo.

The earlier write-up, with its interactive charts, is in the git history before this change.

## The control room

The default view replays six recorded moments of the check set. Nothing runs in the browser. Each scene
has four steps: watch (the clock runs 0 to 300 seconds; no verdict is shown), read (the six windows travel
into the central control), answer (the seven models' votes, the start second, one model's sentence and the
feature lines) and check (the plant log and gradient boosting's call). Space plays and pauses; the arrow keys
scrub 10 seconds (30 with Shift) during the watch and step through the later steps.

Deep links, for review. Each opens the scene paused at the end of that step:

    ?scene=1&step=check
    ?scene=4&step=verdict
    ?scene=2&step=watch&t=180             (t: the second, watch only)
    ?autoplay=0                           (no autoplay; the page starts paused at second 0)

Scenes are numbered 1 to 6, so an address does not give the outcome away. The older keys still work: `caught`, `two_loops`, `one_missed`, `missed`, `false_alarm`, `quiet`. Steps: `watch`,
`read`, `verdict`, `check`. Without a step the first scene plays on load, unless the reader prefers
reduced motion; then it shows the whole window and two buttons, "Show the model's answer" and "Check
against the plant log". Choosing a scene or a step writes `scene` and `step` into the address with
`replaceState`; autoplay never changes the address.

Where each control-room number comes from (all in `data/scenes.json` unless named):

| On screen | Field |
|---|---|
| curves, readouts, small drawings | `scenes[].loops[].series[].values` (the measurement drives the readout and the drawing) |
| lane scale | `loops[].series[].usual_span_p90`, see below |
| feature chips, "One of the feature lines it was given", "All three feature lines" | `scenes[].loops[].hints` (the chip is the "N times" figure, or "flat") |
| seven marks, "k of 7" | `scenes[].loops[].voters[].label`, `votes_attack` |
| attack / normal per loop, "4 of 7" | `vote`, `votes_needed`, `voters` |
| "began near second N", model marker | `vote_start` |
| "One copy wrote" | `vote_example.text` |
| plant log, log marker | `kind`, `attack_start` |
| "N seconds late / early" | `vote_start` − `attack_start`, computed on the page |
| gradient boosting's call | `gb` |
| scene date and time | `window_start` (plant local time) |
| test-set line | `data/results_extra.json`: `test.systems` (gb, vote3, vote7) and `test.perfect` |

Scale rule, the same for every loop and scene: each curve is centred on the mean of its first 30 seconds,
and its lane spans the larger of the window's own extent and 3 times `usual_span_p90` (the span 9 in 10
check-set windows of that curve stay within). The page uses the 90th percentile, not the median
`usual_span`: in version 21.03 the turbine command moves about 80 times its pooled median in normal
windows, so the median would make the quiet scene look like a swing. A curve that never moves is drawn
flat in the middle of its lane.

Dataset version 21.03 records no target for the turbine-speed loop, so in the three 21.03 scenes
(`two_loops`, `false_alarm`, `quiet`) that instrument has two lanes, not three. The page matches each
curve to its scale by role and name.

## Where the numbers come from

The main study (Sections 3 to 6 and Appendix B): `runs/v2/results.json` and `runs/v2/RESULTS.md`. The first
release (Section 7): `runs/final/FACTS.md`, `runs/final/final_results.json` and `runs/nebius/NIGHT-SUMMARY.md`.
The data (Section 3): `REPORT.md` and `data/frozen/attacks.csv`.

## Credits

HAI dataset, https://github.com/icsdataset/hai, CC BY-SA 4.0 (attribution sits under every figure
that shows HAI data, and in the control room's footer). OpenTSLM. Built with Llama. TimeNet hackathon.
Geist and Geist Mono fonts (github.com/vercel/geist-font), SIL Open Font License. The write-up is set in New Computer Modern,
GUST Font License.
