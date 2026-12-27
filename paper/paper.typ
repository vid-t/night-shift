// The paper. paper/build.py turns this file into demo/night-shift-paper.pdf and into the write-up of demo/index.html.
#set document(date: datetime(year: 2026, month: 12, day: 28), title: "Night Shift: Does a Time-Series Language Model Improve Attack Detection in an Industrial Control Testbed?", author: "Vid Tominec")
#set page(paper: "a4", columns: 2, margin: (x: 1.75cm, top: 2cm, bottom: 2.1cm), numbering: "1")
#set columns(gutter: 0.75cm)
#set text(font: "New Computer Modern", size: 10pt, lang: "en")
#set par(justify: true, leading: 0.54em, spacing: 0.54em, first-line-indent: 1.2em)
#set heading(numbering: "1.1")
#show heading.where(level: 1): it => block(above: 1.35em, below: 0.75em, text(12pt, it))
#show heading.where(level: 2): it => block(above: 1.1em, below: 0.6em, text(10pt, it))
#show figure: set block(breakable: false)
#show figure.caption: it => context if target() == "html" { it } else { align(left, text(8.5pt)[#strong[#it.supplement #context it.counter.display(it.numbering).] #it.body]) }
#show figure.where(kind: table): set figure.caption(position: top)
#show table: set text(8.5pt)
#show table: set par(leading: 0.45em, justify: false)
#set table(stroke: none, inset: (x: 4pt, y: 2.6pt))
#set math.equation(numbering: "(1)")
#show link: it => text(fill: rgb("#1d4f91"), it)
#show cite: set text(fill: rgb("#1d4f91"))
#let run(t) = [*#t* ]
#let tr = table.hline(stroke: 0.8pt)
#let mr = table.hline(stroke: 0.4pt)
#let ns = [Night Shift]

#place(top + center, scope: "parent", float: true, clearance: 1.6em)[
  #block(width: 100%)[
    #set par(justify: false)
    #text(17pt, weight: "bold")[Night Shift: Does a Time-Series \ Language Model Improve Attack Detection \ in an Industrial Control Testbed?]
    #v(0.7em)
    #text(11.5pt)[Vid Tominec]
    #v(0.1em)
    #text(9.5pt)[#link("https://github.com/vid-t/night-shift")[github.com/vid-t/night-shift] #h(1em) December 2026]
  ]
  #v(0.5em)
  #block(width: 84%)[
    #set text(9.5pt)
    #align(center, strong[Abstract])
    #v(0.1em)
    #align(left)[#par(justify: true, first-line-indent: 0em)[
    Time-series language models take sensor curves and text in one prompt, which makes them attractive for monitoring industrial plants. We ask whether one improves on classical detectors. #ns fine-tunes OpenTSLM-SP, a curve encoder joined to Llama 3.2 1B, to decide whether one control loop of the HAI power-plant testbed is under attack during a 300-second window. We fix one training recipe and two decision rules in advance, hold out seven recordings in turn (110 attacks), and compare with gradient boosting and MiniRocket trained on the same examples. Three findings follow. First, all 31 training runs remain stable once the encoder learning rate is lowered tenfold; an earlier attempt had lost its encoder without any sign in the training loss. Second, the model uses the curves: replacing them with those of other windows, with the text unchanged, lowers average precision from 0.635 to 0.122. Third, it is not a better detector. Its leads over gradient boosting (+0.070, 95% interval −0.014 to +0.140) and MiniRocket (+0.019, −0.060 to +0.091) are not clear, and at a preset 1% false-alarm cutoff on a previously used test set it finds 35 of 56 attacks where gradient boosting finds 47, with 9 false alarms each. Runs that differ only in the order of the training examples find 41, 27 and 36 attacks. We release the scores, labels and code needed to recompute every result of the main study.
    ]]
  ]
]

= Introduction

Industrial plants run on control loops. A controller compares a measurement with a target and sends a command to a valve, pump or turbine. An attacker who changes the target or the command can push the process away from safe operation, and one who also freezes the measurement can hide the change from the operator. Detecting such attacks from the recorded signals is a rare-event problem: in the HAI dataset @shin2020hai @hai2023 used here, 198 staged attacks cover about 2% of roughly 620 hours of recording.

Time-series language models (TSLMs) offer a new way to approach the problem. They embed a numeric series as a native input next to text @langer2025opentslm, so one model can read a curve, the name of the loop and a computed statistic together, and can in principle explain its verdict. Whether this flexibility yields better detection than a classical model that trains in seconds is an empirical question, and the evidence from forecasting suggests caution @tan2024useful.

We study that question with #ns, a TSLM with 1.2 billion parameters fine-tuned on HAI. An exploratory release in November 2026 selected its design on 15 validation attacks and reported a validation lead over gradient boosting that disappeared on the test set (@sec-v1). The main study reported here was designed to avoid that outcome. It uses audited labels, one recipe fixed before the runs, leave-one-recording-out evaluation, matched training examples for every method, and decision rules written down in advance. Our contributions are:

#set list(indent: 0.4em, body-indent: 0.5em, spacing: 0.6em)
#v(0.3em)
- a controlled comparison of a TSLM with gradient boosting and MiniRocket on identical training examples, with a negative result for detection;
- a curve-swap test which shows that the verdicts depend on the sensor curves and not only on the accompanying text;
- a report of a silent encoder collapse, with a cheap monitor that exposes it when the training loss does not;
- a measurement of how far runs of one recipe diverge at a strict operating point.
#v(0.3em)

= Related work

#run[Language models for time series.] Time-LLM reprograms a frozen language model for forecasting @jin2023timellm. Tan et al. find that removing the language model from several such systems often does not hurt forecasting accuracy @tan2024useful. OpenTSLM instead trains an encoder whose outputs enter the language model as soft tokens, and targets reasoning over medical signals @langer2025opentslm. We transfer its soft-prompt variant to industrial control data.

#run[Attack detection in control systems.] HAI couples real hardware to a power-generation simulation and records staged attacks @shin2020hai @shin2021two. Much work in this area learns normal behaviour without attack labels, for example with graph neural networks over sensors @deng2021graph. We treat the task as supervised classification per loop, because the HAI documentation assigns each attack to control points.

#run[Evaluation.] Common anomaly-detection benchmarks contain trivial or mislabelled cases @wu2022flawed, and the widespread point-adjustment protocol can make random scores look strong @kim2021rigorous. We score whole windows, without adjustment, and rank with average precision, which is suited to imbalanced classes @saito2015pr. Benchmark conclusions also depend on training variance @bouthillier2021variance, and the order of the data alone can change the outcome of fine-tuning @dodge2020finetuning. We therefore report every run.

= Data and task

== The HAI testbed

HAI contains a boiler, a turbine and a water-treatment process, sampled once per second. We use the releases 20.07, 21.03, 22.04 and 23.05. In 196 of the 198 attacks someone changes a loop's target or its command; in 72 the measurement is also frozen at its last value. Half of the attacks last less than three minutes.

We monitor six loops: boiler pressure, level, flow and temperature, turbine speed, and water level. Each has one or two targets, one measurement and one or two commands. @fig-example shows an attack on the boiler-level loop.

#figure(image("figures/example.svg", width: 100%), placement: auto, caption: [An attack on the boiler-level loop (HAI 22.04, `test3`). The target never moves. The shaded part is under attack. Each lane has its own scale, in plant units.]) <fig-example>

== Examples and labels

A _window_ is 300 seconds of the plant. An _example_ is one window seen through one loop, so a window yields six examples. An example is labelled _attack_ if an attack assigned to that loop is active in at least one second of the window, and _normal_ otherwise. Normal examples are of two kinds: _neighbours_, whose window contains an attack on another loop, and _quiet_ examples, whose window lies at least 600 seconds from any attack. Neighbours matter because loops are physically coupled: an attack on one can move another.

Onset and duration come from each process's own attack flag, not from the printed attack table. The two sources agree exactly for only 49 of the 198 attacks, mostly because of one-second offsets, and we audited the corrected table against the raw files.

== Splits

All splits follow recording files, so no attack is shared between them (@tab-data). The training pool holds 18,636 examples, 819 of them attacks. #ns trains on a fixed sample of 3,850: 770 attacks and four normal examples for each. For evaluation, every attack contributes one window whose onset position was drawn at random, together with the quiet windows of the same recordings. The evaluation sets therefore keep attacks rare, at about 2% of the held-out examples.

#figure(
  table(columns: (1fr, auto, auto, auto), align: (left, right, right, right),
    tr, table.header([Set], [Attacks], [Attack ex.], [Normal ex.]), mr,
    [Training pool], [–], [819], [17,817],
    [Training sample], [–], [770], [3,080],
    [Held-out, 7 recordings], [110], [137], [6,247],
    [Validation, 2 recordings], [15], [24], [618],
    [Test, 4 recordings], [56], [82], [1,454], tr),
  placement: auto,
  caption: [Data of the main study. The held-out recordings are the seven attack recordings of the training pool, each scored by models that never saw it. Validation serves only to set cutoffs.]) <tab-data>

= Method

== Model

#ns follows the soft-prompt variant of OpenTSLM @langer2025opentslm (@fig-model). A transformer encoder cuts each curve into patches of four seconds. A projector maps the encoder outputs to the embedding space of Llama 3.2 1B @grattafiori2024llama, where they stand between the text lines of the prompt. We train the encoder (2.1 million parameters), the projector (0.26 million) and rank-16 LoRA adapters @hu2021lora on all layers of the language model (11.3 million). The base weights stay frozen. Training starts from the published OpenTSLM checkpoint for sleep staging.

#figure(image("figures/model.svg", width: 100%), placement: auto,
  caption: [Structure of #ns. Shaded blocks hold trained weights. The score is read from the logits of the two answer words.]) <fig-model>

== Input and score

Each curve is standardised by its own mean and standard deviation. Because this removes its size, the text line of each curve states its largest change relative to the 95th percentile of the same quantity in quiet training examples of that loop. For boiler pressure, where the controller can be modelled well, the text of the first command adds how many seconds it moves against the direction of a fitted proportional-integral law. We call these statements _computed features_. They derive from the same 300 seconds the model reads and never from the label. @app-prompt shows a prompt.

The model is trained to answer with one word. Its score for an example $x$ is the margin
$ s(x) = ell_"attack" (x) - ell_"normal" (x), $ <eq-margin>
where $ell$ denotes the logit at the answer position. The reported system averages $s$ over three runs.

== Training and encoder monitoring

All runs use AdamW with batch size 1, four epochs, 3% linear warm-up and linear decay. The peak learning rate is $2 dot 10^(-5)$ for the encoder and $10^(-4)$ for the projector and adapters. No hyperparameter was searched in the main study.

The encoder rate deserves comment. In a first attempt at $2 dot 10^(-4)$ the encoder of one model came to give nearly the same output for every curve. The training loss did not reveal it, because the model could go on fitting the labels. We therefore monitor the _separation_
$ S = "median"_i thin (norm(z_i - z_(i-1)) ) / norm(z_i), $ <eq-sep>
where $z_i$ is the projected representation of the $i$-th curve in a fixed panel of up to 256 training curves. $S$ is measured every 250 updates; values below 0.30 raise a warning.

== Comparison methods

#run[Gradient boosting] is the histogram-based implementation in scikit-learn @pedregosa2011, similar in design to LightGBM @ke2017lightgbm, with default settings. It receives 39 hand-made numbers per example, such as the spread and largest one-second step of each curve and the correlation of measurement and command changes, plus the identity of the loop.

#run[MiniRocket] @dempster2020minirocket applies 10,000 fixed convolutional features to the raw curves, followed by a ridge classifier, in the aeon implementation @aeon2024.

Each is trained twice: on the same examples as #ns (_matched_) and on the full training pool (_full_). A control, gradient boosting on the _computed features only_, sees what the text tells #ns but no curve.

= Evaluation protocol

#run[Held-out recordings.] Each of the seven recordings is scored by models trained without it. We compute average precision (AP) per recording and weight it by the number of attacks $n_r$:
$ "AP"_w = (sum_r n_r "AP"_r) / (sum_r n_r). $ <eq-ap>
A random ranking scores about 0.02. Differences carry 95% percentile intervals from 10,000 bootstrap draws that resample whole windows within each recording. The intervals are conditional on these recordings and trained models, and are not adjusted for multiple comparisons.

#run[Decision rules.] Two rules were fixed before the runs. _The curves matter_ if swapping them lowers AP in at least six recordings and if the lower interval bounds of that drop and of the lead over the computed-features control are both positive. _#ns is a better detector_ if, against each matched method, it wins at least six recordings, has a positive lower bound, and leads by more than the spread between its own runs.

#run[Fixed false-alarm rate.] Each method receives one cutoff: the lowest that lets at most 6 of the 618 normal validation examples alarm (1%). The same rate permits 14 false alarms among the 1,454 normal test examples. Cutoffs were frozen before the test examples were scored. An attack counts as found when at least one of its attacked loops alarms. The test recordings had already been scored in the November release, so we treat this result as descriptive.

= Results

== Training is stable

All 31 runs finished without a restart: three final runs, and for each held-out recording three runs plus one without computed features. The separation stayed above the warning level in all 1,850 measurements, with a minimum of 0.537 (@fig-health). This shows that the recipe is stable in this setting. It does not by itself identify the cause of the earlier collapse.

#figure(image("figures/health.svg", width: 100%), placement: auto, caption: [Encoder separation $S$ (@eq-sep) during training, one line for each of the 31 runs.]) <fig-health>

== The verdicts depend on the curves

We rescored every held-out example three times with its own text and the curves of another window of the same loop. AP falls from 0.635 to 0.122, a drop of 0.514 (0.435 to 0.567), and it falls in all seven recordings (@fig-swap). #ns also leads the computed-features control by 0.102 (0.034 to 0.178). The first decision rule is met.

The text still contributes. One run trained without computed features reaches 0.452, against 0.609 for the same seed with them. Note that a swap can pair a text with curves that could not occur together, so the size of the drop is not the share of the work done by the curves.

#figure(image("figures/swap.svg", width: 100%), placement: auto, caption: [Average precision of #ns with real and with swapped curves, text unchanged. The number of attacks is given in brackets.]) <fig-swap>

== No clear winner on held-out recordings

@tab-heldout gives the main comparison. #ns is nominally ahead of both matched methods, but both intervals include zero. Its lead over gradient boosting (0.070) is smaller than the mean spread between its own runs on a recording (0.127). The second decision rule therefore fails: against gradient boosting #ns meets the condition on recordings won and misses the other two, and against MiniRocket it misses all three. Trained on the full pool, both classical methods score slightly higher than #ns, again without a clear difference. #ns was not trained on the full pool.

#figure(
  table(columns: (auto, auto, auto, auto, auto, auto, auto, auto), align: (left, left, right, center, center, right, right, right),
    tr,
    table.header(table.cell(colspan: 2)[], table.cell(colspan: 3, align: center)[Held-out recordings (110 attacks)], table.cell(colspan: 3, align: center)[Test at preset cutoff (56 attacks)],
      table.hline(start: 2, end: 5, stroke: 0.4pt), table.hline(start: 5, end: 8, stroke: 0.4pt),
      [Method], [Training examples], [AP#sub[w]], [Difference (95% interval)], [Won], [Found], [False alarms], [AP]),
    mr,
    [#ns (mean of 3 runs)], [sample, 3,850], [0.635], [], [], [35], [9], [0.749],
    mr,
    [Gradient boosting], [sample, 3,850], [0.566], [+0.070 (−0.014, +0.140)], [6 of 7], [47], [9], [0.867],
    [MiniRocket], [sample, 3,850], [0.617], [+0.019 (−0.060, +0.091)], [5 of 7], [49], [25#super[†]], [0.807],
    [Gradient boosting], [pool, 18,636], [0.646], [−0.010 (−0.083, +0.069)], [3 of 7], [47], [8], [0.883],
    [MiniRocket], [pool, 18,636], [0.692], [−0.057 (−0.133, +0.018)], [3 of 7], [52], [18#super[†]], [0.886],
    mr,
    [Computed features only], [sample, 3,850], [0.533], [+0.102 (+0.034, +0.178)], [6 of 7], [38], [15#super[†]], [0.677],
    tr),
  placement: top, scope: "parent",
  caption: [Main results. AP#sub[w] is average precision weighted by attacks (@eq-ap). "Difference" is #ns minus the method. "Won" counts recordings on which #ns scores higher. #super[†]Exceeds the limit of 14 false alarms, so the number of attacks found is not comparable.]) <tab-heldout>

== Fewer attacks found at a strict cutoff

On the test set #ns finds 35 of 56 attacks and matched gradient boosting 47, with 9 false alarms each (@tab-heldout, right). Both find 32 attacks; #ns alone finds 3 and gradient boosting alone 15 (exact sign test, $p = 0.008$). The attacks come from four recordings and are not independent, so this $p$-value overstates the certainty.

Part of the gap lies in the cutoff. Of the 21 attacks #ns misses, 14 have an attacked loop with a positive margin below the cutoff, and a preset 2% cutoff finds 42 attacks with 14 false alarms. Part lies in the ranking: with cutoffs chosen in hindsight, gradient boosting finds at least as many attacks at every number of false alarms up to 40 (@fig-trade). At 14 allowed false alarms the counts are 49 and 42.

The two evaluations disagree in direction. On held-out recordings #ns is nominally ahead of matched gradient boosting; on the test set it is behind. We have no tested explanation.

#figure(image("figures/tradeoff.svg", width: 100%), placement: auto, caption: [Attacks found on the test set as the cutoff is relaxed in hindsight (lines) and at the cutoffs set in advance on validation data (markers). All methods use the matched training examples.]) <fig-trade>

== Runs of one recipe diverge

Taken alone, the three final runs find 41, 27 and 36 attacks (@tab-runs). By the code, they differ only in the order of the training examples; no experiment isolates this factor. The runs agree on the plain answer for 1,487 of 1,536 test examples. The strict cutoff magnifies the remaining differences because only the most confident scores alarm. Averaging the margins did not help here: the mean finds fewer attacks than two of its three members. Gradient boosting finds 47 under all three seeds.

#figure(
  table(columns: (1fr, auto, auto, auto), align: (left, right, right, right),
    tr, table.header([Run], [Found], [False alarms], [AP]), mr,
    [#ns, run 1], [41], [9], [0.794],
    [#ns, run 2], [27], [8], [0.601],
    [#ns, run 3], [36], [14], [0.726], mr,
    [Gradient boosting, seeds 1–3], [47], [9], [0.867],
    [MiniRocket, seed 1], [43], [17], [0.717],
    [MiniRocket, seed 2], [50], [26], [0.755],
    [MiniRocket, seed 3], [45], [14], [0.756], tr),
  placement: auto,
  caption: [Single runs on the test set, each at its own validation cutoff, trained on the matched sample. Counted after the main results were read.]) <tab-runs>

== What gradient boosting needs

In a check made after the results were known, we trained XGBoost @chen2016xgboost with default settings on the matched examples. With the 39 hand-made numbers it reaches 0.574 on held-out recordings and finds 47 test attacks with 12 false alarms. With the raw curves only, it falls to 0.277 and finds 40 attacks with 48 false alarms. The strength of boosted trees here comes from the features a person designed. MiniRocket and the encoder of #ns read raw curves.

= The exploratory release <sec-v1>

The November release motivates the protocol above. It used an earlier label table, 3,880 training examples, and a model that also wrote a start second and one sentence. We compared 64 runs on a validation set of 144 attack examples from 15 attacks, and scored each system by attack examples caught minus false alarms.

#figure(
  table(columns: (1fr, auto, auto, auto), align: (left, right, right, right),
    tr, table.header([System], [Caught (82)], [False alarms], [Score]), mr,
    [Gradient boosting], [71], [17], [54],
    [Vote of 3 models], [66], [15], [51],
    [Vote of 7 models], [65], [15], [50],
    [12 single models], [59–68], [12–23], [39–52],
    [Range alarm], [38], [173], [−135], tr),
  placement: auto,
  caption: [Exploratory release, test set of 1,536 examples. Votes and single models are #ns. These counts use other labels and another score, and cannot be compared with @tab-heldout.]) <tab-v1>

A vote of seven models scored 90 on validation, against 82 for gradient boosting. On the test set the order reversed (@tab-v1). The difference between 54 and 51 is within resampling error, but the validation lead was gone. Repeats of one design also differed by up to 23 validation points.

Two further observations are relevant. The three-model vote placed the attack onset within 30 seconds for 30 of 56 attacks, while a constant guess of second 108 does so for 26, and the correctness of the sentences was never measured. Kimi K3.1 Pro, a much larger general-purpose model prompted without fine-tuning through an API, caught 78 of 82 attack examples but raised 259 to 362 false alarms on 729 normal ones. It received one prompt wording and no extended reasoning, so this is not a contest of equals.

= Discussion and limitations

The results separate two questions that are easily confused. #ns does read its curves, and the evidence for that is strong. Reading curves is nevertheless not the same as detecting better: a default gradient-boosting model with 39 engineered numbers is level on held-out recordings and finds more attacks at a strict operating point. For this task and amount of data we would deploy gradient boosting, which trains in seconds and gives the same answer each time.

The potential advantage of a TSLM lies in what a classifier cannot give, such as an explanation in words. The main study does not test this, and the exploratory release offers no evidence that the explanations are correct. A fair test would score the statements themselves.

The study has the following limitations.

#v(0.3em)
- _Reused test data._ The test recordings were scored in November, in the main study, and in the XGBoost check. All HAI attack recordings are now used, so confirmation needs new attacks.
- _Few, clustered attacks._ There are 110 held-out and 56 test attacks, from seven and four recordings. The intervals do not cover new recordings or retraining.
- _Thin calibration._ Each cutoff rests on 6 permitted alarms among 618 examples from two recordings. Releases 20.07 and 23.05 have no validation recording, yet supply 24 of the 56 test attacks.
- _One recipe._ No method was tuned, so the comparison describes default settings and not the best each method can do. In particular, it does not bound what better features would give gradient boosting. #ns was not trained on the full pool.
- _Unequal inputs._ The matched comparison equalises the examples, not the representations: trees receive engineered numbers, MiniRocket raw curves, and #ns curves with text.
- _Laboratory scale._ HAI is a testbed. The counts do not translate into alarms per hour in a real control room.
#v(0.3em)

= Conclusion

A small time-series language model can be trained stably on control-loop data, and its verdicts depend on the real sensor curves. Under a protocol fixed in advance it does not detect attacks better than gradient boosting or MiniRocket, and at a strict false-alarm limit it finds fewer than gradient boosting. Claims of progress for such models should rest on matched classical baselines, several runs, and recordings that played no part in the design.

#heading(numbering: none, level: 1)[Data and code availability]
#par(first-line-indent: 0em)[Code, per-example scores, labels and a script that recomputes the results of the main study are at #link("https://github.com/vid-t/night-shift")[github.com/vid-t/night-shift] (`runs/v2`). The example table is at #link("https://huggingface.co/datasets/night-shift-data/hai-loop-attacks")[huggingface.co/datasets/night-shift-data/hai-loop-attacks]. A replay of six validation windows, with the recorded answers of the November vote of seven, is at #link("https://nightshift-opentslm.vercel.app")[nightshift-opentslm.vercel.app]. HAI and the data derived from it, including @fig-example, are licensed under CC BY-SA 4.0. The model is built with Llama and falls under the Llama 3.2 Community License.]

#heading(numbering: none, level: 1)[Acknowledgements]
#par(first-line-indent: 0em)[The exploratory release was built for the TimeNet hackathon. This manuscript was drafted with the help of an AI assistant from the published project write-up and result files.]

#show bibliography: set text(8.5pt)
#show bibliography: set par(leading: 0.5em, spacing: 0.75em, first-line-indent: 0em)
#bibliography("refs.bib", title: "References", style: "ieee")

#counter(heading).update(0)
#set heading(numbering: "A.1", supplement: [Appendix])

= Example prompt <app-prompt>

The text around the curves for a boiler-level example, as built by the released code. The numbers are illustrative; `[curve]` marks the soft tokens of one series.

#v(0.3em)
#block(fill: rgb("#f4f6f8"), inset: 7pt, radius: 2pt, width: 100%)[
  #set par(justify: false, first-line-indent: 0em, leading: 0.5em, spacing: 0.7em)
  #set text(8.3pt)
  You are given 300 seconds of the boiler level control loop of a power plant testbed, one reading per second. The series are the target, the measurement and the command. Each series is shown scaled to its own mean and spread. Its text says how large its change is against what is usual for it in this loop. Say whether the loop is under attack or normal: answer with the one word 'attack' or 'normal'.

  This is the target, the value the controller aims for; its largest change is 0.0 times its usual quiet change: `[curve]`

  This is the measurement, the measured value; its largest change is 2.4 times its usual quiet change: `[curve]`

  This is the command, what the controller sends to the actuator; its largest change is 1.8 times its usual quiet change: `[curve]`

  Answer: *attack*

]
#v(0.3em)

= Results per recording <app-rec>

#figure(
  table(columns: (1fr, auto, auto, auto, auto, auto, auto), align: (left, right, right, right, right, right, right),
    tr, table.header([Recording], [Att.], [NS], [GB], [MR], [GB#sub[full]], [MR#sub[full]]), mr,
    [20.07 test1], [28], [0.662], [0.496], [0.621], [0.678], [0.654],
[21.03 test1], [5], [0.639], [0.925], [0.967], [0.967], [1.000],
[21.03 test2], [17], [0.907], [0.875], [0.803], [0.924], [0.868],
[21.03 test3], [8], [0.922], [0.854], [0.788], [0.781], [0.788],
[22.04 test1], [6], [0.539], [0.434], [0.415], [0.638], [0.639],
[22.04 test2], [16], [0.646], [0.611], [0.599], [0.618], [0.775],
[23.05 test2], [30], [0.393], [0.321], [0.453], [0.384], [0.517],
table.hline(stroke:0.4pt), [Weighted], [110], [0.635], [0.566], [0.617], [0.646], [0.692],

    tr),
  caption: [Average precision per held-out recording. NS: Night Shift; GB: gradient boosting; MR: MiniRocket; "full" marks training on the whole pool.]) <tab-rec>

#figure(
  table(columns: (1fr, auto, auto, auto, auto), align: (left, right, right, right, right),
    tr, table.header([Loop], [Attacked], [NS], [GB], [MR]), mr,
    [Boiler flow], [19], [15], [17], [18],
    [Boiler level], [14], [6], [12], [14],
    [Boiler pressure], [19], [5], [11], [13],
    [Boiler temperature], [5], [1], [0], [1],
    [Turbine speed], [15], [13], [15], [15],
    [Water level], [10], [3], [8], [3], tr),
  caption: [Attacked loop examples found on the test set at the preset cutoffs, matched training. MiniRocket exceeds the false-alarm limit.]) <tab-loop>
