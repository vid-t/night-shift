// Figure 2. Compiled to model.svg by paper/build.py.
#set page(width: 3.35in, height: auto, margin: 1pt, fill: none)
#set text(font: "New Computer Modern")
#let bx(b, fill: white, w: 100%) = rect(width: w, inset: 5pt, radius: 2pt, stroke: 0.6pt + rgb("#435163"), fill: fill, align(center, text(8pt, b)))
#let ar = align(center + horizon, text(9pt)[→])
#block(width: 100%, {
    set par(first-line-indent: 0em, justify: false)
    grid(columns: (1.25fr, 0.7em, 1.05fr, 0.7em, 1.35fr, 0.7em, 0.95fr), column-gutter: 3pt, row-gutter: 6pt, align: center + horizon,
      bx[Curves\ 300 s each], ar, bx(fill: rgb("#dde8f5"))[Encoder,\ projector], ar,
      grid.cell(rowspan: 2, bx(fill: rgb("#dde8f5"))[#v(6pt) Llama 3.2 1B\ (frozen)\ + LoRA #v(6pt)]), ar,
      grid.cell(rowspan: 2, bx[Margin\ $s$]),
      grid.cell(colspan: 3, bx[Text: loop, roles, computed features]), ar, [])
  })
