"""What the write-up is built from. build.py puts the hash of these files into the page, so
tests/test_v2_results.py sees a forgotten build without needing Typst."""
SOURCES = ["paper/paper.typ", "paper/refs.bib", "paper/figures.py", "paper/figures/model.typ", "runs/v2/results.json",
           "demo/data/demo.json"]
