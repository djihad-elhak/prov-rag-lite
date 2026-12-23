# report/

Compact paper on the CPU pilot (3 pages, two columns).
- `main.pdf`: compiled paper.
- `main.tex`, `refs.bib`: source. Compile with `tectonic main.tex` or `pdflatex` + `bibtex` (e.g. on Overleaf).
- `figures/*.pdf` (vector) and `tables/paper_*.tex` (booktabs tables and the number macros used in
  the text) are generated from the results by `python scripts/make_paper_assets.py` (repository root).
