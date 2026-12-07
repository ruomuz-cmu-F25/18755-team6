FINAL REPORT -- Team 6

main.tex is the editable IEEE conference source, compatible with pdfLaTeX.
IEEEtran.cls, references.bib, tables/ and figures/ are required local dependencies.
No fontspec or system-font configuration is used.

Compile in this directory:
  pdflatex main.tex
  bibtex main
  pdflatex main.tex
  pdflatex main.tex
Alternatively use latexmk -pdf main.tex. Overleaf: upload this whole directory,
set main.tex as root and choose pdfLaTeX.

Rebuild numerical tables and figures from completed evidence, at repo root:
  python scripts/build_final_report_assets.py
This verifies completed grids and original artifact hashes. It starts no training.
It requires the source result records packaged with the code submission.

result_audit.json records exact comparisons and source hashes.
The final PDF is compiled and visually checked separately; intermediate compiler
files stay under .codex-build/final_report and are not needed for submission.
