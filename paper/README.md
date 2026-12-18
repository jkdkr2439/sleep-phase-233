# Manuscript and verification

**Kevin T.N**  ·  Epistemologist, Viet Nam

[Read the PDF](../output/pdf/sleep-eeg-mri-phase.pdf) · [First page](../output/preview/first-page.png) · [Edit the Markdown](manuscript.md) · [Generated LaTeX](sleep-eeg-mri-phase.tex)

The manuscript covers the completed experiments through C127. Its 30 steps separate measured data, simulation, algebra, held-out predictions and post hoc decompositions. Appendix A maps sections to primary evidence. Appendices B and C detail the complex mixture, solver and gates. The bibliography lists eleven sources.

## Check the distributed files

From the repository root, run `python -B paper/verify.py`. It checks recorded digests, key numerical tables, paths, PDF bounds, byline, bookmarks and link targets against the Markdown. It does not check external server availability or establish biological validity.

## Regenerate the article

Use Python 3.12 with the packages in [requirements.txt](requirements.txt) and a local `pdflatex` installation on PATH. The build was tested with MiKTeX using Times, AMS math and symbols, `graphicx`, `booktabs`, `array` and `hyperref`. Install the required TeX packages before building. All figures are derived from tracked aggregate data or drawn from the stated equations. No raw images, new participants, paid services or external model calls are needed.

~~~sh
python -B paper/figures.py
python -B paper/build.py
python -B paper/verify.py
~~~

Keep the [NeurIPS 2026 style](neurips/neurips_2026.sty) in preprint mode for future revisions. The build verifies its SHA-256 digest. The template is a typesetting choice and implies no submission or acceptance. The Markdown is authoritative. Its 21 numbered topics flow into nine main sections, with evidence references renumbered in the PDF. Edit the Markdown or the layout code in [build.py](build.py) and regenerate the TeX file.

Matplotlib produces STIX figures as PNGs for Markdown and vector PDFs for LaTeX. The build runs three passes, checks for overflow and unresolved references, and renders a preview. Inspect the pages after editing. If reflow changes the 18-page count, review the new layout before updating [verify.py](verify.py).

## Evidence preservation

This snapshot preserves the numerical evidence, article and frozen prediction code. Replaying the early pilot requires development commits and external tools excluded from this release. The offline checks do not depend on them. See [the provenance notes](../provenance/README.md).
