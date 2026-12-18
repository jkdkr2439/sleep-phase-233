# What can MRI phase reveal about sleep?

**Kevin T.N**  ·  Epistemologist, Viet Nam

[Read the paper](output/pdf/sleep-eeg-mri-phase.pdf) · [Preview](output/preview/first-page.png) · [Markdown](paper/manuscript.md) · [LaTeX](paper/sleep-eeg-mri-phase.tex) · [Build and verify](paper/README.md) · [Provenance](provenance/README.md)

Can an association between frontal EEG and MRI phase identify the physical source of the signal? This repository follows that question through eight stages of secondary analysis using [OpenNeuro ds005127](https://doi.org/10.18112/openneuro.ds005127.v2.0.3). The [original conjecture](https://conjectures.claude.com/genome-gazing/233) concerns a magnetic field prediction. This study uses different response operators. It leaves source attribution open.

In three held-out participants, the EEG-driven circulation rule failed to outperform a constant coefficient. Using concurrent MRI magnitude reduced voxel-level squared error by 27.21% against zero change. Almost all the gain in coefficient accuracy from adding circulation to magnitude reconstruction came from correcting a common offset.

![Measured and estimated coefficients for the final three participants](paper/figures/coefficients.png)

## Navigate the evidence

| Stage | Question | Records |
|---|---|---|
| 1 | Do the clock, sign and angle representation matter? | [Pilot](PROTOCOL.md) · [Timing](audit/evidence/first_volume.csv) · [Coordinates](invariance/evidence/comparison.csv) |
| 2 | Can an ideal mechanical alternative survive a swap? | [Simulation and adverse observations](alternative/evidence/runs.csv) |
| 3 | What changes with anatomy and calibration? | [Geometry and controls](level3/evidence/results.csv) |
| 4 | What transfers to another night? | [Failed levels and revised endpoint](level4/evidence/increments.csv) |
| 5 | Does the revised comparison transfer to new people? | [Frozen comparison](level5/LOCK.md) · [Six people](level5/evidence/scores.csv) |
| 6 | Which flow patterns can survive the spatial filter? | [Derivation and controls](level6/evidence/boundary.csv) |
| 7 | What do support and capacity exclude? | [Spatial limits](level7/evidence/limits.csv) |
| 8 | Can a fixed rule predict held-out phase? | [Protocol](level8/LOCK.md) · [First reveal](level8/evidence/verdict.json) · [Error decomposition](level8/evidence/split.json) |

## Verify the release

With Python 3.12 and the packages in [requirements.txt](paper/requirements.txt), run the following commands from the repository root.

```sh
python -B paper/verify.py
python -B provenance/verify.py
```

The first command checks the article against tracked records. The second checks the recorded order of the last study's selection, forecasts, seals and scoring against a partial copy of the original Git history. Both run offline. Neither establishes independent preregistration or biological causation.

## What is included

The study uses two groups of six and a final group of three from the same dataset. The groups are disjoint within this analysis. Repeated measurements do not increase the participant count. All eight stages include derived results and analysis code. The paper reports the failures as well as the successful comparisons. No ninth-stage experiment is reported.

This release contains derived measurements and pseudonymous accession identifiers from public datasets. Raw scans, EEG streams, machine-specific caches, private notebooks and external research tools are excluded. See [data attribution](paper/manuscript.md) and [release boundaries](provenance/README.md). The primary dataset is [OpenNeuro ds005127, release 2.0.3](https://doi.org/10.18112/openneuro.ds005127.v2.0.3). Derived figures and measurements from this dataset credit Picchioni, Duyn and de Zwart under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The calculations, comparisons and figures are the author's own processing. The data authors have not endorsed this interpretation.

Historical acquisition scripts download large files. Some analysis scripts write one-time records and require additional libraries, raw data or the original development history. Use the two offline checks above to inspect the published results without acquiring participant data.
