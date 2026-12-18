# Evidence history

This repository is a publication snapshot of the study at source commit `0afc21ec641563bbf56435d8d6600cce309bc227`. The public Git timeline starts at publication. The original development history includes machine-specific paths. It remains separate, along with the working notebooks, raw caches and external research frameworks.

## What the records establish

Run `python -B provenance/verify.py` from the repository root. It uses only the standard library. [records.json](records.json) contains the original commit texts for C114–C130 and the Git tree listings along the path to [the final evidence](../level8/evidence). The root listings include object identifiers for excluded files. Their contents are absent. The recorded author and committer addresses are GitHub no-reply addresses.

The verifier reconstructs Git object identifiers from the listings, checks the parent chain against the recorded tip and compares every final evidence file with its blob identifier. It checks the first appearance and subsequent stability of the six records below. The article verifier separately checks SHA-256 digests for frozen code, protocols and evidence.

| Original commit | Record |
|---|---|
| `bbac8cb4210a` | [Selection](../level8/evidence/selection.json) |
| `c3b6b75385d8` | [Forecasts](../level8/evidence/forecasts.json) |
| `e6579a8c7fb4` | [Forecast seal](../level8/evidence/sealed.json) |
| `3ce31474d707` | [Whole-file checks](../level8/evidence/full.json) |
| `f8880ffe894c` | [Conditional seal](../level8/evidence/conditional.json) |
| `3bd5112fe6e4` | [First score](../level8/evidence/verdict.json) |

This checks internal consistency within the supplied history. The source tip is author-supplied. These records cannot independently establish wall-clock time, prior access to data, prospective registration or the cause of an MRI signal.

## Scope of the snapshot

- Scientific data files, evidence manifests, frozen level 8 code and the paper are preserved. The English navigation and verification instructions are specific to this release.
- The early adapter in `worlds.py` uses environment variables for two external tools. The original source-tree fallbacks are omitted. No external framework implementation is distributed.
- The historical scripts and unit tests document the development environment. Some use private dependencies, input caches and the full original Git graph, including the early pilot. Their original Git assertions address the development repository. For this snapshot, use [the offline checks](../README.md#verify-the-release).
- The final acquisition script preserves a runtime cache location derived from the caller's environment because its exact source was sealed. It is never run by either offline check.
