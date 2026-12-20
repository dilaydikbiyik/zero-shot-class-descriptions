# zero-shot-class-descriptions — progress (handoff)

Updated: 2026-12-20

## Where it stands

- ARR October submission 6377 was desk rejected on 27 October 2026 (lottery pool, no service
  contributor nominated, without prejudice); pinned at `v1-arr-october-2026`.
- **A1 threshold rule closed** (`make labelfree-threshold`, `results/labelfree_threshold.json`):
  102 pooled classes, ROC-AUC 0.769 (vs. 0.818 labelled ceiling). Sign rule (Δâ ≥ 0.00) holds
  pooled FPR to 8.7% (81.0% precision, +12.9 pp gain); LOCO calibration for FPR ≤ 10%
  (mean τ = −0.005) gives 10.9% OOC FPR and 80.0% precision.
- **A2 formal margin bound closed** (`docs/margin_bound.md`, `make margin-bound`,
  `results/margin_bound.json`): exact single-class E[Δm] = r_c Δa_c (max error 4.7e-16),
  active-competitor sandwich and neighbour-distance bounds verified with 0 violations across
  all 84 synthetic and 103 real classes.
- **Paper literature brought up to 2025–2026** (`paper/references.bib`, `paper/main.tex`):
  8 verified citations added; `paper/main.pdf` builds cleanly, 4/4 `TestPaperLayout` pass.
- **Codebase optimization, bug fixes & security hardening landed** (`flake8` clean, 288 tests):
  - `src/`: shared `SentenceTransformer` model, batched `embed_texts()`, vectorized cosine
    scoring, deduplicated `TextPreprocessor`, single-pass `KeywordFilter`, batched controller
    pre-warm, pickle-free atomic `.npz` cache + SHA-256 keys, deep-copied config defaults.
  - `experiments/` & entrypoints: cached analyzer/feature names + sparse-active `transform()` in
    `corpus_stats.py`; pre-normalized pure-NumPy `TfidfRanker` & batched/seedless-safe
    `EmbeddingRanker` in `systems.py` (0 BLAS matmul warnings); fixed `benchmark.py` batch
    cache bypass bug (`use_cache=False`) and `diagnose.py` zero-norm centroid `NaN` guard;
    batched embedding across all 8 non-locked study scripts; CI least-privilege permissions,
    HTTPS checks + zip cap, `annotate.html` / `quickstart.py` / `main.py` bug fixes.

## Next step / dates

- Next ARR cycle: ACL 2027 (January 2027); nominate a service contributor first.
- Optional next preregistered study: replicate encoder-mechanism on `Qwen3-Embedding-0.6B`
  or `multilingual-e5-large-instruct` (preregister and commit before measuring).

## Open (human-only)

- A8 (Turkish phase): author writes native-speaker definitions in
  `results/turkish_native_descriptions.csv` before preregistering and running `make turkish`.
- German second annotator (`make second-annotator`) and blind 50-error coding (`make author-coding`).
- Research CV update (`TODO.md` → C) and arXiv preprint endorsement/upload.
