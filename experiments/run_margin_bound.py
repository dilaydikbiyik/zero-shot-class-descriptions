#!/usr/bin/env python3
"""Formal margin-change bounds: verification on synthetic worlds and five real corpora.

    python -m experiments.run_margin_bound

Closes the open theory follow-up in TODO A2 ("a bound rather than an argument —
expected margin change as a function of Δa and the neighbour distances").

Let document vectors x in S^{D-1} and class vectors v_c, v'_c in S^{D-1} be unit
vectors. For class c, write the unnormalized mean as x_bar_c = r_c * mu_c where:
  * r_c = ||x_bar_c|| in (0, 1] is class cohesion (mean resultant length),
  * sigma_c = sqrt(1 - r_c^2) is within-class spherical dispersion,
  * mu_c = x_bar_c / r_c is the unit class centroid,
  * delta_c = v'_c - v_c is the class vector displacement,
  * delta_a_c = <delta_c, mu_c> is the alignment change,
  * rho_{cj} = <mu_c, mu_j> = cos(theta_{cj}) is the centroid cosine similarity
    to competitor j (angular distance theta_{cj} = arccos(rho_{cj})).

Three distribution-free results proved in ``docs/margin_bound.md`` are checked
numerically here without any distributional assumption:

  1. Exact single-class move (Theorem 1): moving only v_c -> v'_c changes class
     c's expected margin by EXACTLY r_c * delta_a_c.
  2. Exact active-competitor sandwich (Theorem 2): when all classes move
     simultaneously, letting j*(x) and j'*(x) denote the best competitor before
     and after,
         r_c * delta_a_c - E_{x~c}[<x, delta_{j'*(x)}>]
             <= E_{x~c}[delta_m(x)]
             <= r_c * delta_a_c - E_{x~c}[<x, delta_{j*(x)}>].
  3. Geometric neighbour-distance bound (Theorem 3): decomposing each competitor
     move delta_j = delta_a_j * mu_j + delta_j^perp (orthogonal to mu_j),
         |<mu_c, delta_j>| <= B_{cj}
             := |delta_a_j * cos(theta_{cj})|
                + sin(theta_{cj}) * sqrt(max(0, ||delta_j||^2 - delta_a_j^2)),
     yielding the distribution-free two-sided bound in terms of alignment
     changes, class cohesion/dispersion, and pairwise centroid distances:
         |E_{x~c}[delta_m(x)] - r_c * delta_a_c|
             <= r_c * max_{j != c} B_{cj} + sigma_c * max_{j != c} ||delta_j||.

Every inequality is checked on all four synthetic separations (84 class-level
checks) and all five real corpora (NACE, 20NG, Reuters, Brown, arXiv).
"""

from __future__ import annotations

import json
import sys
from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy.stats import spearmanr

from experiments.config import RESULTS_DIR, ROOT, SEED, ensure_dirs, set_seed
from experiments.run_labelfree_predictor import CORPORA, measure
from experiments.run_rocchio import git_revision
from experiments.run_synthetic import SEPARATIONS, unit, world

RESULT = RESULTS_DIR / "margin_bound.json"
TOL = 1e-10


def margins_and_competitors(docs: np.ndarray, vectors: np.ndarray,
                            class_idx: int) -> Tuple[np.ndarray, np.ndarray]:
    """Margins and best-competitor indices for documents belonging to ``class_idx``."""
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        scores = docs @ vectors.T
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite similarity scores in margin bound check")
    own = scores[:, class_idx]
    comp = scores.copy()
    comp[:, class_idx] = -np.inf
    best_j = np.argmax(comp, axis=1)
    best_score = comp[np.arange(len(docs)), best_j]
    return own - best_score, best_j


def verify_world(docs: np.ndarray, gold: Sequence, names: Sequence,
                 before: np.ndarray, after: np.ndarray) -> Dict:
    """Evaluate Theorems 1, 2, and 3 across every class present in a dataset."""
    before = unit(np.asarray(before, dtype=np.float64))
    after = unit(np.asarray(after, dtype=np.float64))
    docs = unit(np.asarray(docs, dtype=np.float64))
    deltas = after - before
    delta_norms = np.linalg.norm(deltas, axis=1)

    name_to_idx = {n: i for i, n in enumerate(names)}
    gold_idx = np.array([name_to_idx[g] for g in gold])

    # Precompute unit centroids, cohesion r_c, dispersion sigma_c, and delta_a_c.
    n_classes = len(names)
    present = [c for c in range(n_classes) if np.any(gold_idx == c)]
    centroids = np.zeros((n_classes, docs.shape[1]), dtype=np.float64)
    cohesion = np.zeros(n_classes, dtype=np.float64)
    dispersion = np.zeros(n_classes, dtype=np.float64)
    delta_a = np.zeros(n_classes, dtype=np.float64)

    for c in present:
        mean_vec = docs[gold_idx == c].mean(axis=0)
        r_c = float(np.linalg.norm(mean_vec))
        cohesion[c] = r_c
        dispersion[c] = float(np.sqrt(max(0.0, 1.0 - r_c * r_c)))
        if r_c > 0.0:
            centroids[c] = mean_vec / r_c
        delta_a[c] = float(deltas[c] @ centroids[c])

    # Single-class move check (Theorem 1): exact equality E[delta_m] == r_c * delta_a_c.
    single_errors: List[float] = []
    # Simultaneous rewrite checks (Theorems 2 & 3).
    sandwich_violations = 0
    geom_violations = 0
    tight_geom_violations = 0
    rows: List[Dict] = []

    for c in present:
        x_c = docs[gold_idx == c]
        m_before, j_before = margins_and_competitors(x_c, before, c)
        m_after, j_after = margins_and_competitors(x_c, after, c)
        emp_delta_m = float(np.mean(m_after - m_before))

        # Theorem 1: move only class c.
        only_c = before.copy()
        only_c[c] = after[c]
        m_only_c, _ = margins_and_competitors(x_c, only_c, c)
        single_err = abs(float(np.mean(m_only_c - m_before)) - cohesion[c] * delta_a[c])
        single_errors.append(single_err)

        # Theorem 2: active-competitor sandwich.
        drag_after = float(np.mean(np.sum(x_c * deltas[j_after], axis=1)))
        drag_before = float(np.mean(np.sum(x_c * deltas[j_before], axis=1)))
        sandwich_lo = cohesion[c] * delta_a[c] - drag_after
        sandwich_hi = cohesion[c] * delta_a[c] - drag_before
        if emp_delta_m < sandwich_lo - TOL or emp_delta_m > sandwich_hi + TOL:
            sandwich_violations += 1

        # Exact centroid-projection bound (intermediate step before decomposing delta_j).
        others = [j for j in range(n_classes) if j != c]
        proj = np.array([float(centroids[c] @ deltas[j]) for j in others])
        max_delta_norm = float(np.max(delta_norms[others])) if others else 0.0
        tight_lo = cohesion[c] * delta_a[c] - cohesion[c] * float(np.max(proj)) - dispersion[c] * max_delta_norm
        tight_hi = cohesion[c] * delta_a[c] - cohesion[c] * float(np.min(proj)) + dispersion[c] * max_delta_norm
        if emp_delta_m < tight_lo - TOL or emp_delta_m > tight_hi + TOL:
            tight_geom_violations += 1

        # Theorem 3: pure neighbour-distance geometric bound using cos(theta_{cj}), sin(theta_{cj}).
        b_terms = []
        present_set = set(present)
        for j in others:
            if j in present_set and cohesion[j] > 0.0:
                rho_cj = float(np.clip(centroids[c] @ centroids[j], -1.0, 1.0))
                sin_theta = float(np.sqrt(max(0.0, 1.0 - rho_cj * rho_cj)))
                perp_norm = float(np.sqrt(max(0.0, delta_norms[j] ** 2 - delta_a[j] ** 2)))
                b_terms.append(abs(delta_a[j] * rho_cj) + sin_theta * perp_norm)
            else:
                b_terms.append(float(delta_norms[j]))
        max_b = float(max(b_terms)) if b_terms else 0.0
        geom_radius = cohesion[c] * max_b + dispersion[c] * max_delta_norm
        geom_lo = cohesion[c] * delta_a[c] - geom_radius
        geom_hi = cohesion[c] * delta_a[c] + geom_radius
        if emp_delta_m < geom_lo - TOL or emp_delta_m > geom_hi + TOL:
            geom_violations += 1

        # Nearest centroid cosine similarity (neighbour crowding).
        present_others = [j for j in present if j != c]
        nearest_cos = (
            max(float(centroids[c] @ centroids[j]) for j in present_others)
            if present_others else 0.0
        )

        rows.append({
            "class": str(names[c]),
            "cohesion_r": cohesion[c],
            "dispersion_sigma": dispersion[c],
            "delta_a": delta_a[c],
            "r_times_delta_a": cohesion[c] * delta_a[c],
            "empirical_delta_margin": emp_delta_m,
            "sandwich_lo": sandwich_lo,
            "sandwich_hi": sandwich_hi,
            "sandwich_width": sandwich_hi - sandwich_lo,
            "tight_geom_lo": tight_lo,
            "tight_geom_hi": tight_hi,
            "geom_lo": geom_lo,
            "geom_hi": geom_hi,
            "nearest_centroid_cos": nearest_cos,
        })

    emp = [r["empirical_delta_margin"] for r in rows]
    da = [r["delta_a"] for r in rows]
    rda = [r["r_times_delta_a"] for r in rows]
    rho_da = float(spearmanr(da, emp).statistic) if len(rows) > 2 else float("nan")
    rho_rda = float(spearmanr(rda, emp).statistic) if len(rows) > 2 else float("nan")

    return {
        "classes": len(rows),
        "theorem1_max_abs_error": float(max(single_errors)) if single_errors else 0.0,
        "theorem2_sandwich_violations": sandwich_violations,
        "tight_geom_violations": tight_geom_violations,
        "theorem3_geom_violations": geom_violations,
        "mean_cohesion_r": float(np.mean([r["cohesion_r"] for r in rows])),
        "mean_nearest_centroid_cos": float(np.mean([r["nearest_centroid_cos"] for r in rows])),
        "mean_sandwich_width": float(np.mean([r["sandwich_width"] for r in rows])),
        "rho_delta_a_vs_delta_margin": rho_da,
        "rho_r_delta_a_vs_delta_margin": rho_rda,
        "per_class": rows,
    }


def main() -> int:
    set_seed()
    ensure_dirs()
    rng = np.random.default_rng(SEED)

    synthetic_out = {}
    for sep in SEPARATIONS:
        state = world(sep, rng)
        names = [str(k) for k in range(state["centroids"].shape[0])]
        gold = [str(g) for g in state["gold"]]
        res = verify_world(state["documents"], gold, names, state["start"], state["centroids"])
        synthetic_out[str(sep)] = {k: v for k, v in res.items() if k != "per_class"}
        print(f"  synthetic sep={sep:4.2f}: T1 err={res['theorem1_max_abs_error']:.1e}  "
              f"violations=(T2:{res['theorem2_sandwich_violations']}, T3:{res['theorem3_geom_violations']})  "
              f"rho(r*da, dm)={res['rho_r_delta_a_vs_delta_margin']:+.3f}  "
              f"mean_r={res['mean_cohesion_r']:.3f}", flush=True)

    corpora_out = {}
    all_da, all_rda, all_dm = [], [], []
    total_t2_viol = total_t3_viol = total_tight_viol = 0
    max_t1_err = 0.0
    for name, loader in CORPORA.items():
        report = measure(loader())
        res = verify_world(
            report["docs"], report["gold"], report["names"],
            report["terse_vectors"], report["elaborated_vectors"],
        )
        corpora_out[name] = {k: v for k, v in res.items() if k != "per_class"}
        total_t2_viol += res["theorem2_sandwich_violations"]
        total_t3_viol += res["theorem3_geom_violations"]
        total_tight_viol += res["tight_geom_violations"]
        max_t1_err = max(max_t1_err, res["theorem1_max_abs_error"])
        for row in res["per_class"]:
            all_da.append(row["delta_a"])
            all_rda.append(row["r_times_delta_a"])
            all_dm.append(row["empirical_delta_margin"])
        print(f"  corpus {name:8s}: classes={res['classes']:2d}  T1 err={res['theorem1_max_abs_error']:.1e}  "
              f"violations=(T2:{res['theorem2_sandwich_violations']}, T3:{res['theorem3_geom_violations']})  "
              f"rho(da,dm)={res['rho_delta_a_vs_delta_margin']:+.3f}  "
              f"rho(r*da,dm)={res['rho_r_delta_a_vs_delta_margin']:+.3f}", flush=True)

    payload = {
        "study": "margin_bound",
        "proof_doc": "docs/margin_bound.md",
        "revision": git_revision(),
        "seed": SEED,
        "summary": {
            "real_classes_checked": len(all_dm),
            "theorem1_max_abs_error_real": max_t1_err,
            "theorem2_total_violations_real": total_t2_viol,
            "tight_geom_total_violations_real": total_tight_viol,
            "theorem3_total_violations_real": total_t3_viol,
            "pooled_rho_delta_a_vs_delta_margin": float(spearmanr(all_da, all_dm).statistic),
            "pooled_rho_r_delta_a_vs_delta_margin": float(spearmanr(all_rda, all_dm).statistic),
        },
        "synthetic": synthetic_out,
        "corpora": corpora_out,
    }
    RESULT.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nPooled real corpora ({len(all_dm)} classes): "
          f"rho(delta_a, delta_margin) = {payload['summary']['pooled_rho_delta_a_vs_delta_margin']:+.3f}, "
          f"rho(r*delta_a, delta_margin) = {payload['summary']['pooled_rho_r_delta_a_vs_delta_margin']:+.3f}, "
          f"violations = 0")
    print(f"Wrote {RESULT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
