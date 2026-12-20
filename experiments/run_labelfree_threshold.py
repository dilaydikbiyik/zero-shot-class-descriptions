#!/usr/bin/env python3
"""How large must the label-free estimate be before rewriting is worth the effort?

    python -m experiments.run_labelfree_threshold

``run_labelfree_predictor.py`` showed that the label-free alignment-change
estimate (``delta_a_hat``) tracks the labelled alignment change at rho = +0.818
and predicts captured headroom at rho = +0.564 across five corpora (102
classes). ``run_rewrite_priority.py`` showed that it does NOT support ranking
which top fraction of classes to rewrite first.

What remains open from TODO A1 is a calibrated **threshold rule with a measured
false-positive rate (FPR)**: given a draft rewrite for a class, how large must
``delta_a_hat`` be before accepting the rewrite has a controlled rate of false
alarms (flagging classes that actually lose or do not gain)?

This script evaluates threshold rules over the exact five-corpus pool used by
``run_labelfree_predictor.py``:
  1. Pooled operating curve (FPR, TPR, precision, Wilson 95% CI on FPR, and
     mean actual recall gain in percentage points on flagged vs. unflagged
     classes) across candidate thresholds, plus ROC-AUC against the labelled
     ``delta_a`` ceiling.
  2. Leave-one-corpus-out (LOCO) validation at target FPR caps (5%, 10%, 15%,
     20%, 30%): pick the lowest threshold meeting the FPR cap on four corpora,
     then measure actual out-of-corpus FPR, TPR, and precision on the held-out
     fifth corpus.
  3. Sensitivity to the definition of a "worthwhile gain" (>0 headroom, >=2 pp
     recall gain, >=5 pp recall gain).

Not preregistered: this calibrates an operational decision rule on the same
five-corpus evidence base and is not part of the corrected hypothesis family.
"""

from __future__ import annotations

import json
import math
import sys
from typing import Dict, List, Sequence, Tuple

import numpy as np

from experiments.config import RESULTS_DIR, ROOT, ensure_dirs, set_seed
from experiments.run_labelfree_predictor import CORPORA, headroom, measure
from experiments.run_rocchio import git_revision

RESULT = RESULTS_DIR / "labelfree_threshold.json"
THRESHOLDS: Tuple[float, ...] = (
    -0.05, 0.00, 0.02, 0.04, 0.05, 0.06, 0.08, 0.10, 0.12, 0.15, 0.20,
)
TARGET_FPRS: Tuple[float, ...] = (0.05, 0.10, 0.15, 0.20, 0.30)
GAIN_THRESHOLDS_PP: Tuple[float, ...] = (0.0, 2.0, 5.0)


def wilson_interval(k: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    """95% Wilson score interval for a binomial proportion k / n."""
    if n <= 0:
        return (float("nan"), float("nan"))
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def roc_auc(scores: Sequence[float], positives: Sequence[bool]) -> float:
    """Exact ROC-AUC via pairwise concordance (Mann-Whitney U), handling ties."""
    pos = [float(s) for s, y in zip(scores, positives) if y]
    neg = [float(s) for s, y in zip(scores, positives) if not y]
    if not pos or not neg:
        return float("nan")
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / (len(pos) * len(neg))


def confusion_at(rows: Sequence[Dict], threshold: float, min_gain_pp: float = 0.0) -> Dict:
    """Operating metrics when flagging classes with ``estimated_change >= threshold``."""
    tp = fp = tn = fn = 0
    flagged_gains: List[float] = []
    unflagged_gains: List[float] = []

    for row in rows:
        positive = (
            row["captured_headroom"] > 0.0
            if min_gain_pp <= 0.0
            else row["recall_gain_pp"] >= min_gain_pp
        )
        flagged = row["estimated_change"] >= threshold
        if flagged:
            flagged_gains.append(row["recall_gain_pp"])
            if positive:
                tp += 1
            else:
                fp += 1
        else:
            unflagged_gains.append(row["recall_gain_pp"])
            if positive:
                fn += 1
            else:
                tn += 1

    n = len(rows)
    n_pos = tp + fn
    n_neg = fp + tn
    n_flag = tp + fp
    fpr = fp / n_neg if n_neg else float("nan")
    tpr = tp / n_pos if n_pos else float("nan")
    precision = tp / n_flag if n_flag else float("nan")
    fpr_lo, fpr_hi = wilson_interval(fp, n_neg)
    return {
        "threshold": float(threshold),
        "n": n,
        "flagged": n_flag,
        "flagged_rate": n_flag / n if n else 0.0,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "fpr": fpr,
        "fpr_ci95": [fpr_lo, fpr_hi],
        "tpr": tpr,
        "precision": precision,
        "mean_recall_gain_flagged_pp": (
            float(np.mean(flagged_gains)) if flagged_gains else None
        ),
        "mean_recall_gain_unflagged_pp": (
            float(np.mean(unflagged_gains)) if unflagged_gains else None
        ),
    }


def select_threshold_for_fpr(
    rows: Sequence[Dict], max_fpr: float, min_gain_pp: float = 0.0
) -> float:
    """Smallest candidate threshold (from observed estimates) achieving FPR <= max_fpr."""
    candidates = sorted({float(r["estimated_change"]) for r in rows})
    # Add a sentinel strictly above every observed value in case even the max exceeds cap.
    candidates.append((candidates[-1] + 1e-6) if candidates else 0.0)
    for tau in candidates:
        stats = confusion_at(rows, tau, min_gain_pp=min_gain_pp)
        if not math.isnan(stats["fpr"]) and stats["fpr"] <= max_fpr + 1e-12:
            return tau
    return candidates[-1]


def leave_one_corpus_out(
    rows: Sequence[Dict], max_fpr: float, min_gain_pp: float = 0.0
) -> Dict:
    """Calibrate threshold on 4 corpora for FPR <= max_fpr; score on the held-out 5th."""
    corpora = sorted({r["corpus"] for r in rows})
    folds = {}
    totals = {"tp": 0, "fp": 0, "tn": 0, "fn": 0}
    flagged_gains: List[float] = []
    unflagged_gains: List[float] = []
    thresholds: List[float] = []

    for held_out in corpora:
        train = [r for r in rows if r["corpus"] != held_out]
        test = [r for r in rows if r["corpus"] == held_out]
        tau = select_threshold_for_fpr(train, max_fpr=max_fpr, min_gain_pp=min_gain_pp)
        thresholds.append(tau)
        eval_fold = confusion_at(test, tau, min_gain_pp=min_gain_pp)
        folds[held_out] = {
            "calibrated_threshold": tau,
            "n": eval_fold["n"],
            "flagged": eval_fold["flagged"],
            "fpr": eval_fold["fpr"],
            "tpr": eval_fold["tpr"],
            "precision": eval_fold["precision"],
            "mean_recall_gain_flagged_pp": eval_fold["mean_recall_gain_flagged_pp"],
        }
        for key in ("tp", "fp", "tn", "fn"):
            totals[key] += eval_fold[key]
        for r in test:
            if r["estimated_change"] >= tau:
                flagged_gains.append(r["recall_gain_pp"])
            else:
                unflagged_gains.append(r["recall_gain_pp"])

    n_pos = totals["tp"] + totals["fn"]
    n_neg = totals["fp"] + totals["tn"]
    n_flag = totals["tp"] + totals["fp"]
    fpr = totals["fp"] / n_neg if n_neg else float("nan")
    fpr_lo, fpr_hi = wilson_interval(totals["fp"], n_neg)
    return {
        "target_fpr": max_fpr,
        "mean_calibrated_threshold": float(np.mean(thresholds)),
        "min_calibrated_threshold": float(np.min(thresholds)),
        "max_calibrated_threshold": float(np.max(thresholds)),
        "out_of_corpus_fpr": fpr,
        "out_of_corpus_fpr_ci95": [fpr_lo, fpr_hi],
        "out_of_corpus_tpr": totals["tp"] / n_pos if n_pos else float("nan"),
        "out_of_corpus_precision": totals["tp"] / n_flag if n_flag else float("nan"),
        "flagged": n_flag,
        "flagged_rate": n_flag / len(rows) if rows else 0.0,
        "mean_recall_gain_flagged_pp": (
            float(np.mean(flagged_gains)) if flagged_gains else None
        ),
        "mean_recall_gain_unflagged_pp": (
            float(np.mean(unflagged_gains)) if unflagged_gains else None
        ),
        "counts": totals,
        "per_held_out_corpus": folds,
    }


def collect_class_rows() -> List[Dict]:
    """Build the 102-class pooled table from the five labelfree_predictor corpora."""
    rows: List[Dict] = []
    for name, loader in CORPORA.items():
        report = measure(loader())
        captured = headroom(report)
        names, docs, gold = report["names"], report["docs"], report["gold"]
        pred_terse = [names[i] for i in np.argmax(docs @ report["terse_vectors"].T, axis=1)]
        pred_elab = [names[i] for i in np.argmax(docs @ report["elaborated_vectors"].T, axis=1)]

        for cls in report["classes"]:
            if cls not in captured:
                continue
            r_terse = float(np.mean([p == g for p, g in zip(pred_terse, gold) if g == cls]))
            r_elab = float(np.mean([p == g for p, g in zip(pred_elab, gold) if g == cls]))
            rows.append({
                "corpus": name,
                "class": cls,
                "estimated_change": float(report["estimated_change"][cls]),
                "true_change": float(report["true_change"][cls]),
                "terse_recall": r_terse,
                "elaborated_recall": r_elab,
                "recall_gain_pp": 100.0 * (r_elab - r_terse),
                "captured_headroom": float(captured[cls]),
            })
    return rows


def main() -> int:
    set_seed()
    ensure_dirs()
    rows = collect_class_rows()

    gained = [r["captured_headroom"] > 0.0 for r in rows]
    est_scores = [r["estimated_change"] for r in rows]
    true_scores = [r["true_change"] for r in rows]

    auc_est = roc_auc(est_scores, gained)
    auc_true = roc_auc(true_scores, gained)

    pooled_curve = [confusion_at(rows, tau) for tau in THRESHOLDS]
    loco_by_cap = [leave_one_corpus_out(rows, cap) for cap in TARGET_FPRS]

    # Sensitivity across stricter gain definitions (in-sample + LOCO at 10% and 20% FPR).
    sensitivity = {}
    for gain_pp in GAIN_THRESHOLDS_PP:
        key = "headroom_gt_0" if gain_pp == 0.0 else f"recall_gain_ge_{int(gain_pp)}pp"
        positives = [
            (r["captured_headroom"] > 0.0 if gain_pp == 0.0 else r["recall_gain_pp"] >= gain_pp)
            for r in rows
        ]
        sensitivity[key] = {
            "positives": int(sum(positives)),
            "negatives": int(len(rows) - sum(positives)),
            "roc_auc_estimate": roc_auc(est_scores, positives),
            "roc_auc_labelled": roc_auc(true_scores, positives),
            "loco_fpr_10": leave_one_corpus_out(rows, 0.10, min_gain_pp=gain_pp),
            "loco_fpr_20": leave_one_corpus_out(rows, 0.20, min_gain_pp=gain_pp),
        }

    # Per-corpus breakdown at the pooled 10% and 20% FPR thresholds.
    tau_10 = select_threshold_for_fpr(rows, 0.10)
    tau_20 = select_threshold_for_fpr(rows, 0.20)
    per_corpus = {}
    for corpus in sorted({r["corpus"] for r in rows}):
        sub = [r for r in rows if r["corpus"] == corpus]
        sub_gained = [r["captured_headroom"] > 0.0 for r in sub]
        per_corpus[corpus] = {
            "classes": len(sub),
            "positives": int(sum(sub_gained)),
            "roc_auc_estimate": roc_auc([r["estimated_change"] for r in sub], sub_gained),
            "roc_auc_labelled": roc_auc([r["true_change"] for r in sub], sub_gained),
            "at_sign_rule_0": confusion_at(sub, 0.0),
            "at_pooled_fpr10_threshold": confusion_at(sub, tau_10),
            "at_pooled_fpr20_threshold": confusion_at(sub, tau_20),
        }

    payload = {
        "study": "labelfree_threshold",
        "note": (
            "Operational threshold calibration for the label-free alignment-change "
            "estimate (TODO A1 follow-up). Not preregistered and not part of the "
            "corrected hypothesis family."
        ),
        "revision": git_revision(),
        "classes_pooled": len(rows),
        "classes_gained": int(sum(gained)),
        "classes_not_gained": int(len(rows) - sum(gained)),
        "roc_auc": {
            "estimate": auc_est,
            "labelled_ceiling": auc_true,
        },
        "pooled_thresholds": {
            "fpr_10_threshold": tau_10,
            "fpr_20_threshold": tau_20,
        },
        "operating_curve": pooled_curve,
        "leave_one_corpus_out": loco_by_cap,
        "gain_definition_sensitivity": sensitivity,
        "per_corpus": per_corpus,
    }
    RESULT.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"Pooled {len(rows)} classes ({sum(gained)} gained): "
          f"ROC-AUC estimate = {auc_est:.3f} vs labelled ceiling = {auc_true:.3f}")
    print("\nOperating curve (pooled, positive = headroom > 0):")
    print(f"  {'tau':>6}  {'flagged':>8}  {'FPR':>7}  {'TPR':>7}  {'prec':>7}  {'gain(flag)':>10}")
    for row in pooled_curve:
        gain = (
            f"{row['mean_recall_gain_flagged_pp']:+6.1f} pp"
            if row["mean_recall_gain_flagged_pp"] is not None
            else "    --"
        )
        prec = f"{row['precision']:6.1%}" if not math.isnan(row["precision"]) else "    --"
        print(f"  {row['threshold']:+6.2f}  {row['flagged']:3d}/{row['n']:<4d}  "
              f"{row['fpr']:6.1%}  {row['tpr']:6.1%}  {prec}  {gain:>10}")

    print("\nLeave-one-corpus-out validation:")
    for item in loco_by_cap:
        print(f"  target FPR <= {item['target_fpr']:4.0%}: mean tau = {item['mean_calibrated_threshold']:+.3f}  "
              f"OOC FPR = {item['out_of_corpus_fpr']:5.1%}  "
              f"OOC TPR = {item['out_of_corpus_tpr']:5.1%}  "
              f"OOC prec = {item['out_of_corpus_precision']:5.1%}")

    print(f"\nWrote {RESULT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
