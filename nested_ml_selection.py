#!/usr/bin/env python3
import argparse
import os
import time
from multiprocessing import get_context

import numpy as np
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold

import ml_common as cm

_DATA = {}


def run_repeat(X, y, C, model_name, k_grid, seed, counts):
    outer = StratifiedKFold(n_splits=cm.OUTER_FOLDS, shuffle=True, random_state=seed)
    inner_score, test_ba = [], []
    prediction = np.full(len(y), -1, dtype=np.int8)
    score = np.full(len(y), np.nan)
    for tr, te in outer.split(X, y):
        k, inner_ba = cm.select_k(X[tr], y[tr], cm._sub(C, tr), model_name, k_grid, seed)
        X_tr, X_te = cm.residualize(X[tr], X[te], cm._sub(C, tr), cm._sub(C, te))
        cols = cm.rank_features(X_tr, y[tr])[:k]
        pred, s = cm._fit_predict(X_tr, y[tr], X_te, cols, model_name)
        inner_score.append(float(np.max(inner_ba)))
        test_ba.append(float(balanced_accuracy_score(y[te], pred)))
        prediction[te] = pred
        score[te] = s
        counts[cols] += 1
    return inner_score, test_ba, prediction, score


def run_configuration(args):
    t_i, r, m_i = args
    X, y, C = _DATA["xs"][t_i][r], _DATA["y"], _DATA["C"]
    model_name = cm.MODEL_NAMES[m_i]
    k_grid = cm.k_grid_for(X.shape[1])
    R = _DATA["repeats"]
    inner = np.zeros((R, cm.OUTER_FOLDS))
    test = np.zeros((R, cm.OUTER_FOLDS))
    pred = np.zeros((R, len(y)), dtype=np.int8)
    score = np.zeros((R, len(y)))
    counts = np.zeros(X.shape[1], dtype=np.int16)
    t0 = time.time()
    for rep in range(R):
        inner[rep], test[rep], pred[rep], score[rep] = run_repeat(
            X, y, C, model_name, k_grid, cm.SEED + rep, counts)
    return t_i, r, m_i, inner, test, pred, score, counts, round(time.time() - t0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pair", choices=list(cm.PAIRS))
    ap.add_argument("--measure", default=cm.DEFAULT_MEASURE)
    ap.add_argument("--covariates", default=None)
    ap.add_argument("--repeats", type=int, default=cm.N_REPEATS)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "8")))
    a = ap.parse_args()

    xs_all, y_ref, C, subjects_ref = [], None, None, None
    for t in cm.THRESHOLDS:
        y, xs, _, subjects, C, _ = cm.load_pair(a.pair, t, a.measure, a.covariates)
        if y_ref is not None and not np.array_equal(y, y_ref):
            raise SystemExit("Participant/label order differs between thresholds")
        y_ref, subjects_ref = y, subjects
        xs_all.append(xs)
    _DATA.update(xs=xs_all, y=y_ref, C=C, repeats=a.repeats)
    n = len(y_ref)
    print(f"{a.pair}: n={n} | repeats {a.repeats} | workers {a.workers}", flush=True)

    nt, nr, nm, R = len(cm.THRESHOLDS), len(cm.RESOLUTIONS), len(cm.MODEL_NAMES), a.repeats
    r_idx = {r: i for i, r in enumerate(cm.RESOLUTIONS)}
    INNER = np.full((nt, nr, nm, R, cm.OUTER_FOLDS), np.nan)
    TEST = np.full((nt, nr, nm, R, cm.OUTER_FOLDS), np.nan)
    PRED = np.full((nt, nr, nm, R, n), -1, dtype=np.int8)
    SCORE = np.full((nt, nr, nm, R, n), np.nan)
    COUNTS = {}

    jobs = [(t_i, r, m_i) for t_i in range(nt) for r in cm.RESOLUTIONS for m_i in range(nm)]
    done = 0
    with get_context("fork").Pool(a.workers) as pool:
        for t_i, r, m_i, inner, test, pred, score, counts, sec in pool.imap_unordered(run_configuration, jobs):
            i = r_idx[r]
            INNER[t_i, i, m_i], TEST[t_i, i, m_i] = inner, test
            PRED[t_i, i, m_i], SCORE[t_i, i, m_i] = pred, score
            COUNTS[f"count_t{t_i}_r{r}_m{m_i}"] = counts
            done += 1
            print(f"[{done}/{len(jobs)}] threshold {cm.THRESHOLDS[t_i]:.2f} | 4S{r} | "
                  f"{cm.MODEL_NAMES[m_i]:<12} | mean outer-test BA {np.mean(test):.3f} [{sec} s]", flush=True)

    out_dir = cm.FINAL_ML / "selection_records"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"selection_{a.pair}{'_cov' if a.covariates else ''}.npz"
    np.savez_compressed(out, inner_score=INNER, test_ba=TEST, prediction=PRED, score=SCORE, y=y_ref,
                        subjects=np.array(subjects_ref), thresholds=cm.THRESHOLDS,
                        resolutions=cm.RESOLUTIONS, models=cm.MODEL_NAMES, **COUNTS)
    print(f"Saved: {out}", flush=True)


if __name__ == "__main__":
    main()
