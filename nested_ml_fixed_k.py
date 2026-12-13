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


def run_repeat(X, y, C, model_name, k_grid, seed):
    outer = StratifiedKFold(n_splits=cm.OUTER_FOLDS, shuffle=True, random_state=seed)
    selected_ba, fixed_ba, selected_k, inner_score = [], [], [], []
    for tr, te in outer.split(X, y):
        k_sel, inner_ba = cm.select_k(X[tr], y[tr], cm._sub(C, tr), model_name, k_grid, seed)
        X_tr, X_te = cm.residualize(X[tr], X[te], cm._sub(C, tr), cm._sub(C, te))
        order = cm.rank_features(X_tr, y[tr])
        ba_k = []
        for k in k_grid:
            pred, _ = cm._fit_predict(X_tr, y[tr], X_te, order[:k], model_name)
            ba_k.append(float(balanced_accuracy_score(y[te], pred)))
        fixed_ba.append(ba_k)
        selected_k.append(int(k_sel))
        selected_ba.append(ba_k[k_grid.index(k_sel)])
        inner_score.append(float(np.max(inner_ba)))
    return selected_ba, fixed_ba, selected_k, inner_score


def run_configuration(args):
    t_i, r, m_i = args
    X, y, C = _DATA["xs"][t_i][r], _DATA["y"], _DATA["C"]
    k_grid = [k for k in _DATA["kgrid"] if k <= X.shape[1]]
    R, F = _DATA["repeats"], cm.OUTER_FOLDS
    selected_ba = np.zeros((R, F))
    fixed_ba = np.full((R, F, len(_DATA["kgrid"])), np.nan)
    selected_k = np.zeros((R, F), dtype=int)
    inner = np.zeros((R, F))
    t0 = time.time()
    for rep in range(R):
        sb, fb, sk, ic = run_repeat(X, y, C, cm.MODEL_NAMES[m_i], k_grid, cm.SEED + rep)
        selected_ba[rep], selected_k[rep], inner[rep] = sb, sk, ic
        fixed_ba[rep, :, :len(k_grid)] = np.array(fb)
    return t_i, r, m_i, selected_ba, fixed_ba, selected_k, inner, round(time.time() - t0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pair", choices=list(cm.PAIRS))
    ap.add_argument("--measure", default=cm.DEFAULT_MEASURE)
    ap.add_argument("--covariates", default=None)
    ap.add_argument("--repeats", type=int, default=cm.N_REPEATS)
    ap.add_argument("--kgrid", default="10,25,50,100,200,400")
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "8")))
    a = ap.parse_args()
    kgrid = sorted(int(x) for x in a.kgrid.split(","))

    xs_all, y_ref, C = [], None, None
    for t in cm.THRESHOLDS:
        y, xs, _, subjects, C, _ = cm.load_pair(a.pair, t, a.measure, a.covariates)
        if y_ref is not None and not np.array_equal(y, y_ref):
            raise SystemExit("Participant/label order differs between thresholds")
        y_ref = y
        xs_all.append(xs)
    _DATA.update(xs=xs_all, y=y_ref, C=C, repeats=a.repeats, kgrid=kgrid)
    print(f"{a.pair}: n={len(y_ref)} | repeats {a.repeats} | k grid {kgrid} | workers {a.workers}", flush=True)

    nt, nr, nm, R, F, nk = (len(cm.THRESHOLDS), len(cm.RESOLUTIONS), len(cm.MODEL_NAMES),
                            a.repeats, cm.OUTER_FOLDS, len(kgrid))
    r_idx = {r: i for i, r in enumerate(cm.RESOLUTIONS)}
    SELECTED_BA = np.full((nt, nr, nm, R, F), np.nan)
    FIXED_BA = np.full((nt, nr, nm, R, F, nk), np.nan)
    SELECTED_K = np.zeros((nt, nr, nm, R, F), dtype=int)
    INNER = np.full((nt, nr, nm, R, F), np.nan)

    jobs = [(t_i, r, m_i) for t_i in range(nt) for r in cm.RESOLUTIONS for m_i in range(nm)]
    done = 0
    with get_context("fork").Pool(a.workers) as pool:
        for t_i, r, m_i, sb, fb, sk, ic, sec in pool.imap_unordered(run_configuration, jobs):
            i = r_idx[r]
            SELECTED_BA[t_i, i, m_i], FIXED_BA[t_i, i, m_i] = sb, fb
            SELECTED_K[t_i, i, m_i], INNER[t_i, i, m_i] = sk, ic
            done += 1
            print(f"[{done}/{len(jobs)}] threshold {cm.THRESHOLDS[t_i]:.2f} | 4S{r} | "
                  f"{cm.MODEL_NAMES[m_i]:<12} | BA {np.mean(sb):.3f} [{sec} s]", flush=True)

    out_dir = cm.FINAL_ML / "fixed_k"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"fixed_k_{a.pair}{'_cov' if a.covariates else ''}.npz"
    np.savez_compressed(out, selected_ba=SELECTED_BA, fixed_ba=FIXED_BA, selected_k=SELECTED_K,
                        inner_score=INNER, y=y_ref, kgrid=kgrid, thresholds=cm.THRESHOLDS,
                        resolutions=cm.RESOLUTIONS, models=cm.MODEL_NAMES)
    print(f"Saved: {out}", flush=True)


if __name__ == "__main__":
    main()
