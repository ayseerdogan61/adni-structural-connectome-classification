#!/usr/bin/env python3
import argparse
import multiprocessing as mp
import os
import time

import numpy as np

import ml_common as cm

PERM_SEED = 2026
_DATA = {}


def run_configuration(args):
    t_i, r, m_i = args
    X = _DATA["xs"][t_i][r]
    k_grid = cm.k_grid_for(X.shape[1])
    ba = []
    for rep in range(_DATA["repeats"]):
        o = cm.nested_cv_once(X, _DATA["yp"], _DATA["C"], cm.MODEL_NAMES[m_i], k_grid, cm.SEED + rep)
        ba.append(float(np.mean(o["ba"])))
    return t_i, r, m_i, float(np.mean(ba)), ba[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pair", choices=list(cm.PAIRS))
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--repeats", type=int, default=cm.N_REPEATS)
    ap.add_argument("--measure", default=cm.DEFAULT_MEASURE)
    ap.add_argument("--covariates", default=None)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "8")))
    a = ap.parse_args()

    xs_all, y_ref, C = [], None, None
    for t in cm.THRESHOLDS:
        y, xs, _, subjects, C, _ = cm.load_pair(a.pair, t, a.measure, a.covariates)
        if y_ref is not None and not np.array_equal(y, y_ref):
            raise SystemExit("Participant/label order differs between thresholds")
        y_ref = y
        xs_all.append(xs)
    _DATA.update(xs=xs_all, C=C, repeats=a.repeats)

    shape = (a.n, len(cm.THRESHOLDS), len(cm.RESOLUTIONS), len(cm.MODEL_NAMES))
    ba, ba_rep0 = np.full(shape, np.nan), np.full(shape, np.nan)
    r_idx = {r: i for i, r in enumerate(cm.RESOLUTIONS)}
    jobs = [(t_i, r, m_i) for t_i in range(len(cm.THRESHOLDS))
            for r in cm.RESOLUTIONS for m_i in range(len(cm.MODEL_NAMES))]

    tag = "_cov" if a.covariates else ""
    out_dir = cm.FINAL_ML / "permutations_repeated" / f"{a.pair}__{a.measure}{tag}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"perm_{a.start:05d}_{a.n}.npz"

    for p in range(a.n):
        perm_id = a.start + p
        rng = np.random.default_rng(PERM_SEED + perm_id)
        _DATA["yp"] = rng.permutation(y_ref)
        t0 = time.time()
        with mp.get_context("fork").Pool(a.workers) as pool:
            for t_i, r, m_i, b, b0 in pool.imap_unordered(run_configuration, jobs):
                ba[p, t_i, r_idx[r], m_i] = b
                ba_rep0[p, t_i, r_idx[r], m_i] = b0
        print(f"perm {perm_id}: max BA {np.nanmax(ba[p]):.3f} [{time.time() - t0:.0f} s]", flush=True)
        np.savez(out, ba=ba[:p + 1], ba_rep0=ba_rep0[:p + 1], start=a.start, repeats=a.repeats,
                 thresholds=cm.THRESHOLDS, resolutions=cm.RESOLUTIONS, models=cm.MODEL_NAMES)
    print(f"Saved: {out}", flush=True)


if __name__ == "__main__":
    main()
