#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold

N_BOOT = 2000
BOOT_SEED = 2026
PAIRS = ["CN_AD", "CN_MCI", "MCI_AD"]


def pooled_ba(pred, y, W):
    flat = pred.reshape(-1, pred.shape[-1])
    tp = ((flat == 1) & (y == 1)).astype(float).T
    tn = ((flat == 0) & (y == 0)).astype(float).T
    sens = (W @ tp) / (W @ (y == 1).astype(float))[:, None]
    spec = (W @ tn) / (W @ (y == 0).astype(float))[:, None]
    return (0.5 * (sens + spec)).reshape((W.shape[0],) + pred.shape[:-1])


def interval(x):
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


def summarize_pair(sel, fixed):
    y = sel["y"]
    n = len(y)
    pred, inner, test = sel["prediction"], sel["inner_score"], sel["test_ba"]
    thr, res, models = sel["thresholds"], sel["resolutions"], sel["models"]
    rng = np.random.default_rng(BOOT_SEED)
    idx = rng.integers(0, n, (N_BOOT, n))
    W = np.stack([np.bincount(i, minlength=n) for i in idx]).astype(float)
    ones = np.ones((1, n))

    point = pooled_ba(pred, y, ones)[0]
    boot = pooled_ba(pred, y, W)
    cfg_point, cfg_boot = point.mean(-1), boot.mean(-1)

    out = {"n": int(n), "class_sizes": [int((y == 0).sum()), int((y == 1).sum())]}
    all_cfg = cfg_boot.mean((1, 2, 3))
    out["mean_over_configurations"] = [float(cfg_point.mean()), *interval(all_cfg)]

    best = np.unravel_index(np.argmax(cfg_point), cfg_point.shape)
    out["best_configuration"] = {
        "threshold": float(thr[best[0]]), "resolution": int(res[best[1]]), "model": str(models[best[2]]),
        "ba": [float(cfg_point[best]), *interval(cfg_boot[(slice(None),) + best])]}

    folds = 5
    sel_pred = np.zeros((pred.shape[3], n), dtype=int)
    chosen = np.zeros(cfg_point.shape, dtype=int)
    inner_chosen = []
    for rep in range(pred.shape[3]):
        skf = StratifiedKFold(folds, shuffle=True, random_state=42 + rep)
        for f, (_, te) in enumerate(skf.split(np.zeros(n), y)):
            j = np.unravel_index(np.argmax(inner[:, :, :, rep, f]), cfg_point.shape)
            sel_pred[rep, te] = pred[j][rep][te]
            chosen[j] += 1
            inner_chosen.append(inner[j + (rep, f)])
    nested = pooled_ba(sel_pred, y, W).mean(-1)
    out["nested_selection"] = [float(pooled_ba(sel_pred, y, ones)[0].mean()), *interval(nested)]
    out["nested_inner_score"] = float(np.mean(inner_chosen))

    res_boot, res_point = cfg_boot.mean((1, 3)), cfg_point.mean((0, 2))
    out["resolution_mean"] = [[int(res[i]), float(res_point[i]), *interval(res_boot[:, i])] for i in range(len(res))]
    others = res_boot[:, 1:].mean(1)
    out["finest_vs_coarsest"] = {
        "coarsest_minus_others": [float(res_point[0] - res_point[1:].mean()), *interval(res_boot[:, 0] - others)]}

    thr_boot, thr_point = cfg_boot.mean((2, 3)), cfg_point.mean((1, 2))
    out["threshold_mean"] = [[float(thr[i]), float(thr_point[i]), *interval(thr_boot[:, i])] for i in range(len(thr))]
    out["threshold_difference_vs_first"] = [
        [float(thr[i]), float(thr_point[i] - thr_point[0]), *interval(thr_boot[:, i] - thr_boot[:, 0])]
        for i in range(1, len(thr))]

    if fixed is not None:
        fixed_ba, selected_ba = fixed["fixed_ba"], fixed["selected_ba"]
        kgrid = fixed["kgrid"].tolist()
        per_rep = fixed_ba.mean((0, 2, 4))
        diff = per_rep[0] - per_rep[1:].mean(0)
        out["fixed_k"] = {
            "kgrid": kgrid,
            "mean_ba_by_resolution_and_k": fixed_ba.mean((0, 2, 3, 4)).tolist(),
            "coarsest_minus_others": [
                [float(diff[:, j].mean()), float(diff[:, j].std(ddof=1)), int((diff[:, j] > 0).sum())]
                for j in range(len(kgrid))]}
        sel_rep = selected_ba.mean((0, 2, 4))
        d = sel_rep[0] - sel_rep[1:].mean(0)
        out["percentage_rule_coarsest_minus_others"] = [float(d.mean()), float(d.std(ddof=1)), int((d > 0).sum())]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selection-dir", required=True)
    ap.add_argument("--fixed-k-dir", default=None)
    ap.add_argument("--out", default="selection_summary.json")
    a = ap.parse_args()

    summary = {}
    for pair in PAIRS:
        sel = np.load(Path(a.selection_dir) / f"selection_{pair}.npz", allow_pickle=True)
        fixed = None
        if a.fixed_k_dir:
            fixed = np.load(Path(a.fixed_k_dir) / f"fixed_k_{pair}.npz", allow_pickle=True)
        summary[pair] = summarize_pair(sel, fixed)
        s = summary[pair]
        print(f"{pair}: mean {s['mean_over_configurations'][0]:.3f} | "
              f"nested {s['nested_selection'][0]:.3f} [{s['nested_selection'][1]:.3f}, {s['nested_selection'][2]:.3f}] | "
              f"coarsest-minus-others {s['finest_vs_coarsest']['coarsest_minus_others'][0]:+.3f}")
    with open(a.out, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved: {a.out}")


if __name__ == "__main__":
    main()
