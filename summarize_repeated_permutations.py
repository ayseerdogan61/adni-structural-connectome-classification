#!/usr/bin/env python3
import argparse
import glob
import json
from pathlib import Path

import numpy as np

PAIRS = ["CN_AD", "CN_MCI", "MCI_AD"]
THRESHOLDS = ["05", "10", "15", "20"]
RESOLUTIONS = [156, 256, 356, 456, 556, 656, 756, 856, 956, 1056]
MODELS = ["LogReg", "RandomForest", "SVM-RBF"]
THRESHOLD_VALUES = [0.05, 0.10, 0.15, 0.20]


def observed_array(results_dir, pair, measure, covariates, key):
    tag = "_cov" if covariates else ""
    obs = np.zeros((4, 10, 3))
    for ti, t in enumerate(THRESHOLDS):
        path = Path(results_dir) / f"results_node_thresh{t}" / f"{pair}__{measure}{tag}.json"
        with open(path) as f:
            results = json.load(f)["results"]
        for ri, r in enumerate(RESOLUTIONS):
            for mi, m in enumerate(MODELS):
                obs[ti, ri, mi] = results[str(r)][m][key]
    return obs


def slope(by_resolution):
    x = np.log(RESOLUTIONS) - np.log(RESOLUTIONS).mean()
    return float((x * (by_resolution - by_resolution.mean())).sum() / (x * x).sum())


def summarize(obs, null):
    B = null.shape[0]
    pval = lambda ge: float((1 + ge) / (1 + B))
    out = {"permutations": int(B), "observed_mean": float(obs.mean()), "null_mean": float(null.mean())}
    out["p_mean_all"] = pval((null.mean((1, 2, 3)) >= obs.mean()).sum())
    out["p_by_threshold"] = [pval((null.mean((2, 3))[:, i] >= obs.mean((1, 2))[i]).sum()) for i in range(4)]
    out["p_by_resolution"] = [pval((null.mean((1, 3))[:, i] >= obs.mean((0, 2))[i]).sum()) for i in range(10)]
    s_obs = slope(obs.mean((0, 2)))
    s_null = np.array([slope(null[b].mean((0, 2))) for b in range(B)])
    out["slope"] = s_obs
    out["p_slope"] = pval((np.abs(s_null) >= abs(s_obs)).sum())
    cfg_p = np.array([[[pval((null[:, a, b, c] >= obs[a, b, c]).sum()) for c in range(3)]
                       for b in range(10)] for a in range(4)])
    out["configurations_p_below_0.05"] = int((cfg_p < 0.05).sum())
    best = np.unravel_index(obs.argmax(), obs.shape)
    null_max = null.reshape(B, -1).max(1)
    out["best_configuration"] = {
        "threshold": THRESHOLD_VALUES[best[0]], "resolution": RESOLUTIONS[best[1]], "model": MODELS[best[2]],
        "ba": float(obs[best]), "p_uncorrected": float(cfg_p[best]),
        "p_family_wise": pval((null_max >= obs.max()).sum())}
    out["null_maximum_95th_percentile"] = float(np.percentile(null_max, 95))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", required=True)
    ap.add_argument("--null-dir", required=True)
    ap.add_argument("--measure", default="sift_invnodevol_radius2_count")
    ap.add_argument("--covariates", action="store_true")
    ap.add_argument("--observed-key", default="ba")
    ap.add_argument("--out", default="permutation_summary.json")
    a = ap.parse_args()

    tag = "_cov" if a.covariates else ""
    summary = {}
    for pair in PAIRS:
        files = sorted(glob.glob(str(Path(a.null_dir) / f"{pair}__{a.measure}{tag}" / "perm_*.npz")))
        null = np.concatenate([np.load(f)["ba"] for f in files])
        obs = observed_array(a.results_dir, pair, a.measure, a.covariates, a.observed_key)
        summary[pair] = summarize(obs, null)
        s = summary[pair]
        print(f"{pair}: mean BA {s['observed_mean']:.3f} (null {s['null_mean']:.3f}) p={s['p_mean_all']:.3f} | "
              f"best {s['best_configuration']['ba']:.3f} family-wise p={s['best_configuration']['p_family_wise']:.3f}")
    with open(a.out, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved: {a.out}")


if __name__ == "__main__":
    main()
