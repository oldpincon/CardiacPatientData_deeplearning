"""
compare_with_baselines.py — MLP 與主研究 RF / LR 的配對 DeLong 檢定（見 MLP_預先指定.md）
==========================================================================================
- 讀本 repo 的 results/mlp_<analysis>_oof.csv，
  與 ../CardiacPatientData_LSTM/results_baselines_v2_<analysis>_oof.csv（唯讀，不複製）
- 先確認兩邊 repeat 1 的病人、標籤、折分配完全相同，不同就報錯
- Repeat 1 OOF 預測：MLP vs RF、MLP vs LR，3 個分析共 6 個檢定，Holm 校正
- DeLong 用快速演算法（Sun & Xu, 2014），與主研究 delong_v2.py 相同

執行：python compare_with_baselines.py
輸出：results/delong_mlp_vs_baselines.csv
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parent
MAIN_REPO = ROOT.parent / "CardiacPatientData_LSTM"
ANALYSES = ["primary", "no_labs", "min10"]
BASELINES = ["RF", "LR"]


def _midrank(x):
    order = np.argsort(x, kind="mergesort")
    z = x[order]
    ranks = np.empty(len(x))
    i = 0
    while i < len(x):
        j = i
        while j < len(x) and z[j] == z[i]:
            j += 1
        ranks[i:j] = 0.5 * (i + j - 1) + 1            # 同分取平均名次
        i = j
    out = np.empty(len(x))
    out[order] = ranks
    return out


def delong_cov(y, preds):
    """preds：(k 個方法, n 位病人)。回傳各方法 AUC 與共變異數矩陣。"""
    pos, neg = preds[:, y == 1], preds[:, y == 0]
    m, n = pos.shape[1], neg.shape[1]
    tx = np.array([_midrank(p) for p in pos])
    ty = np.array([_midrank(p) for p in neg])
    tz = np.array([_midrank(p) for p in np.hstack([pos, neg])])
    aucs = tz[:, :m].sum(axis=1) / m / n - (m + 1.0) / 2.0 / n
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    return aucs, np.atleast_2d(np.cov(v01)) / m + np.atleast_2d(np.cov(v10)) / n


def delong_test(y, pa, pb):
    aucs, cov = delong_cov(y, np.vstack([pa, pb]))
    diff = aucs[0] - aucs[1]
    se = np.sqrt(cov[0, 0] + cov[1, 1] - 2 * cov[0, 1])
    z = diff / se
    return aucs[0], aucs[1], diff, diff - 1.96 * se, diff + 1.96 * se, z, 2 * norm.sf(abs(z))


def holm(p):
    p = np.asarray(p)
    adj, running = np.empty(len(p)), 0.0
    for rank, i in enumerate(np.argsort(p)):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(running, 1.0)
    return adj


def main():
    rows = []
    for a in ANALYSES:
        mlp = pd.read_csv(ROOT / "results" / f"mlp_{a}_oof.csv")
        base = pd.read_csv(MAIN_REPO / f"results_baselines_v2_{a}_oof.csv")
        m1 = mlp[mlp.repeat == 1].set_index("ID").sort_index()
        for b in BASELINES:
            b1 = base[(base.model == b) & (base.repeat == 1)].set_index("ID").sort_index()
            if not (m1.index.equals(b1.index) and (m1.y == b1.y).all() and (m1.fold == b1.fold).all()):
                raise ValueError(f"{a}：MLP 與 {b} 的病人、標籤或折分配不同，不能配對比較")
            res = delong_test(m1.y.values, m1.proba.values, b1.proba.values)
            rows.append(dict(zip(["analysis", "method_a", "method_b", "n_patients", "n_ihca",
                                  "auc_a", "auc_b", "diff", "diff_ci_low", "diff_ci_high", "z", "p"],
                                 [a, "MLP", b, len(m1), int(m1.y.sum()), *res])))
    out = pd.DataFrame(rows)
    out["p_holm"] = holm(out.p)
    out.to_csv(ROOT / "results" / "delong_mlp_vs_baselines.csv", index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
