"""
compare_mlp_v2.py — MLP v2 的比較與長度捷徑檢查（見 MLP_v2_預先指定.md）
======================================================================
- 主要：v2 vs v1，每個分析、每個 repeat 配對 DeLong，分析內 Holm 校正（3 個檢定）
- 次要：v2 vs RF、v2 vs RF_len50（主研究結果，唯讀），分析內 Holm 校正（6 個檢定）
- 長度捷徑：同長度組內 AUC（< 20、20–49、≥ 50 筆），只描述，不檢定
- 判定：3 個分析中至少 2 個，v2 的 repeat 平均 AUC 與同長度組內 AUC 都高於 v1 → 進步
- 配對前核對病人、標籤、折分配完全相同，不同就報錯

執行：python compare_mlp_v2.py                    # repeat 1–3
      python compare_mlp_v2.py --first-repeat 4   # 確認分析（repeat 4–6）
輸出：results/delong_mlp_v2<_r4>.csv、results/length_matched_mlp_v2<_r4>.csv
"""

import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from compare_with_baselines import MAIN_REPO, ROOT, delong_test, holm
from MLP_nested_cv import MIN10_RECORDS, load_patients

ANALYSES = ["primary", "no_labs", "min10"]
BINS = [0, 20, 50, np.inf]            # 長度組，與主研究 length_check_v5.py 相同


def matched_auc(y, score, strata):
    """同組內 IHCA × 非 IHCA 配對中，IHCA 分數較高的比例（同分算 0.5）。與主研究相同。"""
    num = den = 0.0
    for g in np.unique(strata):
        m = strata == g
        d = score[m & (y == 1)][:, None] - score[m & (y == 0)][None, :]
        num += (d > 0).sum() + 0.5 * (d == 0).sum()
        den += d.size
    return num / den


def sources(a, suffix):
    """方法名稱 → OOF 預測表（ID, repeat, fold, y, proba）。"""
    res = ROOT / "results"
    base = pd.read_csv(MAIN_REPO / f"results_baselines_v2_{a}{suffix}_oof.csv")
    len50 = pd.read_csv(MAIN_REPO / f"results_baselines_v2_len50_{a}{suffix}_oof.csv")
    return {"MLP_v2": pd.read_csv(res / f"mlp_v2_{a}{suffix}_oof.csv"),
            "MLP_v1": pd.read_csv(res / f"mlp_{a}{suffix}_oof.csv"),
            "RF": base[base.model == "RF"],
            "RF_len50": len50[len50.model == "RF"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--first-repeat", type=int, default=1)
    a_ = ap.parse_args()
    repeats = list(range(a_.first_repeat, a_.first_repeat + 3))
    suffix = f"_r{a_.first_repeat}" if a_.first_repeat != 1 else ""

    test_rows, auc_rows = [], []
    for a in ANALYSES:
        _, y_all, ids, nrec, _, _ = load_patients(a != "no_labs",
                                                  MIN10_RECORDS if a == "min10" else 1, 10)
        nrec_by_id = pd.Series(nrec, index=ids)
        src = sources(a, suffix)
        rows_a = []
        for r in repeats:
            per = {}
            for name, df in src.items():
                d = df[df.repeat == r].set_index("ID").sort_index()
                if len(d) == 0:
                    raise ValueError(f"{a}：{name} 沒有 repeat {r} 的結果")
                per[name] = d
            ref = per["MLP_v2"]
            for name, d in per.items():
                if not (d.index.equals(ref.index) and (d.y == ref.y).all() and (d.fold == ref.fold).all()):
                    raise ValueError(f"{a} repeat {r}：{name} 與 MLP_v2 的病人、標籤或折分配不同")
            y = ref.y.values
            strata = np.digitize(nrec_by_id.reindex(ref.index).values, BINS[1:-1])
            for name, d in per.items():
                auc_rows.append({"analysis": a, "repeat": r, "model": name,
                                 "auc": roc_auc_score(y, d.proba),
                                 "auc_length_matched": matched_auc(y, d.proba.values, strata)})
            auc_rows.append({"analysis": a, "repeat": r, "model": "只用紀錄筆數",
                             "auc": roc_auc_score(y, -nrec_by_id.reindex(ref.index).values),
                             "auc_length_matched": matched_auc(
                                 y, -nrec_by_id.reindex(ref.index).values.astype(float), strata)})
            for other, kind in [("MLP_v1", "主要"), ("RF", "次要"), ("RF_len50", "次要")]:
                res = delong_test(y, ref.proba.values, per[other].proba.values)
                rows_a.append(dict(zip(
                    ["analysis", "kind", "repeat", "method_a", "method_b", "n_patients", "n_ihca",
                     "auc_a", "auc_b", "diff", "diff_ci_low", "diff_ci_high", "z", "p"],
                    [a, kind, r, "MLP_v2", other, len(y), int(y.sum()), *res])))
        t = pd.DataFrame(rows_a)
        for kind in ["主要", "次要"]:                 # 分析內、依比較類別分別 Holm
            m = t.kind == kind
            t.loc[m, "p_holm"] = holm(t.loc[m, "p"])
        test_rows.append(t)

    tests = pd.concat(test_rows, ignore_index=True)
    aucs = pd.DataFrame(auc_rows)
    mean = aucs.groupby(["analysis", "model"], sort=False)[["auc", "auc_length_matched"]].mean()
    tests.to_csv(ROOT / "results" / f"delong_mlp_v2{suffix}.csv", index=False)
    mean.reset_index().to_csv(ROOT / "results" / f"length_matched_mlp_v2{suffix}.csv", index=False)

    print(f"repeat {repeats[0]}–{repeats[-1]} 平均（auc：一般 AUC；auc_length_matched：同長度組內 AUC）：")
    print(mean.round(3).to_string())
    print("\n配對 DeLong（分析內 Holm）：")
    print(tests[["analysis", "kind", "repeat", "method_b", "auc_a", "auc_b", "diff", "p", "p_holm"]]
          .round(3).to_string(index=False))

    wins = [a for a in ANALYSES
            if mean.loc[(a, "MLP_v2"), "auc"] > mean.loc[(a, "MLP_v1"), "auc"]
            and mean.loc[(a, "MLP_v2"), "auc_length_matched"] > mean.loc[(a, "MLP_v1"), "auc_length_matched"]]
    print(f"\n判定：v2 在 {len(wins)}/3 個分析中一般 AUC 與同長度組內 AUC 都高於 v1 {wins} → "
          f"{'進步' if len(wins) >= 2 else '未判定進步'}")


if __name__ == "__main__":
    main()
