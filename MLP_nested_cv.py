"""
MLP_nested_cv.py — 病人層級 nested CV 的 MLP（論文用版本）
============================================================
設定全部依預先指定文件（跑之前已 commit），不要事後調整；要改請另開版本。
  v1：`MLP_預先指定.md`（最後 10 筆、6 個生命徵象摘要）
  v2：`MLP_v2_預先指定.md`（最後 50 筆、另加 4 個變化量特徵）

與舊版 deepLearning.py 的差別：
- 以病人為單位（每人一筆樣本），不再以列切分
- 讀原始 CSV，病人內 LOCF，不建缺失標記（避免「有沒有抽血」捷徑）
- 中位數填補、標準化、調參、epoch 數、門檻都只用訓練病人決定
- 預測 IHCA（= 1 - Outcome）

前處理與外層折與主研究 CardiacPatientData_LSTM/baselines_nested_v2.py 相同，
OOF 預測可與其 RF / LR 逐病人配對比較（見 compare_with_baselines.py）。

執行：
  python MLP_nested_cv.py --analysis primary                       # v1 正式（repeat 1–3）
  python MLP_nested_cv.py --version v2 --analysis primary          # v2 正式（repeat 1–3）
  python MLP_nested_cv.py --version v2 --analysis primary --first-repeat 4   # 確認（repeat 4–6）
  python MLP_nested_cv.py --analysis primary --quick               # 只測試程式能不能跑
"""

import os
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import argparse
import itertools
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, recall_score, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight

ROOT = Path(__file__).resolve().parent
DATA_RAW = ROOT / "Data" / "CardiacPatientData.csv"
RESULTS = ROOT / "results"

# ============================================================
# 常數（與主研究 LSTM_nested_cv_v2.py 相同）
# ============================================================
VITALS = ["SBP", "DBP", "HR", "RR", "BT", "SpO2", "GCS"]
STATIC = ["Age", "Gender"]
LABS = ["Na", "K", "Cl", "Urea", "Ceratinine"]
MIN10_RECORDS = 10             # min10 的定義（紀錄 ≥ 10 筆），不隨視窗長度改變
DELTA_STATS = ["delta_last", "delta_min", "delta_max", "delta_absmean"]
# 各版本的視窗長度與是否加變化量特徵（預先指定）
VERSIONS = {"v1": dict(max_len=10, delta=False), "v2": dict(max_len=50, delta=True)}
N_OUTER, N_INNER = 5, 3
BASE_SEED = 42
N_REPEATS = 3
# 預先指定的生理合理範圍（BT 為 °F）
PLAUSIBLE = {"SBP": (40, 300), "DBP": (20, 200), "HR": (20, 250), "RR": (4, 60),
             "SpO2": (50, 100), "BT": (86, 113), "GCS": (3, 15)}

# 模型設定（預先指定）
GRID = [dict(h=h, d=d, l2=l2) for h, d, l2 in itertools.product([16, 64], [0.2, 0.5], [1e-4, 1e-2])]
LR, BATCH, MAX_EPOCHS, PATIENCE, N_FINAL_SEEDS = 1e-3, 16, 300, 20, 5


# ============================================================
# 1. 資料：規則式前處理（不需 fit，不會洩漏）
# ============================================================
def load_patients(use_labs, min_records, max_len):
    """回傳每位病人最後 max_len 筆（LOCF 後、尚未填補）的序列與標籤。"""
    df = pd.read_csv(DATA_RAW)
    df = df.sort_values("ID", kind="mergesort").reset_index(drop=True)  # 病人內保留原列順序
    df["IHCA"] = 1 - df["Outcome"]                                      # Outcome == 0 代表 IHCA

    for c, (lo, hi) in PLAUSIBLE.items():
        df.loc[(df[c] < lo) | (df[c] > hi), c] = np.nan

    cols = VITALS + STATIC + (LABS if use_labs else [])
    df["_lab_measured"] = df[LABS].notna().any(axis=1).astype(float)  # 捷徑檢查用，模型看不到
    df[cols] = df.groupby("ID", sort=False)[cols].ffill()               # 病人內 LOCF，只用過去

    X, y, ids, nrec, lab_frac = [], [], [], [], []
    for pid, g in df.groupby("ID", sort=False):
        if len(g) < min_records:
            continue
        if g["IHCA"].nunique() != 1:
            raise ValueError(f"病人 {pid} 的 Outcome 不一致")
        X.append(g[cols].values[-max_len:].astype(float))
        y.append(int(g["IHCA"].iloc[-1]))
        ids.append(pid)
        nrec.append(len(g))
        lab_frac.append(g["_lab_measured"].values[-max_len:].mean())
    return X, np.array(y), np.array(ids), np.array(nrec, float), np.array(lab_frac), cols


def summarize(X_list, cols, max_len, delta=False):
    """每位病人的摘要特徵（與主研究 baselines_nested_v2.summarize 相同定義）。
    delta=True 時每項生命徵象另加 4 個「與上一筆的差」特徵（v2）。"""
    t = np.arange(max_len, dtype=float)
    n_vit = 6 + (len(DELTA_STATS) if delta else 0)
    feats, names = [], []
    for x in X_list:
        row = []
        for j, c in enumerate(cols):
            v = x[:, j]
            if c in VITALS:
                ok = ~np.isnan(v)
                vv = v[ok]
                if len(vv) == 0:
                    row += [np.nan] * n_vit
                    continue
                slope = np.polyfit(t[:len(v)][ok], vv, 1)[0] if len(vv) >= 2 else 0.0
                row += [vv[-1], vv.mean(), vv.min(), vv.max(),
                        vv.std() if len(vv) > 1 else 0.0, slope]
                if delta:
                    d = np.diff(vv)
                    row += ([d[-1], d.min(), d.max(), np.abs(d).mean()] if len(d)
                            else [0.0] * len(DELTA_STATS))
            else:
                row.append(v[-1])
        feats.append(row)
    for c in cols:
        if c in VITALS:
            stats = ["last", "mean", "min", "max", "std", "slope"] + (DELTA_STATS if delta else [])
            names += [f"{c}_{s}" for s in stats]
        else:
            names.append(f"{c}_last")
    return np.array(feats, dtype=float), names


# ============================================================
# 2. 模型
# ============================================================
def fold_preprocessor(X_train):
    """只用訓練病人 fit：中位數填補 → 標準化。"""
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler()).fit(X_train)


def build_mlp(n_feat, p):
    reg = tf.keras.regularizers.l2(p["l2"])
    m = tf.keras.Sequential([
        tf.keras.Input(shape=(n_feat,)),
        tf.keras.layers.Dense(p["h"], activation="relu", kernel_regularizer=reg),
        tf.keras.layers.Dropout(p["d"]),
        tf.keras.layers.Dense(p["h"], activation="relu", kernel_regularizer=reg),
        tf.keras.layers.Dropout(p["d"]),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ])
    m.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=LR), loss="binary_crossentropy")
    return m


def set_seed(s):
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(int(s))


def balanced_weights(y):
    w = compute_class_weight("balanced", classes=np.array([0, 1]), y=y)
    return {0: float(w[0]), 1: float(w[1])}


def youden_threshold(y, p):
    fpr, tpr, thr = roc_curve(y, p)
    return float(np.clip(thr[int(np.argmax(tpr - fpr))], 1e-6, 1 - 1e-6))


def predict(m, X):
    return m(X.astype("float32"), training=False).numpy().ravel()


def inner_search(X_tr, y_tr, seed, grid, max_epochs):
    """內層 3 折：選參數（平均 AUC 最高）、epoch 數（最佳 epoch 中位數）、門檻（OOF Youden）。"""
    inner = list(StratifiedKFold(N_INNER, shuffle=True, random_state=seed).split(X_tr, y_tr))
    prepared = []
    for itr, iva in inner:
        pp = fold_preprocessor(X_tr[itr])               # 內層也只用內層訓練病人 fit
        prepared.append((itr, iva, pp.transform(X_tr[itr]), pp.transform(X_tr[iva])))

    best = None
    for gi, p in enumerate(grid):
        aucs, epochs = [], []
        oof = np.full(len(y_tr), np.nan)
        for k, (itr, iva, Xa, Xb) in enumerate(prepared):
            set_seed(seed * 100 + gi * 10 + k)
            m = build_mlp(Xa.shape[1], p)
            es = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=PATIENCE,
                                                  restore_best_weights=True)
            h = m.fit(Xa, y_tr[itr], epochs=max_epochs, batch_size=BATCH,
                      validation_data=(Xb, y_tr[iva]), class_weight=balanced_weights(y_tr[itr]),
                      callbacks=[es], verbose=0)
            epochs.append(int(np.argmin(h.history["val_loss"])) + 1)
            oof[iva] = predict(m, Xb)
            aucs.append(roc_auc_score(y_tr[iva], oof[iva]))
        score = float(np.mean(aucs))
        if best is None or score > best["score"]:       # 平手取網格中先出現者
            best = dict(params=p, score=score, epochs=int(np.median(epochs)),
                        thr=youden_threshold(y_tr, oof))
    return best


def fit_final(X_tr, y_tr, p, n_epochs, seeds):
    """外層訓練病人全部用來訓練（固定 epoch，無驗證集），回傳多 seed 模型。"""
    models = []
    for s in seeds:
        set_seed(s)
        m = build_mlp(X_tr.shape[1], p)
        m.fit(X_tr, y_tr, epochs=n_epochs, batch_size=BATCH,
              class_weight=balanced_weights(y_tr), verbose=0)
        models.append(m)
    return models


def bootstrap_ci(y, p, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    a = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) == 2:
            a.append(roc_auc_score(y[i], p[i]))
    return np.percentile(a, [2.5, 97.5])


def shortcut_probe(v, y, tr, te):
    m = LogisticRegression().fit(v[tr, None], y[tr])
    return roc_auc_score(y[te], m.predict_proba(v[te, None])[:, 1])


# ============================================================
# 3. 主流程
# ============================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--analysis", choices=["primary", "no_labs", "min10"], default="primary")
    ap.add_argument("--version", choices=list(VERSIONS), default="v1")
    ap.add_argument("--repeats", type=int, default=N_REPEATS)
    ap.add_argument("--first-repeat", type=int, default=1,
                    help="從第幾個 repeat 開始（確認分析用 4，見 MLP_v2_預先指定.md）")
    ap.add_argument("--quick", action="store_true", help="只測試程式能跑（1 repeat、2 組參數、少量 epoch）")
    ap.add_argument("--one-fold", action="store_true",
                    help="只跑一個尚未完成的折就結束（exit code 3），由 run_mlp.ps1 重複呼叫。"
                         "每折結果存在 ckpt 資料夾，中斷後重跑會接續。只改執行方式，結果與一次跑完相同")
    ap.add_argument("--results-dir", default=None,
                    help="結果與 ckpt 的資料夾（預設 results/）；quick 測試時指定才會寫檔，用來核對")
    a = ap.parse_args()
    results_dir = Path(a.results_dir) if a.results_dir else RESULTS
    tf.config.experimental.enable_op_determinism()

    ver = VERSIONS[a.version]
    use_labs = a.analysis != "no_labs"
    min_records = MIN10_RECORDS if a.analysis == "min10" else 1
    X_list, y, ids, nrec, lab_frac, cols = load_patients(use_labs, min_records, ver["max_len"])
    X, names = summarize(X_list, cols, ver["max_len"], ver["delta"])
    grid, max_epochs, n_seeds, repeats = GRID, MAX_EPOCHS, N_FINAL_SEEDS, a.repeats
    if a.quick:
        grid, max_epochs, n_seeds, repeats = GRID[:2], 5, 1, 1
    # v1、repeat 1 起的檔名與舊版相同（mlp_<analysis>）
    tag = (f"mlp{'' if a.version == 'v1' else '_' + a.version}_{a.analysis}"
           f"{f'_r{a.first_repeat}' if a.first_repeat != 1 else ''}{'_quick' if a.quick else ''}")
    ckpt_dir = results_dir / f"ckpt_{tag}"
    if a.one_fold:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
    print(f"[{tag}] 病人 {len(y)}，IHCA {y.sum()}，視窗 {ver['max_len']} 筆，特徵 {X.shape[1]} 個"
          f"{'（quick 測試，結果不可用）' if a.quick else ''}")

    fold_rows, oof_rows = [], []
    ran_one = False
    t0 = time.time()
    for r in range(a.first_repeat - 1, a.first_repeat - 1 + repeats):
        seed = BASE_SEED + r
        outer = StratifiedKFold(N_OUTER, shuffle=True, random_state=seed)
        for f, (tr, te) in enumerate(outer.split(X, y), start=1):
            ckpt = ckpt_dir / f"r{r + 1}_f{f}.pkl"
            if a.one_fold and ckpt.exists():            # 已完成的折：讀回結果
                saved = pd.read_pickle(ckpt)
                fold_rows.append(saved["fold_row"])
                oof_rows += saved["oof_rows"]
                continue
            if a.one_fold and ran_one:                  # 本程序已跑完一折：結束，由外部迴圈重開
                print(f"  （本次程序完成一折，{time.time() - t0:.0f} 秒；尚有未完成的折）", flush=True)
                sys.exit(3)
            ran_one = True
            inner_seed = seed * 10 + f
            best = inner_search(X[tr], y[tr], inner_seed, grid, max_epochs)
            pp = fold_preprocessor(X[tr])               # 外層：只用外層訓練病人 fit
            Xtr, Xte = pp.transform(X[tr]), pp.transform(X[te])
            models = fit_final(Xtr, y[tr], best["params"], best["epochs"],
                               [inner_seed * 100 + s for s in range(n_seeds)])
            p = np.mean([predict(m, Xte) for m in models], axis=0)
            pred = (p >= best["thr"]).astype(int)
            fold_rows.append({
                "repeat": r + 1, "fold": f, "n_test": len(te), "n_ihca_test": int(y[te].sum()),
                "auc": roc_auc_score(y[te], p), "threshold": best["thr"],
                "recall": recall_score(y[te], pred, zero_division=0),
                "precision": precision_score(y[te], pred, zero_division=0),
                "inner_auc": best["score"], "epochs": best["epochs"],
                **{f"param_{k}": v for k, v in best["params"].items()},
                "probe_nrec_auc": shortcut_probe(nrec, y, tr, te),
                "probe_lab_frac_auc": shortcut_probe(lab_frac, y, tr, te)})
            new_oof = [{"repeat": r + 1, "fold": f, "ID": ids[i], "y": int(y[i]),
                        "proba": float(pi), "pred": int(pi >= best["thr"])}
                       for i, pi in zip(te, p)]
            oof_rows += new_oof
            if a.one_fold:
                pd.to_pickle({"fold_row": fold_rows[-1], "oof_rows": new_oof}, ckpt)
            fr = fold_rows[-1]
            print(f"  repeat {r + 1} fold {f}：AUC {fr['auc']:.3f}  參數 {best['params']}  "
                  f"epoch {best['epochs']}  門檻 {best['thr']:.3f}  （{time.time() - t0:.0f} 秒）",
                  flush=True)

    folds, oof = pd.DataFrame(fold_rows), pd.DataFrame(oof_rows)
    o1 = oof[oof.repeat == oof.repeat.min()]            # 第一個 repeat（預設 1；確認分析為 4）
    lo, hi = bootstrap_ci(o1.y.values, o1.proba.values)
    summary = pd.DataFrame([{
        "analysis": a.analysis, "n_patients": len(y), "n_ihca": int(y.sum()), "n_features": X.shape[1],
        "auc_mean": folds.auc.mean(), "auc_sd": folds.auc.std(ddof=1),
        "pooled_auc_r1": roc_auc_score(o1.y, o1.proba), "ci_low": lo, "ci_high": hi,
        "recall_mean": folds.recall.mean(), "precision_mean": folds.precision.mean(),
        "probe_nrec_auc_mean": folds.probe_nrec_auc.mean(),
        "probe_lab_frac_auc_mean": folds.probe_lab_frac_auc.mean()}])

    if a.quick and not a.results_dir:
        print("quick 測試完成，不寫入結果檔。")
        return
    results_dir.mkdir(exist_ok=True)
    folds.to_csv(results_dir / f"{tag}_folds.csv", index=False)
    oof.to_csv(results_dir / f"{tag}_oof.csv", index=False)
    summary.to_csv(results_dir / f"{tag}_summary.csv", index=False)
    print(summary.round(3).T.to_string(header=False))


if __name__ == "__main__":
    main()
