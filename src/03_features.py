"""Build a leakage-free supervised feature dataset from the 38-month panel.

Input : outputs/panel_38m.parquet  (1,036 series x 38 months, 2014-06 .. 2017-07)
Output: outputs/train_features.parquet, val_features.parquet, test_features.parquet

Target: `sales_30d` of the row's own month t.

Features
  * AR lags of sales_30d: lag_1, lag_2, lag_3, lag_6, lag_12
  * Rolling stats on sales_30d.shift(1): rolling_mean_3/std_3, rolling_mean_6/std_6
  * mom_diff_1 = lag_1 - lag_2 ; yoy_ratio = lag_1 / (lag_12 + 1)
  * Calendar / exogenous: month_sin, month_cos, holidays, onpromotion, oil_mean,
    oil_lag_1, promo_lag_1. The month-t values of holidays / onpromotion / oil_mean
    are "known-future" covariates (the Kaggle test period ships promotions, the
    holiday calendar and oil prices), so they are not target leakage.
  * Smoothed target encodings (mean, std of sales_30d) for store_nbr, family,
    cluster and (store_nbr, family), sigmoid-shrunk toward the fit-set prior. Val/test rows use encodings fitted on the full
    Train split only. Train rows use out-of-fold encodings (4 contiguous 4-month
    blocks), so no train row's encoding contains its own target.

Split (month numbers are 1-based; month_idx = month - 1)
  burn-in : months  1-12 (month_idx  0-11) dropped (lag_12 needs 12 prior months)
  train   : months 13-28 (month_idx 12-27)  2015-06 .. 2016-09  (16 months)
  val     : months 29-33 (month_idx 28-32)  2016-10 .. 2017-02  ( 5 months)
  test    : months 34-38 (month_idx 33-37)  2017-03 .. 2017-07  ( 5 months)
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA, OUT = ROOT / "data", ROOT / "outputs"

KEYS = ["store_nbr", "family"]
TARGET = "sales_30d"
BURN_IN = 12
TRAIN_IDX = range(12, 28)
VAL_IDX = range(28, 33)
TEST_IDX = range(33, 38)
N_OOF_FOLDS = 4          # contiguous 4-month blocks inside train
# Sigmoid smoothing (category_encoders style): w = 1 / (1 + exp(-(n - k) / f)),
# enc = w * stat_group + (1 - w) * stat_prior. A linear pseudo-count blend is a poor
# fit here: series differ by orders of magnitude, so blending a 16-row series'
# variance with the global variance flattens every store_family std to ~global std,
# and the train OOF fits (n=12) would be shrunk differently from val/test (n=16).
TE_MIN_SAMPLES = 5       # k: group size at which w = 0.5
TE_SMOOTHING = 1.0       # f: steepness of the transition
TE_GROUPS = {
    "store": ["store_nbr"],
    "family": ["family"],
    "cluster": ["cluster"],
    "store_family": ["store_nbr", "family"],
}
LAGS = [1, 2, 3, 6, 12]
ROLL_WINDOWS = [3, 6]


# --------------------------------------------------------------------------- load
def load_panel() -> pd.DataFrame:
    panel = pd.read_parquet(OUT / "panel_38m.parquet")
    stores = pd.read_csv(DATA / "stores.csv", usecols=["store_nbr", "cluster"])
    panel = panel.merge(stores, on="store_nbr", how="left", validate="many_to_one")
    assert panel["cluster"].notna().all(), "store without cluster"
    panel["cluster"] = panel["cluster"].astype("int16")

    months = np.sort(panel["month"].unique())
    panel["month_idx"] = panel["month"].map({m: i for i, m in enumerate(months)}).astype("int16")
    panel = panel.sort_values(KEYS + ["month_idx"]).reset_index(drop=True)

    n_series = panel.groupby(KEYS).ngroups
    assert len(months) == 38 and len(panel) == n_series * 38, "panel is not a full balanced grid"
    return panel


# ----------------------------------------------------------------------- features
def add_time_features(panel: pd.DataFrame) -> pd.DataFrame:
    """All features here use strictly past values of sales (shift >= 1 within series)."""
    df = panel.copy()
    g = df.groupby(KEYS, sort=False)

    for k in LAGS:
        df[f"lag_{k}"] = g[TARGET].shift(k)

    past = g[TARGET].shift(1)  # sales up to t-1 only
    gp = past.groupby([df[k] for k in KEYS], sort=False)
    for w in ROLL_WINDOWS:
        df[f"rolling_mean_{w}"] = gp.transform(lambda s: s.rolling(w, min_periods=w).mean())
        df[f"rolling_std_{w}"] = gp.transform(lambda s: s.rolling(w, min_periods=w).std())

    df["mom_diff_1"] = df["lag_1"] - df["lag_2"]
    df["yoy_ratio"] = df["lag_1"] / (df["lag_12"] + 1.0)

    cal_month = df["month"].dt.month
    df["month_sin"] = np.sin(2 * np.pi * cal_month / 12)
    df["month_cos"] = np.cos(2 * np.pi * cal_month / 12)
    df["oil_lag_1"] = g["oil_mean"].shift(1)
    df["promo_lag_1"] = g["onpromotion"].shift(1)
    return df


# ---------------------------------------------------------------- target encoding
def fit_te(fit_df: pd.DataFrame, cols: list[str]) -> tuple[pd.DataFrame, float, float]:
    """Smoothed mean/std of the target per group, shrunk toward the fit-set prior."""
    prior_mean = fit_df[TARGET].mean()
    prior_std = fit_df[TARGET].std()
    st = fit_df.groupby(cols)[TARGET].agg(n="size", mean="mean", std="std")
    st["std"] = st["std"].fillna(prior_std)
    w = 1.0 / (1.0 + np.exp(-(st["n"] - TE_MIN_SAMPLES) / TE_SMOOTHING))
    enc = pd.DataFrame({
        "mean": w * st["mean"] + (1 - w) * prior_mean,
        # blend on the std scale: the global variance (~1.8e9) would otherwise put a
        # ~1.3k floor under small series even at w = 0.999
        "std": w * st["std"] + (1 - w) * prior_std,
    })
    return enc, prior_mean, prior_std


def apply_te(df: pd.DataFrame, cols: list[str], name: str, enc, prior_mean, prior_std) -> pd.DataFrame:
    out = df[cols].merge(enc, left_on=cols, right_index=True, how="left")
    return pd.DataFrame({
        f"te_{name}_mean": out["mean"].fillna(prior_mean).to_numpy(),
        f"te_{name}_std": out["std"].fillna(prior_std).to_numpy(),
    }, index=df.index)


def add_target_encodings(train: pd.DataFrame, others: list[pd.DataFrame]):
    """Val/test: encodings fitted on all of train. Train: out-of-fold (time blocks)."""
    fold = (train["month_idx"] - TRAIN_IDX.start) // (len(TRAIN_IDX) // N_OOF_FOLDS)
    train_parts, other_parts = [], [[] for _ in others]
    for name, cols in TE_GROUPS.items():
        enc = fit_te(train, cols)
        for i, o in enumerate(others):
            other_parts[i].append(apply_te(o, cols, name, *enc))
        oof = []
        for f in sorted(fold.unique()):
            in_f = fold == f
            oof.append(apply_te(train[in_f], cols, name, *fit_te(train[~in_f], cols)))
        train_parts.append(pd.concat(oof).loc[train.index])
    train = pd.concat([train] + train_parts, axis=1)
    others = [pd.concat([o] + parts, axis=1) for o, parts in zip(others, other_parts)]
    return train, others


# --------------------------------------------------------------------- pipeline
ID_COLS = ["store_nbr", "family", "cluster", "month", "month_idx"]


def build(panel: pd.DataFrame):
    df = add_time_features(panel)
    df = df[df["month_idx"] >= BURN_IN]
    train = df[df["month_idx"].isin(TRAIN_IDX)].copy()
    val = df[df["month_idx"].isin(VAL_IDX)].copy()
    test = df[df["month_idx"].isin(TEST_IDX)].copy()
    train, (val, test) = add_target_encodings(train, [val, test])

    feat_cols = [c for c in train.columns if c not in ID_COLS + [TARGET]]
    order = ID_COLS + feat_cols + [TARGET]
    return [d[order].reset_index(drop=True) for d in (train, val, test)], feat_cols


# ------------------------------------------------------------------ verification
def verify(panel, splits, feat_cols):
    train, val, test = splits
    n_series = panel.groupby(KEYS).ngroups
    te_cols = [c for c in feat_cols if c.startswith("te_")]
    time_cols = [c for c in feat_cols if c not in te_cols]
    print("\n=== VERIFICATION ===")

    # 1. sizes, NaNs/infs
    for name, d, idx in [("train", train, TRAIN_IDX), ("val", val, VAL_IDX), ("test", test, TEST_IDX)]:
        assert set(d["month_idx"]) == set(idx), f"{name}: wrong months"
        assert len(d) == n_series * len(idx), f"{name}: rows != series x months"
        assert d.groupby(KEYS).size().eq(len(idx)).all(), f"{name}: unbalanced series"
        n_nan = int(d.isna().sum().sum())
        n_inf = int(np.isinf(d[feat_cols + [TARGET]].to_numpy(dtype=float)).sum())
        assert n_nan == 0 and n_inf == 0, f"{name}: {n_nan} NaNs, {n_inf} infs"
        print(f"[ok] {name:5s}: {len(d):6,} rows = {n_series} x {len(idx):2d} months "
              f"({d.month.min():%Y-%m} .. {d.month.max():%Y-%m}), NaN=0, inf=0")

    # 2. chronological, disjoint split
    assert train.month.max() < val.month.min() and val.month.max() < test.month.min()
    assert panel["month_idx"].min() == 0 and train["month_idx"].min() == BURN_IN
    print("[ok] splits are disjoint and strictly chronological; burn-in months 0-11 dropped")

    # 3. lags exactly equal the panel value k months earlier
    all_rows = pd.concat(splits, ignore_index=True)
    ref = panel.set_index(KEYS + ["month_idx"])[TARGET]
    for k in LAGS:
        key = pd.MultiIndex.from_arrays([all_rows.store_nbr, all_rows.family, all_rows.month_idx - k])
        assert np.allclose(all_rows[f"lag_{k}"].to_numpy(), ref.reindex(key).to_numpy()), f"lag_{k} mismatch"
    print(f"[ok] lag_k == sales_30d at month t-k for k in {LAGS}")

    # 4. target is not a feature, and no feature is a copy of the target
    assert TARGET not in feat_cols
    copies = [c for c in feat_cols if np.allclose(all_rows[c], all_rows[TARGET])]
    assert not copies, f"features identical to target: {copies}"
    print("[ok] target is not among features and no feature equals the target")

    # 5. future-perturbation tests: scramble sales from month t0 onward and rebuild.
    #    Every time feature of rows with month_idx <= t0 must be unchanged.
    rng = np.random.default_rng(0)
    base = pd.concat(splits, ignore_index=True).set_index(KEYS + ["month_idx"]).sort_index()
    for t0 in (BURN_IN, 20, VAL_IDX.start, TEST_IDX.start, 37):
        pert = panel.copy()
        m = pert["month_idx"] >= t0
        pert.loc[m, TARGET] = pert.loc[m, TARGET] * rng.uniform(0.1, 10, m.sum()) + rng.uniform(0, 1e4, m.sum())
        p_splits, _ = build(pert)
        new = pd.concat(p_splits, ignore_index=True).set_index(KEYS + ["month_idx"]).sort_index()
        past = base.index.get_level_values("month_idx") <= t0
        assert np.allclose(base.loc[past, time_cols], new.loc[past, time_cols]), f"time features leak (t0={t0})"
        msg = f"rows <= month_idx {t0}: time features unchanged"
        if t0 >= VAL_IDX.start:
            # target encodings depend only on train-period targets
            assert np.allclose(base[te_cols], new[te_cols]), f"target encodings leak (t0={t0})"
            msg += "; all target encodings unchanged"
        later = ~past
        if later.any():  # sanity: the test is sensitive (later lags do change)
            assert not np.allclose(base.loc[later, "lag_1"], new.loc[later, "lag_1"])
        print(f"[ok] perturb sales at month_idx >= {t0:2d} -> {msg}")

    # 6. train out-of-fold encodings never use their own fold's target
    fold = (train["month_idx"] - TRAIN_IDX.start) // (len(TRAIN_IDX) // N_OOF_FOLDS)
    for f in sorted(fold.unique()):
        pert = panel.copy()
        months_f = train.loc[fold == f, "month_idx"].unique()
        m = pert["month_idx"].isin(months_f)
        pert.loc[m, TARGET] *= 3.0
        p_train = build(pert)[0][0]
        assert np.allclose(train.loc[fold == f, te_cols], p_train.loc[fold == f, te_cols]), f"OOF fold {f} leaks"
    print(f"[ok] train target encodings are out-of-fold ({N_OOF_FOLDS} folds): changing a fold's "
          "targets leaves that fold's encodings unchanged")
    print("ZERO NaNs, ZERO leakage detected.")


def main():
    panel = load_panel()
    splits, feat_cols = build(panel)
    verify(panel, splits, feat_cols)

    for name, d in zip(("train", "val", "test"), splits):
        d.to_parquet(OUT / f"{name}_features.parquet", index=False)
        print(f"saved: {OUT / f'{name}_features.parquet'}  shape={d.shape}")

    print(f"\n{len(feat_cols)} features: {feat_cols}")
    with pd.option_context("display.float_format", "{:,.3f}".format, "display.width", 180,
                           "display.max_rows", 100):
        print(splits[0][feat_cols + [TARGET]].describe().T[["mean", "std", "min", "max"]])
        corr = splits[0][feat_cols + [TARGET]].corr(method="spearman")[TARGET].drop(TARGET)
        print("\nSpearman corr with target (train):")
        print(corr.sort_values(key=np.abs, ascending=False).round(3).to_string())


if __name__ == "__main__":
    main()
