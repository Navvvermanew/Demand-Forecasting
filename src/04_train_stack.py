"""5-model base ensemble + out-of-time PyTorch meta-learner.

Inputs : outputs/{train,val,test}_features.parquet (from 03_features.py)
Outputs: outputs/metrics_summary.csv, outputs/test_predictions.parquet,
         outputs/models/{01_model_mape_comparison,02_actual_vs_predicted_aggregate,
                         03_regime_error_analysis}.png (300 dpi),
         outputs/models/{tuning_results,meta_weights_by_month}.csv

Protocol (Test is never used for fitting, tuning, early stopping or model choice)
  * Base models: fit on Train (months 13-28). Hyper-parameters AND target space
    (log1p vs raw) are chosen by Val MAPE (months 29-33). XGBoost early-stops on
    the last 3 Train months (25-27) and is then refit on all Train months with the
    found number of rounds, so its Val predictions stay out-of-sample.
  * Meta-learner: trained on the base models' out-of-sample Val predictions.
    20% of series in Val are held out for early stopping / LR scheduling.
  * Test (months 34-38): base models (fit on Train only) -> meta-learner -> metrics.

Metric rules
  * MAPE  = mean(|y - yhat| / y) * 100 over rows with y > 0 (rows with y == 0 are
    excluded; their count is reported as n_zero_excluded).
  * WMAPE = sum|y - yhat| / sum|y| * 100 over all rows.  MAE, RMSE over all rows.
"""
from __future__ import annotations

import copy
import time
import warnings
from itertools import product
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from joblib import Parallel, delayed
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Patch
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import ElasticNet, Lasso
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

warnings.filterwarnings("ignore", category=ConvergenceWarning)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
MODELS = OUT / "models"
TARGET = "sales_30d"
KEYS = ["store_nbr", "family"]
ID_COLS = ["store_nbr", "family", "cluster", "month", "month_idx"]
SEED = 42
YOY_CLIP = (0.0, 10.0)
XGB_ES_FROM = 25  # train months 25-27 = early-stopping slice for XGBoost

BASE_MODELS = ["DecisionTree", "KNN", "Lasso", "XGBoost", "ElasticNet"]
META_CONTEXT = ["month_sin", "month_cos", "rolling_std_3", "onpromotion", "te_store_family_mean"]
META_HOLDOUT_FRAC = 0.20
META_SEEDS = [0, 1, 2, 3, 4]

# feature groups for the linear / distance preprocessing
BOUNDED = ["month_sin", "month_cos", "oil_mean", "oil_lag_1", "holidays"]
SIGNED = ["mom_diff_1"]
RATIO = ["yoy_ratio"]

GRIDS = {
    "DecisionTree": [dict(max_depth=d, min_samples_leaf=l) for d, l in product([6, 8, 10, 12, 15], [5, 10, 20, 50])],
    "KNN": [dict(n_neighbors=k) for k in [5, 10, 20, 40, 80]],
    "Lasso": [dict(alpha_rel=float(a)) for a in np.logspace(-5, -1, 9)],
    "ElasticNet": [dict(alpha_rel=float(a), l1_ratio=r)
                   for a, r in product(np.logspace(-5, -1, 9), [0.1, 0.3, 0.5, 0.7, 0.9])],
    "XGBoost": [dict(max_depth=d, min_child_weight=w) for d, w in product([3, 5, 7], [1, 10])],
}

# palette (reference dataviz palette, light mode)
SURF, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#e6e5e0"
BLUE, ORANGE, AQUA, BASE_GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#b9b7b0"


# ----------------------------------------------------------------------- metrics
def metrics(y, p) -> dict:
    y, p = np.asarray(y, float), np.asarray(p, float)
    nz = y > 0
    err = np.abs(y - p)
    return dict(
        MAPE=100 * np.mean(err[nz] / y[nz]),
        WMAPE=100 * err.sum() / np.abs(y).sum(),
        MAE=err.mean(),
        RMSE=np.sqrt(np.mean((y - p) ** 2)),
        n_rows=len(y),
        n_zero_excluded=int((~nz).sum()),
    )


# ------------------------------------------------------------- preprocessing
def log1p_pos(X):
    return np.log1p(np.clip(X, 0, None))


def clip_log_ratio(X):
    return np.log1p(np.clip(X, *YOY_CLIP))


def symlog(X):
    return np.sign(X) * np.log1p(np.abs(X))


def make_linear_pre(feats: list[str]) -> ColumnTransformer:
    """log1p + standardize skewed positives, clip+log yoy, symlog signed, scale bounded."""
    pos = [c for c in feats if c not in BOUNDED + SIGNED + RATIO]
    return ColumnTransformer([
        ("pos", Pipeline([("log1p", FunctionTransformer(log1p_pos)), ("sc", StandardScaler())]), pos),
        ("ratio", Pipeline([("clip_log", FunctionTransformer(clip_log_ratio)), ("sc", StandardScaler())]), RATIO),
        ("signed", Pipeline([("symlog", FunctionTransformer(symlog)), ("sc", StandardScaler())]), SIGNED),
        ("bounded", StandardScaler(), BOUNDED),
    ])


def tree_view(X: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()
    X["yoy_ratio"] = X["yoy_ratio"].clip(*YOY_CLIP)
    return X


TARGET_SPACES = {
    "log1p": (np.log1p, lambda z: np.clip(np.expm1(z), 0, None)),
    "raw": (lambda y: y, lambda z: np.clip(z, 0, None)),
}


# ----------------------------------------------------------------- base models
def make_model(name: str, p: dict, feats: list[str], y_scale: float):
    if name == "DecisionTree":
        return DecisionTreeRegressor(random_state=SEED, **p)
    if name == "KNN":
        return Pipeline([("pre", make_linear_pre(feats)),
                         ("knn", KNeighborsRegressor(n_neighbors=p["n_neighbors"], weights="distance", n_jobs=-1))])
    if name == "Lasso":
        return Pipeline([("pre", make_linear_pre(feats)),
                         ("lasso", Lasso(alpha=p["alpha_rel"] * y_scale, max_iter=50_000, random_state=SEED))])
    if name == "ElasticNet":
        return Pipeline([("pre", make_linear_pre(feats)),
                         ("enet", ElasticNet(alpha=p["alpha_rel"] * y_scale, l1_ratio=p["l1_ratio"],
                                             max_iter=50_000, random_state=SEED))])
    raise ValueError(name)


def xgb(n_estimators: int, p: dict, early_stopping: int | None = None) -> XGBRegressor:
    return XGBRegressor(n_estimators=n_estimators, learning_rate=0.03, subsample=0.8, colsample_bytree=0.8,
                        reg_lambda=1.0, objective="reg:squarederror", tree_method="hist",
                        early_stopping_rounds=early_stopping, n_jobs=-1, random_state=SEED, **p)


def fit_base(name, p, X, yt, months, feats):
    """Fit one base model on Train in the given target space. Returns (model, extra-info)."""
    if name == "XGBoost":
        Xt = tree_view(X)
        inner = months < XGB_ES_FROM
        es = xgb(5000, p, early_stopping=200)
        es.fit(Xt[inner], yt[inner], eval_set=[(Xt[~inner], yt[~inner])], verbose=False)
        n = es.best_iteration + 1
        model = xgb(n, p).fit(Xt, yt)
        return model, dict(n_estimators=n)
    model = make_model(name, p, feats, float(np.std(yt)))
    model.fit(tree_view(X) if name == "DecisionTree" else X, yt)
    return model, {}


def predict_base(name, model, X, inv):
    Xv = tree_view(X) if name in ("DecisionTree", "XGBoost") else X
    return inv(model.predict(Xv))


def tune_base_models(train, val, feats):
    Xtr, Xva = train[feats], val[feats]
    ytr, yva = train[TARGET].to_numpy(), val[TARGET].to_numpy()
    months = train["month_idx"].to_numpy()
    rows, chosen = [], {}
    def fit_eval(name, space, p):
        fwd, inv = TARGET_SPACES[space]
        model, info = fit_base(name, p, Xtr, fwd(ytr), months, feats)
        return model, {**p, **info}, metrics(yva, predict_base(name, model, Xva, inv))

    for name in BASE_MODELS:
        t0 = time.time()
        jobs = [(name, space, p) for space in TARGET_SPACES for p in GRIDS[name]]
        # XGBoost and KNN parallelize internally; the others run grid points in parallel
        n_jobs = 1 if name in ("XGBoost", "KNN") else -1
        results = Parallel(n_jobs=n_jobs)(delayed(fit_eval)(*j) for j in jobs)
        best = None
        for (_, space, _), (model, params, m) in zip(jobs, results):
            rows.append(dict(model=name, target_space=space, params=str(params), **m))
            if best is None or m["MAPE"] < best["val"]["MAPE"]:
                best = dict(model=model, space=space, params=params, val=m)
        chosen[name] = best
        sp = {s: min(r["MAPE"] for r in rows if r["model"] == name and r["target_space"] == s) for s in TARGET_SPACES}
        print(f"  {name:12s} best val MAPE: log1p={sp['log1p']:7.2f}%  raw={sp['raw']:8.2f}%  -> keep "
              f"{best['space']:5s} {best['params']}  (val WMAPE {best['val']['WMAPE']:.2f}%)  [{time.time() - t0:.0f}s]")
    return chosen, pd.DataFrame(rows)


# ---------------------------------------------------------------- meta-learner
class MetaNet(nn.Module):
    """Linear -> LayerNorm -> ReLU -> Dropout -> Linear -> ReLU -> Linear.

    The head emits K softmax weights over the K base log-predictions plus one
    additive log-space correction, so the network learns state-dependent ensemble
    weights. The last layer starts at zero = equal-weight (geometric) average.
    """

    def __init__(self, d_in: int, n_base: int, h1: int = 64, h2: int = 32, dropout: float = 0.2):
        super().__init__()
        self.n_base = n_base
        self.body = nn.Sequential(
            nn.Linear(d_in, h1), nn.LayerNorm(h1), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(h1, h2), nn.ReLU(), nn.Linear(h2, n_base + 1),
        )
        nn.init.zeros_(self.body[-1].weight)
        nn.init.zeros_(self.body[-1].bias)

    def forward(self, x, base_log):
        o = self.body(x)
        w = torch.softmax(o[:, : self.n_base], dim=1)
        return (w * base_log).sum(1) + o[:, self.n_base], w


def meta_design(preds: np.ndarray, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    base_log = np.log1p(np.clip(preds, 0, None))
    ctx = np.column_stack([
        df["month_sin"], df["month_cos"],
        np.log1p(df["rolling_std_3"].clip(lower=0)), np.log1p(df["onpromotion"].clip(lower=0)),
        np.log1p(df["te_store_family_mean"].clip(lower=0)),
    ])
    return base_log, np.hstack([base_log, ctx])


def train_meta_one(X, B, y_log, fit_idx, es_idx, seed, max_epochs=2000, patience=80, batch=256):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = MetaNet(X.shape[1], B.shape[1])
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=20, min_lr=1e-5)
    loss_fn = nn.SmoothL1Loss(beta=0.1)  # Huber in log1p space ~ robust relative error
    Xt, Bt, yt = (torch.tensor(a, dtype=torch.float32) for a in (X, B, y_log))
    best, best_state, best_ep, wait = np.inf, None, 0, 0
    for ep in range(max_epochs):
        net.train()
        for b in np.array_split(rng.permutation(fit_idx), max(1, len(fit_idx) // batch)):
            opt.zero_grad()
            pred, _ = net(Xt[b], Bt[b])
            loss_fn(pred, yt[b]).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            es_loss = loss_fn(net(Xt[es_idx], Bt[es_idx])[0], yt[es_idx]).item()
        sched.step(es_loss)
        if es_loss < best - 1e-6:
            best, best_state, best_ep, wait = es_loss, copy.deepcopy(net.state_dict()), ep, 0
        else:
            wait += 1
            if wait >= patience:
                break
    net.load_state_dict(best_state)
    net.eval()
    return net, best_ep, best


class MetaEnsemble:
    """Seed-averaged MetaNet with input standardization fitted on meta-fit rows only."""

    def fit(self, preds, df, y, fit_idx, es_idx):
        B, X = meta_design(preds, df)
        self.mu, self.sd = X[fit_idx].mean(0), X[fit_idx].std(0) + 1e-8
        Xs = (X - self.mu) / self.sd
        y_log = np.log1p(y)
        self.nets = []
        for s in META_SEEDS:
            net, ep, loss = train_meta_one(Xs, B, y_log, fit_idx, es_idx, s)
            self.nets.append(net)
            print(f"  meta seed {s}: best epoch {ep:4d}, holdout SmoothL1(log) {loss:.4f}")
        return self

    def predict(self, preds, df):
        B, X = meta_design(preds, df)
        Xs = torch.tensor((X - self.mu) / self.sd, dtype=torch.float32)
        Bt = torch.tensor(B, dtype=torch.float32)
        with torch.no_grad():
            outs = [net(Xs, Bt) for net in self.nets]
        z = torch.stack([o[0] for o in outs]).mean(0).numpy()
        w = torch.stack([o[1] for o in outs]).mean(0).numpy()
        return np.clip(np.expm1(z), 0, None), w


# ---------------------------------------------------------------------- plots
def style():
    plt.rcParams.update({
        "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
        "axes.edgecolor": GRID, "axes.labelcolor": INK2, "axes.titlecolor": INK,
        "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "xtick.color": INK2, "ytick.color": INK2, "font.size": 9, "text.color": INK,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False,
        "lines.linewidth": 2, "lines.solid_capstyle": "round",
    })


def model_color(name):
    return {"Neural Meta-Learner": BLUE, "Simple Average": ORANGE}.get(name, BASE_GRAY)


def plot_mape_comparison(test_metrics: pd.DataFrame, path: Path):
    tm = test_metrics.sort_values("MAPE", ascending=False)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for ax, col in zip(axes, ["MAPE", "WMAPE"]):
        colors = [model_color(m) for m in tm["model"]]
        ax.barh(tm["model"], tm[col], color=colors, height=0.62, edgecolor=SURF, linewidth=2)
        for i, v in enumerate(tm[col]):
            ax.text(v, i, f"  {v:.1f}%", va="center", color=INK2, fontsize=8.5)
        ax.set_xlim(0, tm[col].max() * 1.18)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel(f"{col} (%)  - lower is better")
    axes[0].set_title("MAPE on Test (months 34-38, rows with y > 0)")
    axes[1].set_title("WMAPE on Test (months 34-38)")
    fig.legend(handles=[Patch(color=BASE_GRAY, label="Base model"), Patch(color=ORANGE, label="Simple average"),
                        Patch(color=BLUE, label="Neural meta-learner")],
               loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("Holdout accuracy: 5 base regressors vs. ensembles", x=0.01, ha="left",
                 fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0.05, 1, 0.96))
    fig.savefig(path, dpi=300)
    plt.close(fig)


def plot_trajectories(all_df: pd.DataFrame, best_base: str, path: Path):
    series = [("Actual", INK, "actual"), (f"Best base ({best_base})", AQUA, best_base),
              ("Simple average", ORANGE, "Simple Average"), ("Neural meta-learner", BLUE, "Neural Meta-Learner")]
    val_start = all_df.loc[all_df.split == "val", "month"].min()
    test_start = all_df.loc[all_df.split == "test", "month"].min()
    end = all_df["month"].max() + pd.offsets.MonthEnd(1)

    def shade(ax, top_labels):
        ax.axvspan(val_start - pd.Timedelta(days=15), test_start - pd.Timedelta(days=15), color="#f1f0ec", zorder=0)
        ax.axvspan(test_start - pd.Timedelta(days=15), end, color="#e7eef8", zorder=0)
        if top_labels:
            ymax = ax.get_ylim()[1]
            for x, t in [(all_df.month.min(), "Train (base models in-sample)"),
                         (val_start, "Meta-Val (base out-of-sample)"), (test_start, "Holdout Test")]:
                ax.text(x, ymax, t, va="top", fontsize=8.5, color=INK2)

    def draw(ax, d, lw=2.0):
        for label, color, col in series:
            s = d.groupby("month")[col].sum(min_count=1)
            ax.plot(s.index, s.values, color=color, lw=lw if col != "actual" else lw + 0.4,
                    marker="o" if col == "actual" else None, ms=3, label=label,
                    zorder=5 if col in ("actual", "Neural Meta-Learner") else 3)

    fig = plt.figure(figsize=(15, 9))
    gs = GridSpec(2, 3, height_ratios=[1.3, 1], hspace=0.35, wspace=0.18)
    ax = fig.add_subplot(gs[0, :])
    draw(ax, all_df)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1e6:.0f}M"))
    ax.set_ylabel("Total sales_30d (all 1,036 series)")
    ax.set_title("Monthly aggregate: actual vs. predicted (meta-learner shown on Val and Test only)")
    ax.margins(x=0.01)
    ax.set_ylim(top=ax.get_ylim()[1] * 1.06)
    shade(ax, True)
    ax.legend(loc="lower right", ncol=4)

    means = all_df[all_df.split == "train"].groupby(KEYS)["actual"].mean().sort_values()
    picks = [("High volume", 0.95), ("Median volume", 0.50), ("Low volume", 0.10)]
    for i, (lab, q) in enumerate(picks):
        key = means.index[int(q * (len(means) - 1))]
        d = all_df[(all_df.store_nbr == key[0]) & (all_df.family == key[1])]
        a = fig.add_subplot(gs[1, i])
        draw(a, d, lw=1.6)
        shade(a, False)
        a.set_title(f"{lab}: store {key[0]} - {key[1].title()}", fontsize=9.5)
        a.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}"))
        a.margins(x=0.01)
        a.tick_params(axis="x", labelrotation=30)
    fig.suptitle("Forecast trajectories across Train / Val / Test", x=0.01, ha="left", fontsize=13,
                 fontweight="bold")
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_regime_errors(test_pred: pd.DataFrame, model_names: list[str], best_base: str, path: Path):
    d = test_pred.copy()
    med = d.groupby(KEYS)["onpromotion"].transform("median")
    d["regime"] = np.where((d["onpromotion"] > med) & (d["onpromotion"] > 0), "High-promo", "Baseline")

    rows = []
    for m in model_names:
        for reg, g in d.groupby("regime"):
            r = metrics(g["actual"], g[m])
            rows.append(dict(model=m, regime=reg, **r))
    reg_df = pd.DataFrame(rows)

    fig = plt.figure(figsize=(16, 11))
    gs = GridSpec(3, 2, width_ratios=[1.25, 1], hspace=0.55, wspace=0.28)
    x = np.arange(len(model_names))
    for row, col in enumerate(["MAPE", "WMAPE"]):
        ax = fig.add_subplot(gs[row, 0])
        for j, (reg, color) in enumerate([("Baseline", BLUE), ("High-promo", ORANGE)]):
            v = reg_df[reg_df.regime == reg].set_index("model").loc[model_names, col]
            ax.bar(x + (j - 0.5) * 0.38, v, width=0.38, color=color, edgecolor=SURF, linewidth=2, label=reg)
        ax.set_xticks(x, [m.replace(" ", "\n") for m in model_names], fontsize=8)
        ax.grid(axis="x", visible=False)
        ax.set_ylabel(f"{col} (%)")
        n = d["regime"].value_counts()
        ax.set_title(f"{col} by promotion regime (Baseline n={n.get('Baseline', 0):,}, "
                     f"High-promo n={n.get('High-promo', 0):,})")
        if row == 0:
            ax.legend(loc="upper right", ncol=2)

    ax = fig.add_subplot(gs[2, 0])
    for name, color in [(best_base, AQUA), ("Simple Average", ORANGE), ("Neural Meta-Learner", BLUE)]:
        s = d.groupby("month").apply(lambda g: metrics(g["actual"], g[name])["WMAPE"], include_groups=False)
        ax.plot(s.index, s.values, color=color, marker="o", ms=5, label=name)
    ax.set_ylabel("WMAPE (%)")
    ax.set_title("WMAPE by Test month")
    ax.legend(loc="best")
    ax.set_xticks(sorted(d["month"].unique()))
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b %Y"))

    ax = fig.add_subplot(gs[:, 1])
    fam = pd.DataFrame({
        m: d.groupby("family").apply(lambda g: metrics(g["actual"], g[m])["WMAPE"], include_groups=False)
        for m in [best_base, "Neural Meta-Learner"]
    }).sort_values("Neural Meta-Learner")
    y = np.arange(len(fam))
    ax.hlines(y, fam.min(axis=1), fam.max(axis=1), color=GRID, lw=2, zorder=1)
    ax.scatter(fam[best_base], y, s=36, color=AQUA, label=f"Best base ({best_base})", zorder=3,
               edgecolor=SURF, linewidth=1.5)
    ax.scatter(fam["Neural Meta-Learner"], y, s=36, color=BLUE, label="Neural meta-learner", zorder=4,
               edgecolor=SURF, linewidth=1.5)
    ax.set_yticks(y, [f.title() for f in fam.index], fontsize=7.5)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("WMAPE (%)")
    ax.set_title("WMAPE by product family (Test)")
    ax.legend(loc="lower right")
    fig.suptitle("Error regimes on the holdout Test months (Mar-Jul 2017)", x=0.01, ha="left",
                 fontsize=13, fontweight="bold")
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return reg_df


# ----------------------------------------------------------------------- main
def main():
    t_start = time.time()
    torch.set_num_threads(4)
    MODELS.mkdir(parents=True, exist_ok=True)
    train = pd.read_parquet(OUT / "train_features.parquet")
    val = pd.read_parquet(OUT / "val_features.parquet")
    test = pd.read_parquet(OUT / "test_features.parquet")
    feats = [c for c in train.columns if c not in ID_COLS + [TARGET]]
    assert train.month.max() < val.month.min() and val.month.max() < test.month.min()
    print(f"train {train.shape}, val {val.shape}, test {test.shape}; {len(feats)} features")
    for n, d in [("train", train), ("val", val), ("test", test)]:
        print(f"  {n}: zero-sales rows = {(d[TARGET] == 0).sum()}  (excluded from MAPE)")

    # ---- 1-2. base models: tune on Val, choose target space by Val MAPE
    print("\n=== BASE MODELS (fit on Train, selected on Val MAPE) ===")
    chosen, tuning = tune_base_models(train, val, feats)
    tuning.to_csv(MODELS / "tuning_results.csv", index=False)

    preds = {}
    for split, d in [("train", train), ("val", val), ("test", test)]:
        preds[split] = np.column_stack([
            predict_base(n, chosen[n]["model"], d[feats], TARGET_SPACES[chosen[n]["space"]][1]) for n in BASE_MODELS
        ])

    # ---- 3. meta-learner on out-of-sample Val predictions
    print("\n=== NEURAL META-LEARNER (trained on Val base predictions) ===")
    keys = val[KEYS].drop_duplicates().reset_index(drop=True)
    rng = np.random.default_rng(SEED)
    hold = keys.iloc[rng.permutation(len(keys))[: int(round(META_HOLDOUT_FRAC * len(keys)))]]
    is_hold = val.set_index(KEYS).index.isin(pd.MultiIndex.from_frame(hold))
    fit_idx, es_idx = np.where(~is_hold)[0], np.where(is_hold)[0]
    print(f"  meta-fit rows {len(fit_idx):,} ({len(keys) - len(hold)} series), "
          f"meta-holdout rows {len(es_idx):,} ({len(hold)} series)")
    meta = MetaEnsemble().fit(preds["val"], val, val[TARGET].to_numpy(), fit_idx, es_idx)
    meta_val, w_val = meta.predict(preds["val"], val)
    meta_test, w_test = meta.predict(preds["test"], test)

    # ---- 4. evaluation
    def frame(d, P, meta_p):
        f = d[ID_COLS + ["onpromotion"]].copy()
        f["actual"] = d[TARGET].to_numpy()
        for i, n in enumerate(BASE_MODELS):
            f[n] = P[:, i]
        f["Simple Average"] = P.mean(1)
        f["Neural Meta-Learner"] = meta_p
        return f

    val_pred = frame(val, preds["val"], meta_val)
    test_pred = frame(test, preds["test"], meta_test)
    train_pred = frame(train, preds["train"], np.full(len(train), np.nan)).drop(columns="Neural Meta-Learner")
    all_models = BASE_MODELS + ["Simple Average", "Neural Meta-Learner"]

    rows = []
    for split, f in [("test", test_pred), ("val_meta_holdout", val_pred[is_hold]), ("val", val_pred)]:
        for m in all_models:
            if split == "val" and m == "Neural Meta-Learner":
                continue  # 80% of Val is meta-learner training data; see val_meta_holdout
            setup = (f"{chosen[m]['space']} target; {chosen[m]['params']}" if m in chosen
                     else "arithmetic mean of 5 base predictions" if m == "Simple Average"
                     else f"MLP over log base preds + context, {len(META_SEEDS)}-seed avg")
            rows.append(dict(split=split, model=m, setup=setup, **metrics(f["actual"], f[m])))
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT / "metrics_summary.csv", index=False)
    test_pred.drop(columns=["onpromotion"]).to_parquet(OUT / "test_predictions.parquet", index=False)

    with pd.option_context("display.width", 200, "display.float_format", "{:,.2f}".format):
        for split in ["test", "val_meta_holdout"]:
            print(f"\n=== METRICS: {split} ===")
            print(summary[summary.split == split].drop(columns=["split", "setup"])
                  .sort_values("MAPE").to_string(index=False))

    wdf = pd.concat([
        pd.DataFrame(w_val, columns=BASE_MODELS).assign(month=val["month"].to_numpy(), split="val"),
        pd.DataFrame(w_test, columns=BASE_MODELS).assign(month=test["month"].to_numpy(), split="test"),
    ]).groupby(["split", "month"], sort=False)[BASE_MODELS].mean().reset_index()
    wdf.to_csv(MODELS / "meta_weights_by_month.csv", index=False)
    with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
        print("\n=== mean meta-learner ensemble weights by month ===")
        print(wdf.assign(month=wdf.month.dt.strftime("%Y-%m")).to_string(index=False))

    # ---- plots
    style()
    test_m = summary[summary.split == "test"]
    best_base = min(BASE_MODELS, key=lambda n: chosen[n]["val"]["MAPE"])  # chosen on Val, not Test
    plot_mape_comparison(test_m, MODELS / "01_model_mape_comparison.png")
    all_df = pd.concat([train_pred.assign(split="train"), val_pred.assign(split="val"),
                        test_pred.assign(split="test")], ignore_index=True)
    plot_trajectories(all_df, best_base, MODELS / "02_actual_vs_predicted_aggregate.png")
    reg_df = plot_regime_errors(test_pred, all_models, best_base, MODELS / "03_regime_error_analysis.png")
    with pd.option_context("display.width", 200, "display.float_format", "{:,.2f}".format):
        print("\n=== Test error by promotion regime ===")
        print(reg_df.pivot(index="model", columns="regime", values=["MAPE", "WMAPE"]).loc[all_models])

    print(f"\nsaved: {OUT / 'metrics_summary.csv'}\nsaved: {OUT / 'test_predictions.parquet'}")
    for p in sorted(MODELS.glob("*")):
        print(f"saved: {p}")
    print(f"done in {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
