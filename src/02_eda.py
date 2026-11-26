"""EDA on outputs/panel_38m.parquet.

Outputs (outputs/eda/, 300 dpi):
  01_decomposition.png      STL-free classical decomposition (period=12) of total sales
  02_acf_pacf.png           ACF/PACF of total sales (level and first difference)
  03_calendar_normalization.png  raw monthly totals vs 30-day normalized totals
  04_correlation_heatmap.png     sales vs oil, promotions, holidays
and outputs/eda_summary.txt (ADF tests + calendar-normalization + correlation numbers).
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import acf, adfuller

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
EDA = OUT / "eda"
EDA.mkdir(parents=True, exist_ok=True)
DPI = 300
sns.set_theme(style="whitegrid", context="notebook")
lines: list[str] = []


def log(s: str = "") -> None:
    print(s)
    lines.append(s)


def adf(x: pd.Series, maxlag: int = 4):
    x = x.dropna()
    stat, p, lag, nobs, crit, _ = adfuller(x, maxlag=maxlag, autolag="AIC", regression="c")
    return stat, p, lag, nobs, crit


def adf_line(name: str, x: pd.Series) -> None:
    stat, p, lag, nobs, crit = adf(x)
    verdict = "stationary" if p < 0.05 else "NON-stationary"
    log(f"{name:<38} ADF={stat:8.3f}  p={p:.4f}  lags={lag}  n={nobs}  crit5%={crit['5%']:.3f}  -> {verdict} (5%)")


panel = pd.read_parquet(OUT / "panel_38m.parquet")
panel["month"] = pd.to_datetime(panel["month"])
months = pd.DatetimeIndex(sorted(panel["month"].unique()))
n_series = panel.groupby(["store_nbr", "family"]).ngroups
log(f"Panel: {len(panel):,} rows, {n_series} series, {len(months)} months "
    f"({months.min().date()} .. {months.max().date()})")

total = panel.groupby("month")["sales_30d"].sum()
total.index.freq = "MS"

# ---------------------------------------------------------------- (1) decomposition, ACF/PACF
dec = seasonal_decompose(total, model="additive", period=12, extrapolate_trend="freq")
fig, axes = plt.subplots(4, 1, figsize=(12, 10), sharex=True)
for ax, (name, s) in zip(axes, [("Observed", dec.observed), ("Trend", dec.trend),
                                ("Seasonal (period 12)", dec.seasonal), ("Residual", dec.resid)]):
    ax.plot(s.index, s.values, marker="o" if name == "Seasonal (period 12)" else None, lw=1.6)
    ax.set_ylabel(name)
axes[0].set_title("Additive seasonal decomposition of total 30-day normalized sales (all active series)")
fig.tight_layout()
fig.savefig(EDA / "01_decomposition.png", dpi=DPI)
plt.close(fig)

seasonal_amp = dec.seasonal.max() - dec.seasonal.min()
strength = max(0.0, 1 - dec.resid.var() / (dec.resid + dec.seasonal).var())
peak_m = dec.seasonal.groupby(dec.seasonal.index.month).mean()
log(f"\n[Decomposition] seasonal strength Fs={strength:.3f}; seasonal peak-to-trough={seasonal_amp:,.0f} "
    f"({seasonal_amp / total.mean():.1%} of mean); peak month={peak_m.idxmax()}, trough month={peak_m.idxmin()}")

diff1 = total.diff().dropna()
nlags = 18  # < nobs/2 required by PACF (38 obs)
fig, axes = plt.subplots(2, 2, figsize=(13, 8))
plot_acf(total, lags=nlags, ax=axes[0, 0], title="ACF - total sales (level)")
plot_pacf(total, lags=nlags, ax=axes[0, 1], title="PACF - total sales (level)", method="ywm")
plot_acf(diff1, lags=nlags, ax=axes[1, 0], title="ACF - first difference")
plot_pacf(diff1, lags=nlags, ax=axes[1, 1], title="PACF - first difference", method="ywm")
for ax in axes.ravel():
    ax.axvline(12, color="crimson", ls="--", lw=1, label="lag 12")
    ax.set_xlabel("Lag (months)")
    ax.legend(loc="upper right")
fig.tight_layout()
fig.savefig(EDA / "02_acf_pacf.png", dpi=DPI)
plt.close(fig)
a_lvl, a_d1 = acf(total, nlags=nlags), acf(diff1, nlags=nlags)
band = 1.96 / np.sqrt(len(total))
log(f"[ACF] level: lag12={a_lvl[12]:.3f} (+/-{band:.3f} approx band); first diff: lag12={a_d1[12]:.3f}, "
    f"lag1={a_d1[1]:.3f}")

# ---------------------------------------------------------------- (2) calendar normalization
# Raw monthly total = sum of daily sales. Recompute from train.csv for the kept series.
keys = panel[["store_nbr", "family"]].drop_duplicates()
tr = pd.read_csv(ROOT / "data" / "train.csv", parse_dates=["date"],
                 usecols=["date", "store_nbr", "family", "sales"],
                 dtype={"store_nbr": "int16", "family": "category", "sales": "float32"})
tr = tr[(tr.date >= months.min()) & (tr.date < months.max() + pd.offsets.MonthBegin(1))]
tr["family"] = tr["family"].astype(str)
tr = tr.merge(keys, on=["store_nbr", "family"])
tr["month"] = tr["date"].dt.to_period("M").dt.to_timestamp()
raw = tr.groupby("month")["sales"].sum()
ndays = tr.groupby("month")["date"].nunique()
norm = total.reindex(raw.index)
dim = raw.index.days_in_month

fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
axes[0].plot(raw.index, raw.values, marker="o", label="Raw monthly total", lw=1.6)
axes[0].plot(norm.index, norm.values, marker="s", label="30-day normalized (daily avg x 30)", lw=1.6)
for d in raw.index[raw.index.month == 2]:
    axes[0].axvline(d, color="grey", ls=":", lw=0.8)
axes[0].set_ylabel("Total sales")
axes[0].set_title("Calendar normalization: raw vs 30-day normalized monthly sales (dotted = February)")
axes[0].legend()
axes[1].bar(ndays.index, ndays.values, width=20, color="tab:grey")
axes[1].set_ylabel("Days observed")
axes[1].set_ylim(26, 32)
fig.tight_layout()
fig.savefig(EDA / "03_calendar_normalization.png", dpi=DPI)
plt.close(fig)

mom_raw, mom_norm = raw.pct_change().abs().mean(), norm.pct_change().abs().mean()
feb = raw.index.month == 2
log(f"\n[Calendar normalization] corr(total, days observed): raw={np.corrcoef(raw, ndays)[0, 1]:.3f}, "
    f"normalized={np.corrcoef(norm, ndays)[0, 1]:.3f}")
log(f"  mean |MoM change|: raw={mom_raw:.2%}, normalized={mom_norm:.2%}")
log(f"  Feb vs adjacent-month mean ratio: raw={raw[feb].mean() / raw[~feb].mean():.3f}, "
    f"normalized={norm[feb].mean() / norm[~feb].mean():.3f}")
log(f"  max abs normalization shift = {((raw / ndays * 30 - raw).abs() / raw).max():.1%} of raw month")

# ---------------------------------------------------------------- (3) correlation heatmap
agg = panel.groupby("month").agg(sales_30d=("sales_30d", "sum"), onpromotion=("onpromotion", "sum"),
                                 holidays=("holidays", "mean"), oil_mean=("oil_mean", "first"))
panel["log_sales"] = np.log1p(panel["sales_30d"])
pool = panel[["log_sales", "onpromotion", "holidays", "oil_mean"]]
# within-series: demean each series so cross-sectional scale differences don't dominate
g = panel.groupby(["store_nbr", "family"])
within = pd.DataFrame({"log_sales": panel["log_sales"] - g["log_sales"].transform("mean"),
                       "onpromotion": panel["onpromotion"] - g["onpromotion"].transform("mean"),
                       "holidays": panel["holidays"], "oil_mean": panel["oil_mean"]})
fig, axes = plt.subplots(1, 3, figsize=(17, 5))
for ax, (title, df, meth) in zip(axes, [("Aggregate monthly totals (n=38)", agg, "pearson"),
                                        ("Pooled series-months (log1p sales)", pool, "spearman"),
                                        ("Within-series (demeaned sales & promo)", within, "pearson")]):
    c = df.corr(method=meth)
    sns.heatmap(c, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, square=True, ax=ax,
                cbar=ax is axes[-1])
    ax.set_title(f"{title}\n{meth.capitalize()}")
    log(f"\n[Correlation: {title}, {meth}]\n{c.round(3).to_string()}")
fig.tight_layout()
fig.savefig(EDA / "04_correlation_heatmap.png", dpi=DPI)
plt.close(fig)

# ---------------------------------------------------------------- (4) ADF
log("\n[ADF] H0: unit root (non-stationary). Constant-only regression, AIC lag selection, maxlag=4 (n=38).")
for name, s in [("Total sales (level)", total), ("Total sales (1st diff)", total.diff()),
                ("Total sales (seasonal diff, 12)", total.diff(12)),
                ("Total sales (1st diff of 12-diff)", total.diff(12).diff()),
                ("Oil mean (level)", agg["oil_mean"]), ("Oil mean (1st diff)", agg["oil_mean"].diff()),
                ("Promotions total (level)", agg["onpromotion"]),
                ("Promotions total (1st diff)", agg["onpromotion"].diff())]:
    adf_line(name, s)

res = []
for (st, fam), d in g:
    x = d.sort_values("month")["sales_30d"]
    row = {"store_nbr": st, "family": fam}
    if x.nunique() > 3:
        row["p_level"] = adf(x)[1]
        row["p_diff"] = adf(x.diff())[1]
        row["p_sdiff"] = adf(x.diff(12))[1] if len(x) > 20 else np.nan
    res.append(row)
res = pd.DataFrame(res)
n = res["p_level"].notna().sum()
log(f"\n[ADF across {n_series} series; {n} testable (non-constant)]")
for col, lab in [("p_level", "level"), ("p_diff", "first difference"), ("p_sdiff", "seasonal difference (12)")]:
    k = (res[col] < 0.05).sum()
    log(f"  stationary at 5% - {lab:<26}: {k:>4} / {n} ({k / n:.1%})")
fam = res.assign(st=res["p_level"] < 0.05).groupby("family")["st"].mean().sort_values()
log("  share stationary in levels by family (lowest 5): " +
    ", ".join(f"{f} {v:.0%}" for f, v in fam.head(5).items()))
log("  share stationary in levels by family (highest 5): " +
    ", ".join(f"{f} {v:.0%}" for f, v in fam.tail(5).items()))

(OUT / "eda_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
log(f"\nSaved plots to {EDA} and summary to {OUT / 'eda_summary.txt'}")
