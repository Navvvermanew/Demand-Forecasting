"""Preprocess Favorita data into a monthly panel of active (store_nbr, family) series.

Steps:
 1. Fill missing daily oil prices (interpolate, then ffill/bfill the edges).
 2. Drop incomplete August 2017.
 3. Aggregate to 30-day normalized monthly sales (daily_avg * 30), monthly promotions
    (sum of onpromotion), holiday counts (distinct observed holiday dates per month
    that apply to the store's locale) and mean oil price.
 4. Keep the most recent 38 complete months (2014-06 .. 2017-07).
 5. Drop intermittent/inactive series: keep series with sales > 0 in at least
    MIN_ACTIVE_MONTHS of the 38 months.
Output: outputs/panel_38m.parquet
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA, OUT = ROOT / "data", ROOT / "outputs"
START, END = pd.Period("2014-06", "M"), pd.Period("2017-07", "M")
N_MONTHS = 38
MIN_ACTIVE_MONTHS = 36  # allow at most 2 zero-sales months out of 38


def load_oil() -> pd.DataFrame:
    oil = pd.read_csv(DATA / "oil.csv", parse_dates=["date"])
    n_missing = int(oil["dcoilwtico"].isna().sum())
    oil = oil.set_index("date").asfreq("D")
    oil["dcoilwtico"] = oil["dcoilwtico"].interpolate("linear").ffill().bfill()
    print(f"oil: filled {n_missing} missing values of {len(oil)} days")
    return oil.reset_index()


def holiday_counts(stores: pd.DataFrame) -> pd.DataFrame:
    """Per (store_nbr, month): number of distinct days that are observed holidays."""
    h = pd.read_csv(DATA / "holidays_events.csv", parse_dates=["date"])
    h = h[(h["type"] != "Work Day") & (h["type"] != "Event") & (~h["transferred"])]
    # 'Transfer' rows are the day the holiday was actually observed; 'Bridge' and
    # 'Additional' are extra days off, so all remaining rows count as days off.
    rows = []
    for s in stores.itertuples():
        m = (
            (h.locale == "National")
            | ((h.locale == "Regional") & (h.locale_name == s.state))
            | ((h.locale == "Local") & (h.locale_name == s.city))
        )
        days = h.loc[m, "date"].drop_duplicates()
        c = days.dt.to_period("M").value_counts().rename("holidays")
        c = c.rename_axis("month").reset_index()
        c["store_nbr"] = s.store_nbr
        rows.append(c)
    return pd.concat(rows, ignore_index=True)


def main() -> None:
    oil = load_oil()
    stores = pd.read_csv(DATA / "stores.csv")

    tr = pd.read_csv(
        DATA / "train.csv",
        parse_dates=["date"],
        usecols=["date", "store_nbr", "family", "sales", "onpromotion"],
        dtype={"store_nbr": "int8", "family": "category", "sales": "float32", "onpromotion": "int32"},
    )
    print(f"train: {len(tr):,} rows, {tr.date.min().date()} .. {tr.date.max().date()}")

    # (2) drop incomplete August 2017
    tr = tr[tr["date"] < "2017-08-01"]

    # (3) monthly aggregation; sales = mean over observed days * 30
    tr["month"] = tr["date"].dt.to_period("M")
    tr = tr[(tr.month >= START) & (tr.month <= END)]  # (4) 38 most recent complete months
    g = tr.groupby(["store_nbr", "family", "month"], observed=True)
    panel = g.agg(daily_avg=("sales", "mean"), promo=("onpromotion", "sum")).reset_index()
    panel["sales_30d"] = panel["daily_avg"] * 30
    panel = panel.drop(columns="daily_avg").rename(columns={"promo": "onpromotion"})
    panel["family"] = panel["family"].astype(str)

    oil["month"] = oil["date"].dt.to_period("M")
    oil_m = oil.groupby("month")["dcoilwtico"].mean().rename("oil_mean").reset_index()
    panel = panel.merge(oil_m, on="month", how="left")

    hol = holiday_counts(stores)
    panel = panel.merge(hol, left_on=["store_nbr", "month"], right_on=["store_nbr", "month"], how="left")
    panel["holidays"] = panel["holidays"].fillna(0).astype("int8")

    # (5) filter intermittent / inactive series
    n_all = panel.groupby(["store_nbr", "family"]).ngroups
    active = panel.assign(nz=panel.sales_30d > 0).groupby(["store_nbr", "family"])["nz"].sum()
    keep = active[active >= MIN_ACTIVE_MONTHS].index
    panel = panel.set_index(["store_nbr", "family"]).loc[keep].reset_index()

    panel["month"] = panel["month"].dt.to_timestamp()
    panel = panel.sort_values(["store_nbr", "family", "month"]).reset_index(drop=True)
    panel["store_nbr"] = panel["store_nbr"].astype("int16")
    for c in ["sales_30d", "oil_mean"]:
        panel[c] = panel[c].astype("float64")

    OUT.mkdir(exist_ok=True)
    panel.to_parquet(OUT / "panel_38m.parquet", index=False)

    # summary
    n_series = panel.groupby(["store_nbr", "family"]).ngroups
    print("\n=== SUMMARY ===")
    print(f"series before filter: {n_all}  | after filter (>= {MIN_ACTIVE_MONTHS}/38 non-zero months): {n_series}")
    print(f"months: {panel.month.nunique()} ({panel.month.min().date()} .. {panel.month.max().date()})")
    print(f"rows: {len(panel):,}  (= {n_series} x {panel.month.nunique()}: {n_series * panel.month.nunique() == len(panel)})")
    print(f"stores: {panel.store_nbr.nunique()}  families: {panel.family.nunique()}")
    print(f"missing values: {int(panel.isna().sum().sum())}")
    print(f"zero-sales rows: {int((panel.sales_30d == 0).sum())}")
    print(f"saved: {OUT / 'panel_38m.parquet'}")
    with pd.option_context("display.float_format", "{:,.3f}".format, "display.width", 160):
        print(panel[["sales_30d", "onpromotion", "holidays", "oil_mean"]].describe().T)
    print(panel.head())


if __name__ == "__main__":
    main()
