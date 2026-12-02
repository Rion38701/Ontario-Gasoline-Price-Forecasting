"""Descriptive statistics, figures and source-faithful narrative for Section 01."""
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def generate_figures(root: Path, on: pd.DataFrame, us: pd.DataFrame,
                     indices: pd.DataFrame, weekly_changes: pd.DataFrame,
                     primary_market: str) -> dict:
    fig_dir = Path(root) / "outputs" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"figure.dpi": 125, "savefig.dpi": 165, "font.size": 10})
    output = {}

    cities = on.loc[on["Market_Type"] == "City"]
    ranked = cities.groupby("Market")["Date"].count().sort_values(ascending=False)
    focus = [m for m in ["Toronto", "Ottawa", "London", "Sudbury", "Windsor"]
             if m in ranked.index][:4]
    focus += [m for m in ranked.index if m not in focus][:max(0, 4-len(focus))]
    fig, ax = plt.subplots(figsize=(11.2, 5))
    for market in focus:
        points = cities[cities["Market"] == market].sort_values("Date")
        ax.plot(points["Date"], points["Price_cad_cents_per_litre"],
                label=market, linewidth=1.25)
    ax.set(xlabel="Survey date", ylabel="CAD cents per litre",
           title="Figure 1. Ontario regular gasoline retail prices")
    ax.legend(ncol=2, fontsize=9)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    name = "figure_01_ontario_historical_prices.png"
    fig.savefig(fig_dir/name)
    plt.close(fig)
    output["Ontario historical prices"] = fig_dir/name

    fig, ax = plt.subplots(figsize=(11.2, 5))
    sample = us.loc[us["Date"] >= pd.Timestamp("2010-01-01")]
    for region in ["United States", "East Coast (PADD 1)", "Midwest (PADD 2)",
                   "Gulf Coast (PADD 3)", "West Coast (PADD 5)"]:
        d = sample[sample["Region"] == region]
        if not d.empty:
            ax.plot(d["Date"], d["Price_usd_per_gallon"],
                    linewidth=1.25, label=region)
    ax.set(xlabel="EIA survey date", ylabel="USD per U.S. gallon",
           title="Figure 2. U.S. regular gasoline prices by region, 2010 onward")
    ax.grid(alpha=0.2)
    ax.legend(fontsize=8)
    fig.tight_layout()
    name = "figure_02_eia_regional_prices.png"
    fig.savefig(fig_dir/name)
    plt.close(fig)
    output["U.S. historical prices"] = fig_dir/name

    fig, ax = plt.subplots(figsize=(11.2, 4.8))
    for col in indices.columns:
        ax.plot(indices.index, indices[col], label=col.replace("_", " "), lw=1.3)
    ax.axhline(100, linestyle="--", alpha=0.4, color="grey")
    ax.set(xlabel="Week beginning Monday", ylabel="Index (first shared week = 100)",
           title=f"Figure 3. Indexed Ontario ({primary_market}) versus U.S. regular gasoline prices")
    ax.grid(alpha=0.2)
    ax.legend()
    fig.tight_layout()
    name = "figure_03_indexed_comparison.png"
    fig.savefig(fig_dir/name)
    plt.close(fig)
    output["Indexed Ontario/U.S. comparison"] = fig_dir/name

    fig, ax = plt.subplots(figsize=(8.7, 5))
    weekly_changes.plot.scatter(x=weekly_changes.columns[1],
                                y=weekly_changes.columns[0],
                                ax=ax, s=15, alpha=0.25)
    ax.axhline(0, color="grey", lw=0.75)
    ax.axvline(0, color="grey", lw=0.75)
    ax.set(title="Figure 4. Weekly percentage changes (contemporaneous descriptive comparison)",
           xlabel="U.S. regular gasoline weekly change (fraction)",
           ylabel=f"{primary_market} regular gasoline weekly change (fraction)")
    ax.grid(alpha=0.15)
    fig.tight_layout()
    name = "figure_04_weekly_changes_scatter.png"
    fig.savefig(fig_dir/name)
    plt.close(fig)
    output["Weekly change scatter"] = fig_dir/name

    return output


def descriptive_tables(root: Path, on: pd.DataFrame, us: pd.DataFrame,
                       indices: pd.DataFrame, weekly_changes: pd.DataFrame,
                       primary_market: str) -> dict:
    tables = Path(root)/"outputs"/"tables"
    tables.mkdir(parents=True, exist_ok=True)
    ont = on.groupby(["Market", "Market_Type"])["Price_cad_cents_per_litre"].agg(
        count="count", mean="mean", median="median", std="std", minimum="min", maximum="max")
    ont.to_csv(tables/"table_05_ontario_descriptive.csv")
    eia = us.groupby("Region")["Price_usd_per_gallon"].agg(
        count="count", mean="mean", median="median", std="std", minimum="min", maximum="max")
    eia.to_csv(tables/"table_06_eia_descriptive.csv")
    indices.to_csv(tables/"table_07_indexed_comparison.csv")
    weekly_changes.to_csv(tables/"table_08_weekly_changes.csv")
    corr = (float(weekly_changes.iloc[:, 0].corr(weekly_changes.iloc[:, 1]))
            if len(weekly_changes) > 3 else np.nan)
    summary = {
        "ontario_observations": int(len(on)),
        "ontario_markets": int(on["Market"].nunique()),
        "ontario_cities": int(on.loc[on["Market_Type"] == "City", "Market"].nunique()),
        "ontario_first": str(on["Date"].min().date()),
        "ontario_last": str(on["Date"].max().date()),
        "eia_observations": int(len(us)),
        "eia_regions": int(us["Region"].nunique()),
        "eia_first": str(us["Date"].min().date()),
        "eia_last": str(us["Date"].max().date()),
        "primary_ontario_market": primary_market,
        "common_weeks": int(len(indices)),
        "usable_weekly_change_pairs": int(len(weekly_changes)),
        "contemporaneous_weekly_change_correlation": corr,
    }
    import json
    (tables/"table_09_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return {"ontario": ont, "eia": eia, "summary": summary}


def narrative(summary: dict) -> str:
    r = summary
    corr = r["contemporaneous_weekly_change_correlation"]
    corr_text = f"{corr:.3f}" if pd.notna(corr) else "not estimable"
    return f"""### Observed dataset characteristics

The Ontario regular gasoline sample contains **{r['ontario_observations']:,} valid market-week observations** across **{r['ontario_markets']} published market series**, of which **{r['ontario_cities']} were classified as individual city markets**. The included Ontario survey dates span **{r['ontario_first']} to {r['ontario_last']}**. The U.S. EIA sample contains **{r['eia_observations']:,} weekly regional observations** for **{r['eia_regions']} reported markets**, covering **{r['eia_first']} to {r['eia_last']}**.

A common-week descriptive comparison was constructed for **{r['primary_ontario_market']} and the U.S. national regular gasoline series**. The two series share **{r['common_weeks']:,} aligned weekly price observations**. After excluding multi-week gaps, **{r['usable_weekly_change_pairs']:,} valid paired weekly changes** remain. Their contemporaneous Pearson correlation is **{corr_text}**. This correlation is descriptive, is not a causal estimate, and must not be treated as evidence of forecast skill.

Direct comparisons of absolute Ontario and U.S. pump prices are invalid without accounting for both currency and volume units. Accordingly, the cross-country figure uses a dimensionless price index with a common reference week. Although prices are aligned by Monday-starting calendar weeks, the underlying survey and publication timestamps can differ; forecasting experiments must subsequently impose feature-availability cutoffs to prevent look-ahead bias.
"""
