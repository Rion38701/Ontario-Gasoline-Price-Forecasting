"""Reproducible acquisition and descriptive analysis of public retail fuel prices.

MENG-4040-0NA | Ontario/U.S. comparative forecasting research
Authors: Rion Rodrigues and Daud Adhami

The raw source files are never modified. Functions make no forecasting claims.
"""
from __future__ import annotations

from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
import json
import os
import re

import numpy as np
import pandas as pd
import requests

ONTARIO_URL = "https://ontario.ca/v1/files/fuel-prices/fueltypesall.csv"
EIA_URL = "https://api.eia.gov/v2/petroleum/pri/gnd/data/"
# Official EIA weekly regular gasoline series, dollars per U.S. gallon.
EIA_SERIES = {
    "United States": "EMM_EPMR_PTE_NUS_DPG",
    "East Coast (PADD 1)": "EMM_EPMR_PTE_R10_DPG",
    "Midwest (PADD 2)": "EMM_EPMR_PTE_R20_DPG",
    "Gulf Coast (PADD 3)": "EMM_EPMR_PTE_R30_DPG",
    "Rocky Mountain (PADD 4)": "EMM_EPMR_PTE_R40_DPG",
    "West Coast (PADD 5)": "EMM_EPMR_PTE_R50_DPG",
}
DATA_CUTOFF = pd.Timestamp("2026-11-30")  # frozen research snapshot


def file_sha256(path: Path) -> str:
    result = sha256()
    with Path(path).open("rb") as f:
        for part in iter(lambda: f.read(2**20), b""):
            result.update(part)
    return result.hexdigest()


def safe_download(url: str, path: Path, params: dict | None = None) -> None:
    """Download a source snapshot once; preserve its bytes on repeat execution."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file() and path.stat().st_size > 0:
        return
    response = requests.get(
        url, params=params, timeout=75,
        headers={"User-Agent": "MENG4040-AcademicResearch/1.0 (public government data)",
                 "Accept": "text/csv,application/json,*/*"},
    )
    response.raise_for_status()
    payload = response.content
    if not payload or len(payload) < 100:
        raise ValueError(f"Download unexpectedly short: {url}")
    if payload[:200].lstrip().lower().startswith((b"<html", b"<!doctype")):
        raise ValueError(f"HTML response received instead of source data: {url}")
    temp_path = path.with_suffix(path.suffix + ".tmp")
    temp_path.write_bytes(payload)
    temp_path.replace(path)


def acquire_ontario(root: Path) -> Path:
    path = Path(root) / "data" / "raw" / "ontario" / "fueltypesall.csv"
    safe_download(ONTARIO_URL, path)
    return path


def acquire_eia(root: Path) -> list[Path]:
    """Retrieve each EIA region as original JSON; use EIA_API_KEY if provided."""
    raw_dir = Path(root) / "data" / "raw" / "eia"
    raw_dir.mkdir(parents=True, exist_ok=True)
    key = os.getenv("EIA_API_KEY", "").strip()
    paths = []
    for area, sid in EIA_SERIES.items():
        path = raw_dir / (sid + ".json")
        params = {
            "frequency": "weekly",
            "data[0]": "value",
            "facets[series][]": sid,
            "sort[0][column]": "period",
            "sort[0][direction]": "asc",
            "length": "5000",
            "start": "1990-01-01",
            "end": DATA_CUTOFF.strftime("%Y-%m-%d"),
        }
        if key:
            params["api_key"] = key
        safe_download(EIA_URL, path, params=params)
        # Never persist erroneous API payloads as valid snapshots.
        doc = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(doc.get("response", {}).get("data"), list):
            path.unlink(missing_ok=True)
            raise ValueError(f"EIA response for {area} is not a series; see API response."
                             " If API access is restricted, supply an EIA_API_KEY.")
        paths.append(path)
    return paths


def _read_csv(path: Path) -> pd.DataFrame:
    for encoding in ["utf-8-sig", "cp1252"]:
        try:
            return pd.read_csv(path, encoding=encoding, low_memory=False)
        except UnicodeDecodeError:
            pass
    raise UnicodeError("Unsupported original file encoding")


def _schema_columns(df: pd.DataFrame):
    headers = {str(x).strip().lower().replace("_", " "): x for x in df.columns}
    date_col = next((v for k, v in headers.items() if k == "date"), None)
    fuel_col = next((v for k, v in headers.items() if k in ("fuel type", "fueltype", "fuel")), None)
    if date_col is None or fuel_col is None:
        raise ValueError(f"Expected Date and Fuel Type columns, got {list(df.columns)}")
    return date_col, fuel_col


def prepare_ontario(path: Path) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    original = _read_csv(path)
    date_col, fuel_col = _schema_columns(original)
    fuel_labels = original[fuel_col].dropna().astype(str).value_counts()
    # Restrict to regular retail gasoline, not premium, diesel, or all grades.
    mask = original[fuel_col].astype(str).str.contains(
        r"\bregular\b.*\b(?:gasoline|gas|unleaded)\b", case=False,
        na=False, regex=True)
    selected = original.loc[mask].copy()
    if selected.empty:
        raise ValueError("No regular gasoline records. Actual fuel labels: "
                         + str(fuel_labels.head(15).to_dict()))
    selected["Date"] = pd.to_datetime(selected[date_col], errors="coerce")
    invalid_dates = int(selected["Date"].isna().sum())
    selected = selected.dropna(subset=["Date"])
    selected = selected.loc[selected["Date"] <= DATA_CUTOFF]
    skip_cols = {date_col, fuel_col, "Date"}
    price_cols = [c for c in selected.columns if c not in skip_cols
                  and not re.search(r"^(unnamed|year|week|month|index|id|note|comment)",
                                    str(c).strip(), re.I)]
    long = selected.melt(id_vars=["Date"], value_vars=price_cols,
                         var_name="Market", value_name="Raw_Price")
    long["Price_cad_cents_per_litre"] = pd.to_numeric(
        long["Raw_Price"].astype(str).str.replace(",", "", regex=False)
                          .str.replace("$", "", regex=False).str.strip(), errors="coerce")
    invalid_price_mask = (long["Price_cad_cents_per_litre"].isna()
                          | (long["Price_cad_cents_per_litre"] <= 0)
                          | (long["Price_cad_cents_per_litre"] > 500))
    invalid_prices = int(invalid_price_mask.sum())
    long = long.loc[~invalid_price_mask].copy()
    long["Market"] = long["Market"].astype(str).str.strip()
    long["Market_Type"] = np.where(
        long["Market"].str.contains(r"Ontario|Average|Regional|Total|Canada|Northern|Southern|Provincial", case=False),
        "Aggregate", "City")
    dups = int(long.duplicated(subset=["Date", "Market"]).sum())
    long = long.groupby(["Date", "Market", "Market_Type"], as_index=False)[
        "Price_cad_cents_per_litre"].mean()
    long["Week_Monday"] = long["Date"].dt.to_period("W-SUN").dt.start_time
    long = long.sort_values(["Date", "Market"]).reset_index(drop=True)
    if long.empty or long["Market"].nunique() < 2:
        raise ValueError("Ontario dataset has insufficient valid price observations")
    if long["Date"].min() > DATA_CUTOFF:
        raise ValueError("Ontario data are outside research cutoff")
    diagnostics = {
        "raw_rows": len(original),
        "fuel_type_counts": fuel_labels.head(20).to_dict(),
        "regular_rows_before_date_validation": int(mask.sum()),
        "invalid_regular_dates": invalid_dates,
        "invalid_or_missing_market_prices": invalid_prices,
        "duplicated_date_market_rows_averaged": dups,
        "retained_market_observations": len(long),
        "retained_markets": long["Market"].nunique(),
        "date_start": str(long["Date"].min().date()),
        "date_end": str(long["Date"].max().date()),
    }
    return long, diagnostics, original


def prepare_eia(paths: list[Path]) -> tuple[pd.DataFrame, dict]:
    pieces = []
    per_series = {}
    for area, sid in EIA_SERIES.items():
        path = next((p for p in paths if p.stem == sid), None)
        if path is None:
            raise FileNotFoundError(f"Missing EIA series: {sid}")
        doc = json.loads(path.read_text(encoding="utf-8"))
        rows = doc.get("response", {}).get("data", [])
        if not rows:
            raise ValueError(f"EIA returned no observations for {area} ({sid})")
        frame = pd.DataFrame(rows)
        if not {"period", "value"}.issubset(frame.columns):
            raise ValueError(f"EIA schema changed: {list(frame.columns)}")
        frame["Date"] = pd.to_datetime(frame["period"], errors="coerce")
        frame["Price_usd_per_gallon"] = pd.to_numeric(frame["value"], errors="coerce")
        before = len(frame)
        frame = frame.loc[frame["Date"].notna()
                          & frame["Price_usd_per_gallon"].between(0.01, 15)
                          & (frame["Date"] <= DATA_CUTOFF)].copy()
        frame["Region"] = area
        frame["Series_ID"] = sid
        pieces.append(frame[["Date", "Region", "Series_ID", "Price_usd_per_gallon"]])
        per_series[area] = {"raw_rows": before, "valid_rows": len(frame)}
    out = pd.concat(pieces, ignore_index=True)
    duplicates = int(out.duplicated(subset=["Date", "Region"]).sum())
    if duplicates:
        raise ValueError(f"Unexpected duplicate EIA observations: {duplicates}")
    out = out.sort_values(["Date", "Region"]).reset_index(drop=True)
    out["Week_Monday"] = out["Date"].dt.to_period("W-SUN").dt.start_time
    return out, per_series


def manifest(root: Path, raw_paths: list[Path]) -> dict:
    result = {
        "project": "News-Augmented Hybrid Machine Learning Framework for Regional Gasoline Price Forecasting",
        "cutoff_date": str(DATA_CUTOFF.date()),
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "files": [],
    }
    for path in raw_paths:
        path = Path(path)
        result["files"].append({
            "relative_path": str(path.relative_to(root)).replace("\\", "/"),
            "sha256": file_sha256(path), "bytes": path.stat().st_size,
            "official_source": ONTARIO_URL if path.suffix == ".csv" else EIA_URL,
        })
    return result


def export_tables(root: Path, on: pd.DataFrame, us: pd.DataFrame,
                  diagnostics: dict, eia_diag: dict, prov: dict) -> dict:
    out = Path(root) / "data" / "processed"
    tables = Path(root) / "outputs" / "tables"
    out.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)
    on.to_csv(out / "ontario_regular_gasoline_weekly.csv", index=False)
    us.to_csv(out / "eia_us_regional_regular_gasoline_weekly.csv", index=False)
    ont_cov = on.groupby(["Market", "Market_Type"])["Date"].agg(
        ["count", "min", "max"]).reset_index()
    ont_cov.to_csv(tables / "table_01_ontario_coverage.csv", index=False)
    us_cov = us.groupby("Region")["Date"].agg(["count", "min", "max"]).reset_index()
    us_cov.to_csv(tables / "table_02_eia_coverage.csv", index=False)
    all_weeks = sorted(set(on["Week_Monday"]) | set(us["Week_Monday"]))
    audit = pd.DataFrame({"Week_Monday": all_weeks})
    audit["Ontario_market_count"] = audit["Week_Monday"].map(
        on.groupby("Week_Monday")["Market"].nunique()).fillna(0).astype(int)
    audit["EIA_region_count"] = audit["Week_Monday"].map(
        us.groupby("Week_Monday")["Region"].nunique()).fillna(0).astype(int)
    audit.to_csv(tables / "table_03_weekly_coverage.csv", index=False)
    (tables / "table_04_data_quality.json").write_text(
        json.dumps({"ontario": diagnostics, "eia": eia_diag}, indent=2, default=str), encoding="utf-8")
    (Path(root) / "data" / "source_manifest.json").write_text(
        json.dumps(prov, indent=2, default=str), encoding="utf-8")
    return {"ontario_coverage": ont_cov, "eia_coverage": us_cov, "weekly_coverage": audit}


def prepare_contrast(on: pd.DataFrame, us: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    # Compare indexed percentage changes, not CAD price levels with USD price levels.
    city = on.loc[on["Market_Type"] == "City"]
    preferred = ["Toronto", "Ottawa", "London", "Sudbury", "Windsor"]
    unique_cities = set(city["Market"])
    market = next((m for m in preferred if m in unique_cities), None)
    if market is None:
        market = city.groupby("Market").size().idxmax()
    city_data = city.loc[city["Market"] == market].groupby("Week_Monday")[
        "Price_cad_cents_per_litre"].mean().rename("Ontario_CAD_cents_per_litre")
    eia = us.loc[us["Region"] == "United States"].groupby("Week_Monday")[
        "Price_usd_per_gallon"].mean().rename("US_USD_per_gallon")
    aligned = pd.concat([city_data, eia], axis=1).dropna().sort_index()
    if len(aligned) < 52:
        raise ValueError("Fewer than 52 common weekly records for Ontario and EIA")
    # Indexed at the first common week; units and currency need not be converted.
    indices = aligned.div(aligned.iloc[0]).mul(100)
    indices.columns = ["Ontario_index", "US_index"]
    # Rates should be calculated on the underlying full series, then aligned;
    # do not compute a change across missing weeks as if it were a single week.
    city_changes = city_data.sort_index().pct_change(fill_method=None)
    us_changes = eia.sort_index().pct_change(fill_method=None)
    weekly_changes = pd.concat([city_changes, us_changes], axis=1).dropna()
    # Exclude gaps >7 days from a weekly-change analysis.
    on_gaps = city_data.index.to_series().diff().dt.days
    us_gaps = eia.index.to_series().diff().dt.days
    eligible_dates = set(city_data.index[on_gaps.eq(7)]) & set(eia.index[us_gaps.eq(7)])
    weekly_changes = weekly_changes.loc[weekly_changes.index.isin(eligible_dates)]
    return indices, weekly_changes, market
