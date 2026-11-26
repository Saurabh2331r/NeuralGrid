"""Shared feature engineering and recursive forecasting helpers for DelhiGrid AI."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional

import joblib
import numpy as np
import pandas as pd

WEATHER_COLUMNS = ["temp", "dwpt", "rhum", "wdir", "wspd", "pres"]
FREQS = {"5min": "5min", "hourly": "h", "daily": "D"}


def _normalise_column_name(name: object) -> str:
    return " ".join(str(name).strip().lower().replace("_", " ").replace("-", " ").split())


def canonicalise_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Convert common source-column variants to the project's canonical names."""
    rename = {}
    for col in frame.columns:
        key = _normalise_column_name(col)
        if key in {"datetime", "date time", "timestamp", "date"}:
            rename[col] = "datetime"
        elif key in {"power demand", "demand", "load", "power"}:
            rename[col] = "demand"
        elif key in WEATHER_COLUMNS:
            rename[col] = key
    out = frame.rename(columns=rename).copy()
    if "datetime" not in out.columns:
        raise ValueError("Could not find a datetime column. Expected 'datetime' or 'date'.")
    if "demand" not in out.columns:
        raise ValueError("Could not find demand. Expected 'Power demand' or 'demand'.")
    return out


def read_demand_csv(source) -> tuple[pd.DataFrame, dict]:
    """Read and clean the 5-minute source CSV; returns indexed data and QA report."""
    from . import neuralgrid as ng
    raw=ng.read_csv(source.getvalue() if hasattr(source,'getvalue') else source)
    frame=ng.grid(raw,'5min',ng.TZ)
    frame['demand']=ng.demand(frame)
    frame.index=frame.index.tz_localize(None);frame.index.name='datetime'
    return frame, {'input_rows':len(raw),'retained_5min_slots':len(frame),
        'unresolved_missing_demand_slots':int(frame.demand.isna().sum())}


def resample_for_frequency(base: pd.DataFrame, freq: str) -> pd.DataFrame:
    """Aggregate observed five-minute load/weather to a regular target frequency."""
    if freq not in {"5min", "h", "D"}:
        raise ValueError(f"Unsupported frequency: {freq}")
    agg = {"demand": "mean"}
    agg.update({c: "mean" for c in WEATHER_COLUMNS if c in base.columns})
    out = base.resample(freq).agg(agg)
    if freq == "h":
        coverage = base["demand"].resample("h").count()
        out.loc[coverage.reindex(out.index).fillna(0) < 12, "demand"] = np.nan
    elif freq == "D":
        coverage = base["demand"].resample("D").count()
        out.loc[coverage.reindex(out.index).fillna(0) < 288, "demand"] = np.nan
    # Missing demand stays missing; never fabricate lag observations.
    last_valid = out["demand"].last_valid_index()
    if last_valid is None:
        raise ValueError(f"No complete demand observations for frequency {freq}.")
    out = out.loc[:last_valid]
    for col in WEATHER_COLUMNS:
        if col in out.columns:
            out[col] = out[col].interpolate(method="time", limit=12, limit_area="inside")
            out[col] = out[col].ffill().bfill()
    return out


def build_holiday_sets(index: pd.DatetimeIndex, manual_calendar: Optional[pd.DataFrame] = None) -> tuple[set, set]:
    """Return Indian/Delhi public holidays and manually supplied festival dates."""
    year_min = int(index.min().year) if len(index) else 2021
    year_max = int(index.max().year) + 2 if len(index) else 2028
    holiday_dates: set = set()
    try:
        import holidays
        cal = holidays.country_holidays("IN", subdiv="DL", years=range(year_min, year_max + 1))
        holiday_dates = set(cal.keys())
    except Exception:
        # Manual dates still work if the optional holidays package is unavailable.
        holiday_dates = set()

    festival_dates: set = set()
    if manual_calendar is not None and not manual_calendar.empty:
        cols = {_normalise_column_name(c): c for c in manual_calendar.columns}
        date_col = cols.get("date") or cols.get("datetime")
        if date_col:
            parsed = pd.to_datetime(manual_calendar[date_col], errors="coerce").dropna()
            festival_dates = set(parsed.dt.date)
    return holiday_dates, festival_dates


def calendar_features(index: pd.DatetimeIndex, holiday_dates: Iterable, festival_dates: Iterable) -> pd.DataFrame:
    idx = pd.DatetimeIndex(index)
    hour = idx.hour.to_numpy(dtype=float)
    dow = idx.dayofweek.to_numpy(dtype=float)
    doy = idx.dayofyear.to_numpy(dtype=float)
    result = pd.DataFrame(index=idx)
    result["month"] = idx.month
    result["day"] = idx.day
    result["dayofweek"] = idx.dayofweek
    result["dayofyear"] = idx.dayofyear
    result["hour"] = idx.hour
    result["minute"] = idx.minute
    result["is_weekend"] = (idx.dayofweek >= 5).astype(int)
    result["is_holiday"] = [int(d in holiday_dates) for d in idx.date]
    result["is_festival"] = [int(d in festival_dates) for d in idx.date]
    result["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
    result["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
    result["dow_sin"] = np.sin(2 * np.pi * dow / 7.0)
    result["dow_cos"] = np.cos(2 * np.pi * dow / 7.0)
    result["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    result["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    return result


def default_lags(freq: str) -> tuple[list[int], list[int]]:
    if freq == "5min":
        return [1, 2, 3, 6, 12, 18, 24, 36, 72, 144, 288], [3, 12, 36, 72, 288]
    if freq == "h":
        return [1, 2, 3, 6, 12, 24, 48, 72, 168, 336], [3, 6, 12, 24, 72, 168]
    return [1, 2, 3, 7, 14, 21, 28, 30, 60, 90, 180, 365], [7, 14, 30, 60, 90]


def make_supervised(frame: pd.DataFrame, freq: str, holiday_dates: set, festival_dates: set):
    lags, windows = default_lags(freq)
    x = pd.DataFrame(index=frame.index)
    for lag in lags:
        x[f"demand_lag_{lag}"] = frame["demand"].shift(lag)
    prior = frame["demand"].shift(1)
    for window in windows:
        roll = prior.rolling(window=window, min_periods=window)
        x[f"demand_roll_mean_{window}"] = roll.mean()
        x[f"demand_roll_std_{window}"] = roll.std()
    x = x.join(calendar_features(frame.index, holiday_dates, festival_dates))
    weather_cols = [c for c in WEATHER_COLUMNS if c in frame.columns]
    if weather_cols:
        x = x.join(frame[weather_cols])
    joined = x.join(frame["demand"].rename("target")).dropna()
    return joined.drop(columns="target"), joined["target"], lags, windows, weather_cols


def build_climatology(frame: pd.DataFrame, freq: str) -> dict:
    weather_cols = [c for c in WEATHER_COLUMNS if c in frame.columns]
    if not weather_cols:
        return {"weather_cols": [], "lookup": {}, "global": {}}
    temp = frame[weather_cols].copy()
    temp["month"] = temp.index.month
    temp["hour"] = temp.index.hour
    keys = ["month"] if freq == "D" else ["month", "hour"]
    grouped = temp.groupby(keys)[weather_cols].mean()
    lookup = {}
    for key, row in grouped.iterrows():
        if not isinstance(key, tuple):
            key = (key,)
        lookup["|".join(map(str, key))] = row.to_dict()
    return {"weather_cols": weather_cols, "lookup": lookup, "global": temp[weather_cols].mean().to_dict()}


def _future_weather(index: pd.DatetimeIndex, bundle: dict, uploaded: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    clim = bundle.get("climatology", {})
    cols = bundle.get("weather_cols", [])
    if not cols:
        return pd.DataFrame(index=index)
    result = pd.DataFrame(index=index, columns=cols, dtype=float)
    if uploaded is not None and not uploaded.empty:
        up = uploaded.copy()
        # Future-weather files need datetime plus weather fields; demand is not required.
        rename = {}
        for col in up.columns:
            key_name = _normalise_column_name(col)
            if key_name in {"datetime", "date time", "timestamp", "date"}:
                rename[col] = "datetime"
            elif key_name in WEATHER_COLUMNS:
                rename[col] = key_name
        up = up.rename(columns=rename)
        if "datetime" in up.columns:
            up["datetime"] = pd.to_datetime(up["datetime"], errors="coerce")
            up = up.dropna(subset=["datetime"]).set_index("datetime").sort_index()
            present = [c for c in cols if c in up.columns]
            if present:
                weather = up[present].apply(pd.to_numeric, errors="coerce")
                weather = weather.groupby(level=0).mean().sort_index()
                # Accept hourly weather for five-minute forecasts by forward filling after resampling.
                target_freq = bundle["freq"]
                weather = weather.resample(target_freq).mean().reindex(index.union(weather.index)).sort_index()
                weather = weather.interpolate(method="time", limit_area="inside").reindex(index)
                for col in present:
                    result[col] = weather[col]
    lookup = clim.get("lookup", {})
    global_values = clim.get("global", {})
    for ts in index:
        key = str(ts.month) if bundle["freq"] == "D" else f"{ts.month}|{ts.hour}"
        vals = lookup.get(key, global_values)
        for col in cols:
            if pd.isna(result.at[ts, col]):
                result.at[ts, col] = vals.get(col, global_values.get(col, 0.0))
    return result.astype(float)


def _feature_row(history_values: list[float], timestamp: pd.Timestamp, weather: pd.Series,
                 bundle: dict) -> pd.DataFrame:
    row = {}
    for lag in bundle["lags"]:
        row[f"demand_lag_{lag}"] = history_values[-lag] if len(history_values) >= lag else np.nan
    for window in bundle["windows"]:
        vals = np.asarray(history_values[-window:], dtype=float)
        row[f"demand_roll_mean_{window}"] = float(np.mean(vals)) if len(vals) >= window else np.nan
        row[f"demand_roll_std_{window}"] = float(np.std(vals, ddof=1)) if len(vals) >= window else np.nan
    cal = calendar_features(pd.DatetimeIndex([timestamp]), set(bundle.get("holiday_dates", [])),
                            set(bundle.get("festival_dates", [])))
    row.update(cal.iloc[0].to_dict())
    for col in bundle.get("weather_cols", []):
        row[col] = float(weather.get(col, bundle.get("climatology", {}).get("global", {}).get(col, 0.0)))
    return pd.DataFrame([row]).reindex(columns=bundle["feature_columns"])


def forecast_recursive(bundle: dict, history: pd.DataFrame, periods: int,
                       future_weather: Optional[pd.DataFrame] = None,
                       start: Optional[pd.Timestamp] = None) -> pd.DataFrame:
    """Recursively forecast from the latest observation to a requested future start."""
    if periods < 1:
        raise ValueError("periods must be at least 1")
    freq = bundle["freq"]
    history = history.copy().sort_index()
    if "demand" not in history.columns:
        history = canonicalise_columns(history.reset_index()).set_index("datetime")
    history = history[~history.index.duplicated(keep="last")]
    step = pd.tseries.frequencies.to_offset(freq)
    next_ts = history.index[-1] + step
    requested_start = pd.Timestamp(start) if start is not None else next_ts
    if requested_start.tzinfo is not None:
        requested_start = requested_start.tz_localize(None)
    # Snap forward to the model frequency; do not forecast into a partial current interval.
    future_index = pd.date_range(start=next_ts, end=requested_start, freq=freq)
    if len(future_index) == 0 or future_index[0] < next_ts:
        future_index = pd.DatetimeIndex([next_ts])
    if future_index[-1] < requested_start:
        future_index = future_index.append(pd.DatetimeIndex([requested_start])).drop_duplicates().sort_values()
    # Ensure a regular series between last observed time and forecast start.
    bridge_periods = len(future_index)
    output_index = pd.date_range(start=future_index[0], periods=bridge_periods + periods - 1, freq=freq)
    # If a requested start was not exactly on the grid, use the next valid grid point.
    forecast_start = output_index[0]
    if start is not None:
        forecast_start = pd.Timestamp(start).ceil(freq)
        if forecast_start < output_index[0]:
            forecast_start = output_index[0]
        gap = max(0, int((forecast_start - output_index[0]) / step))
        output_index = pd.date_range(start=output_index[0], periods=gap + periods, freq=freq)
    weather_df = _future_weather(output_index, bundle, future_weather)
    values = history["demand"].astype(float).tolist()
    predicted_rows = []
    for ts in output_index:
        wrow = weather_df.loc[ts] if len(weather_df.columns) else pd.Series(dtype=float)
        xrow = _feature_row(values, ts, wrow, bundle)
        if xrow.isna().any(axis=None):
            raise ValueError("Not enough historical rows to create lag features. Upload more demand history.")
        pred = float(bundle["model"].predict(xrow)[0])
        pred = max(0.0, pred)
        values.append(pred)
        predicted_rows.append({"datetime": ts, "predicted_demand": pred})
    result = pd.DataFrame(predicted_rows).set_index("datetime")
    # Return only requested forecast points, not bridge steps used to reach today.
    if start is not None:
        result = result.loc[result.index >= pd.Timestamp(start).ceil(freq)]
    return result.head(periods)


def load_bundle(path: str | Path) -> dict:
    bundle = joblib.load(path)
    required = {"model", "freq", "feature_columns", "lags", "windows", "weather_cols", "climatology"}
    missing = required - set(bundle.keys()) if isinstance(bundle, dict) else required
    if missing:
        raise ValueError(f"Model bundle {path} is not a DelhiGrid AI v2 bundle. Missing: {sorted(missing)}")
    return bundle
