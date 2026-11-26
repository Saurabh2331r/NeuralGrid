"""Inference only. Feature definitions reproduce NeuralGrid_Colab cells 3, 4, 7."""
from pathlib import Path
import io
import json
import re
import hashlib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TZ = 'Asia/Kolkata'
STEP, DAY = pd.Timedelta(minutes=5), pd.Timedelta(days=1)
WX = ['temp', 'dwpt', 'rhum', 'wdir', 'wspd', 'pres']
UNITS = dict(demand='MW', temp='C', dwpt='C', rhum='%', wdir='degrees', wspd='km/h', pres='hPa')
TARGETS = {'peak': ('peak_demand_met_mw', 'MW'), 'energy': ('energy_met_mu', 'MU')}
MODEL_KEYS = ['curve_weather_xgb', 'curve_demand_calendar_xgb', 'daily_peak_weather_xgb', 'daily_energy_weather_xgb']
FILES = dict(curve='powerdemand_5min_2021_to_2024_with weather.csv',
             daily='DelhiGridAI_Integrated_Daily_Dataset_Detailed.csv',
             weather='DelhiGridAI_Weather_Daily_History.csv',
             peak='DelhiGridAI_Modeling_Peak_Demand.csv',
             energy='DelhiGridAI_Modeling_Daily_Energy.csv',
             synthetic='NeuralGrid_Synthetic_39_Days_5min.csv')


def normal(s):
    return re.sub(r'[^a-z0-9]+', '_', str(s).strip().lower()).strip('_')


def read_csv(value):
    f = pd.read_csv(io.BytesIO(value) if isinstance(value, bytes) else value)
    f.columns = [normal(c) for c in f]
    if f.columns.duplicated().any():
        raise ValueError('Duplicate column names after normalization.')
    return f.loc[:, ~f.columns.str.startswith('unnamed')]


def times(values, naive_tz=None):
    out = []
    for v in values:
        t = pd.Timestamp(v)
        if pd.isna(t):
            raise ValueError(f'Invalid timestamp: {v}')
        if t.tzinfo is None:
            if not naive_tz:
                raise ValueError(f'Declare a timezone for naive timestamp {v}.')
            t = t.tz_localize(naive_tz)
        out.append(t.tz_convert(TZ))
    return pd.DatetimeIndex(out)


def stamp_column(f):
    for c in ['datetime', 'timestamp', 'date', 'time', 'datetime_ist', 'date_ist']:
        if c in f:
            return c
    raise ValueError('Expected datetime, timestamp, date, datetime_ist, or date_ist.')


def grid(f, frequency, tz=None):
    c = stamp_column(f)
    index = times(f[c], tz)
    bad = index[index != index.floor(frequency)]
    if len(bad):
        raise ValueError('Off-grid readings: ' + ', '.join(map(str, bad)))
    f = f.drop(columns=c).set_axis(index).sort_index()
    if f.empty:
        raise ValueError('Input has no rows.')
    conflicts = f.groupby(level=0).nunique(dropna=True).gt(1).any(axis=1)
    if conflicts.any():
        raise ValueError('Conflicting duplicates: ' + ', '.join(map(str, conflicts[conflicts].index)))
    return f.groupby(level=0).first().reindex(pd.date_range(index.min(), index.max(), freq=frequency))


def numeric(f):
    return f.apply(pd.to_numeric, errors='coerce').replace([np.inf, -np.inf], np.nan)


def demand(f):
    for c in ['power_demand', 'demand_mw', 'demand']:
        if c in f:
            s = numeric(f[[c]])[c]
            return s.where(s > 0).rename('demand')
    raise ValueError('History requires Power demand, demand_mw, or demand, in MW.')


def intervals(index, step):
    idx = pd.DatetimeIndex(index).unique().sort_values()
    if not len(idx):
        return ''
    start = np.r_[True, (idx[1:] - idx[:-1]) != step]
    end = np.r_[start[1:], True]
    return '; '.join(str(a) if a == b else f'{a} through {b}' for a, b in zip(idx[start], idx[end]))


def require(s, label, step):
    bad = s.index[s.isna()]
    if len(bad):
        raise ValueError(f'{label} missing: {intervals(bad, step)}')


def slots(date):
    t = times([date], TZ)[0]
    if t != t.normalize():
        raise ValueError('Target must be a calendar date at midnight IST.')
    return pd.date_range(t, periods=288, freq=STEP, name='datetime_ist')


def calendar(index):
    slot = index.hour * 12 + index.minute // 5
    return pd.DataFrame(dict(slot_sin=np.sin(2*np.pi*slot/288), slot_cos=np.cos(2*np.pi*slot/288),
        dow=index.dayofweek, weekend=(index.dayofweek >= 5).astype(int), month=index.month,
        year_sin=np.sin(2*np.pi*index.dayofyear/365.25), year_cos=np.cos(2*np.pi*index.dayofyear/365.25)), index=index)


def curve_features(index, history, weather=None):
    f = calendar(index)
    cutoff = index.normalize()
    for lag in (1, 2, 7, 14):
        f[f'demand_lag_{lag}d'] = history.reindex(index-lag*DAY).to_numpy()
    for offset in (1, 2, 3, 12):
        f[f'cutoff_lag_{offset}'] = history.reindex(cutoff-offset*STEP).to_numpy()
    for count in (3, 12, 288):
        r = history.rolling(count, min_periods=count)
        f['moving_avg_3' if count == 3 else f'cutoff_mean_{count}'] = r.mean().reindex(cutoff-STEP).to_numpy()
        f[f'cutoff_std_{count}'] = r.std(ddof=0).reindex(cutoff-STEP).to_numpy()
    if weather is not None:
        w = weather.reindex(index)
        angle = np.deg2rad(w.wdir)
        f = f.join(w.drop(columns='wdir').assign(wdir_sin=np.sin(angle), wdir_cos=np.cos(angle)))
    return f.astype('float32')


def daily_features(index, history, weather):
    f = calendar(index).drop(columns=['slot_sin', 'slot_cos'])
    for lag in (1, 2, 7, 14):
        f[f'demand_lag_{lag}d'] = history.reindex(index-lag*DAY).to_numpy()
    for count in (3, 7, 14):
        r = history.rolling(count, min_periods=count)
        f[f'previous_mean_{count}d'] = r.mean().reindex(index-DAY).to_numpy()
        f[f'previous_std_{count}d'] = r.std(ddof=0).reindex(index-DAY).to_numpy()
    return f.join(weather.reindex(index)).astype('float32')


def required_curve(index):
    required = index-DAY
    for lag in (2, 7, 14):
        required = required.union(index-lag*DAY)
    return required.sort_values()


def metadata(path):
    if not path.exists():
        raise ValueError(f'Missing {path.name}. Copy it from Colab NeuralGrid_exports/models/.')
    m = json.loads(path.read_text(encoding='utf-8-sig'))
    expected = dict(timezone=TZ, curve_frequency='5min', slots_per_day=288, input_units=UNITS,
        curve_lag_days=[1, 2, 7, 14], curve_cutoff_lag_slots=[1, 2, 3, 12],
        curve_rolling_slots=[3, 12, 288], daily_lag_days=[1, 2, 7, 14],
        daily_rolling_days=[3, 7, 14], rolling_std_ddof=0, synthetic_training=False)
    for k, v in expected.items():
        if m.get(k) != v:
            raise ValueError(f'Unsupported metadata {k}: expected {v}, got {m.get(k)}. Reconcile with notebook.')
    for k in ['feature_order', 'daily_weather_fields', 'xgboost_version', 'split_dates']:
        if k not in m:
            raise ValueError(f'Metadata missing {k}. Re-export notebook Cell 9.')
    return m


def load_model(path, key, m):
    if not path.exists():
        raise ValueError(f'Missing {path.name}. Copy the JSON export into models/.')
    try:
        from xgboost import XGBRegressor
        model = XGBRegressor()
        model.load_model(str(path))
    except Exception as e:
        raise ValueError(f'Cannot load {path.name}: {e}. Install xgboost=={m["xgboost_version"]}.') from e
    names = model.get_booster().feature_names
    if not names or names != m['feature_order'].get(key):
        raise ValueError(f'{key}: JSON feature names/order disagree with preprocessing metadata.')
    idx = slots('2026-11-07')
    empty = pd.Series(dtype=float, index=pd.DatetimeIndex([], tz=TZ))
    expected = (list(curve_features(idx, empty, pd.DataFrame(index=idx, columns=WX, dtype=float)))
        if key == 'curve_weather_xgb' else list(curve_features(idx, empty))
        if key == 'curve_demand_calendar_xgb' else
        list(daily_features(idx[:1], empty, pd.DataFrame(index=idx[:1], columns=m['daily_weather_fields']))))
    if names != expected:
        raise ValueError(f'{key}: notebook feature contract differs. Expected {expected}; model has {names}.')
    return model


def prediction(model, features):
    names = model.get_booster().feature_names
    if set(features) != set(names):
        raise ValueError(f'Feature mismatch: missing {set(names)-set(features)}, extra {set(features)-set(names)}')
    x = features.loc[:, names].astype('float32')
    if not np.isfinite(x.to_numpy()).all():
        raise ValueError('Inference features contain missing or nonfinite values.')
    y = np.maximum(0, model.predict(x))
    if not np.isfinite(y).all():
        raise ValueError('Model returned nonfinite predictions.')
    return y


def check_weather(w, index, step):
    missing = sorted(set(WX)-set(w))
    if missing:
        raise ValueError(f'Missing weather fields: {missing}')
    w = numeric(w[WX]).reindex(index)
    bounds = dict(temp=(-20, 65), dwpt=(-60, 60), rhum=(0, 100), wdir=(0, 360), wspd=(0, 250), pres=(800, 1150))
    for c, (lo, hi) in bounds.items():
        require(w[c], f'Weather {c}', step)
        bad = w.index[~w[c].between(lo, hi)]
        if len(bad):
            raise ValueError(f'{c} outside {UNITS[c]} range: {intervals(bad, step)}')
    return w


def hourly_weather(frame, index):
    hours = pd.date_range(index[0], periods=24, freq='h')
    w = check_weather(frame, hours, pd.Timedelta(hours=1))
    return w.reindex(index.floor('h')).set_axis(index)


def summary(curve, source):
    v = curve['predicted_demand_mw']
    if len(v) != 288 or not v.index.equals(slots(v.index[0])) or not np.isfinite(v).all() or (v < 0).any():
        raise ValueError('Curve must contain exactly 288 finite nonnegative values on the target IST grid.')
    peak = float(v.max())
    return pd.DataFrame([dict(date=str(v.index[0].date()), source=source, peak_mw=peak,
        peak_time_ist=v.idxmax().isoformat(), energy_mu=float(v.sum()*(5/60)/1000),
        load_factor_percent=float(v.mean()/peak*100) if peak > 0 else np.nan)])


def forecast_curve(model, date, hist, weather, source):
    index = slots(date)
    hist = hist.loc[hist.index < index[0]]
    require(hist.reindex(required_curve(index)), 'Pre-cutoff demand MW', STEP)
    # Keep gaps on the complete 14-day grid; never compact rows before rolling.
    hist = hist.reindex(pd.date_range(index[0]-14*DAY, index[0]-STEP, freq=STEP))
    curve = pd.DataFrame({'predicted_demand_mw': prediction(model, curve_features(index, hist, weather))}, index=index)
    return curve, summary(curve, source)


def live_times(date, issued, vintage, tz):
    issue, vintage = times([issued, vintage], tz)
    cutoff = slots(date)[0]
    if not vintage <= issue <= cutoff or issue > pd.Timestamp.now(tz=TZ):
        raise ValueError('Require weather issuance <= forecast issuance <= target midnight; issuance cannot be in the future.')
    return issue


def available_history(f, required, issue, frequency, tz):
    # Additional provenance field for live mode; no inferred availability.
    if 'available_at' not in f:
        raise ValueError('Live history requires available_at for each required reading, plus a verified actual source.')
    selected = f.reindex(required)
    require(selected.available_at, 'Demand availability timestamp', pd.Timedelta(frequency))
    available = times(selected.available_at, tz)
    earliest = required + (DAY if frequency == '1D' else pd.Timedelta(0))
    bad = (available < earliest) | (available > issue)
    if bad.any():
        raise ValueError('Demand unavailable at issuance or availability precedes observation completion: ' + intervals(required[bad], pd.Timedelta(frequency)))
    return f.loc[(f.index < issue) & (f.index < required.max()+pd.Timedelta(frequency))]


def daily_weather_fields(raw, fields):
    # Reproduce notebook Cell 4 exactly, including re-encoding existing wind_direction_sin/cos.
    out = numeric(raw).copy()
    for c in raw:
        if re.search(r'wdir|wind.*(dir|degree)', c):
            for suffix, fn in [('sin', np.sin), ('cos', np.cos)]:
                key = c+'_'+suffix
                if key not in raw:
                    out[key] = fn(np.deg2rad(pd.to_numeric(raw[c], errors='coerce')))
    missing = sorted(set(fields)-set(out))
    if missing:
        raise ValueError(f'Missing daily forecast fields: {missing}. Supply a separate daily weather CSV in the documented units.')
    return out[fields]


def aggregate_hourly(w, index):
    h = check_weather(w, pd.date_range(index[0], periods=24, freq='h'), pd.Timedelta(hours=1))
    angle = np.deg2rad(h.wdir)
    sin, cos = np.sin(angle).mean(), np.cos(angle).mean()
    return pd.DataFrame([dict(temp_mean_c=h.temp.mean(), temp_min_c=h.temp.min(), temp_max_c=h.temp.max(),
        temp_range_c=h.temp.max()-h.temp.min(), dew_point_mean_c=h.dwpt.mean(),
        relative_humidity_mean_pct=h.rhum.mean(), relative_humidity_min_pct=h.rhum.min(),
        relative_humidity_max_pct=h.rhum.max(), wind_speed_mean_kmh=h.wspd.mean(),
        wind_speed_max_kmh=h.wspd.max(), surface_pressure_mean_hpa=h.pres.mean(),
        wind_direction_mean_deg=np.degrees(np.arctan2(sin, cos)) % 360,
        wind_direction_sin=sin, wind_direction_cos=cos)], index=index[:1])


def forecast_daily(model, task, date, history, raw_weather, fields):
    index = slots(date)[:1]
    required = pd.date_range(index[0]-14*DAY, periods=14, freq='D')
    history = history.where(history > 0).reindex(required)
    require(history, f'Actual daily {task}', DAY)
    w = daily_weather_fields(raw_weather.reindex(index), fields)
    for c in fields:
        require(w[c], f'Daily weather {c}', DAY)
    return float(prediction(model, daily_features(index, history, w))[0])


def reset_results(state, fingerprint):
    if state.get('input_fingerprint') != fingerprint:
        state.pop('results', None)
        state['input_fingerprint'] = fingerprint


def fingerprint(parts):
    h = hashlib.sha256()
    for p in parts:
        b = p if isinstance(p, bytes) else repr(p).encode()
        h.update(len(b).to_bytes(8, 'big')); h.update(b)
    return h.hexdigest()


def supplement_weather(integrated, weather, dictionary):
    """Only documented weather columns, with notebook's overlap agreement rule."""
    units = dictionary.set_index('column_name')['unit_or_values'].to_dict()
    result = integrated.copy()
    for c in weather:
        if c not in units or not re.search(r'temp|dew|humidity|wind|pressure|precip|cloud|radiation', c):
            continue
        right = pd.to_numeric(weather[c], errors='coerce').reindex(result.index)
        left = pd.to_numeric(result[c], errors='coerce') if c in result else pd.Series(np.nan, index=result.index)
        overlap = left.notna() & right.notna()
        if c not in result or (overlap.any() and np.isclose(left[overlap], right[overlap], rtol=.01, atol=.01).mean() >= .95):
            result[c] = left.combine_first(right)
    return result
