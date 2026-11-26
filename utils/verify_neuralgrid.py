"""Run from project root: python -m utils.verify_neuralgrid"""
import sys
import numpy as np
import pandas as pd
from utils import neuralgrid as n


def rejected(fn, text):
    try:
        fn()
    except ValueError as e:
        assert text in str(e), str(e)
    else:
        raise AssertionError('Expected rejection: '+text)


def main():
    idx = n.slots('2026-11-07')
    assert len(idx) == 288 and idx[-1].strftime('%H:%M') == '23:55'
    hist_idx = pd.date_range(idx[0]-14*n.DAY, idx[0]-n.STEP, freq=n.STEP)
    history = pd.Series(np.arange(len(hist_idx))+1000., index=hist_idx)
    hours = pd.date_range(idx[0], periods=24, freq='h')
    hourly = pd.DataFrame(dict(temp=30., dwpt=20., rhum=60., wdir=359., wspd=10., pres=1000.), index=hours)
    weather = n.hourly_weather(hourly, idx)
    assert len(weather) == 288 and weather.iloc[:12].equals(pd.concat([weather.iloc[:1]]*12).set_axis(idx[:12]))
    f = n.curve_features(idx, history, weather)
    assert f.iloc[0].demand_lag_1d == history.loc[idx[0]-n.DAY]
    assert np.isclose(f.iloc[0].cutoff_std_3, history.tail(3).std(ddof=0))
    assert f.iloc[0].moving_avg_3 == history.tail(3).mean()
    assert np.isclose(f.iloc[0].wdir_sin, np.sin(np.deg2rad(359)))
    class Spy:
        def get_booster(self):
            return type('Booster', (), {'feature_names': list(f)})()
        def predict(self, x):
            assert list(x) == list(f)
            return np.full(len(x), 1000.)
    n.prediction(Spy(), f.loc[:, list(f)[::-1]])
    # Spy validates orchestration only; it is not a trained forecasting model.
    curve, s = n.forecast_curve(Spy(), '2026-11-07', history, weather, 'test fixture')
    assert np.isclose(s.energy_mu.iloc[0], 24.) and s.load_factor_percent.iloc[0] == 100
    future = pd.concat([history, pd.Series(999999., index=idx)])
    c2, _ = n.forecast_curve(Spy(), '2026-11-07', future, weather, 'test fixture')
    pd.testing.assert_frame_equal(curve, c2)
    assert np.isnan(n.summary(curve.assign(predicted_demand_mw=0), 'zero').load_factor_percent.iloc[0])
    bad = history.copy(); bad.iloc[-1] = np.nan
    rejected(lambda: n.forecast_curve(Spy(), '2026-11-07', bad, weather, 'test'), 'missing:')
    rejected(lambda: n.hourly_weather(hourly.drop(hours[3]), idx), 'Weather temp missing:')
    rejected(lambda: n.times(['2026-11-06']), 'Declare a timezone')
    rejected(lambda: n.grid(pd.DataFrame({'datetime':['2026-11-06 00:01'], 'demand':[1]}), '5min', n.TZ), 'Off-grid')
    rejected(lambda: n.grid(pd.DataFrame({'datetime':['2026-11-06']*2, 'demand':[1, 2]}), '5min', n.TZ), 'Conflicting')
    gap = n.grid(pd.DataFrame({'datetime':['2026-11-06 00:00','2026-11-06 00:10'], 'demand':[1, 2]}), '5min', n.TZ)
    assert len(gap) == 3 and pd.isna(gap.demand.iloc[1])
    state = {'input_fingerprint':'old', 'results':{'peak':123}}
    n.reset_results(state, 'new'); assert 'results' not in state
    rejected(lambda: n.daily_weather_fields(pd.DataFrame(index=idx[:1]), ['precipitation_sum_mm']), 'precipitation_sum_mm')
    availability = history.to_frame('demand').assign(available_at=history.index.astype(str))
    rejected(lambda: n.available_history(availability, n.required_curve(idx), idx[0]-2*n.STEP, '5min', n.TZ), 'unavailable at issuance')
    encoded = n.daily_weather_fields(pd.DataFrame({'wind_direction_sin':[0.5]}, index=idx[:1]), ['wind_direction_sin_sin'])
    assert np.isclose(encoded.iloc[0,0], np.sin(np.deg2rad(0.5)))
    print('PASS: feature calculations, ordering, 288 slots, hourly mapping, summary formulas, target-day isolation, missing inputs, duplicates, gaps, timezone and stale-result clearing.')
    try:
        m = n.metadata(n.ROOT/'models/NeuralGrid_preprocessing_metadata.json')
        models = {k:n.load_model(n.ROOT/'models'/f'NeuralGrid_{k}.json', k, m) for k in n.MODEL_KEYS}
        print('PASS: all four real JSON models loaded and feature contracts match metadata.')
    except Exception as e:
        print('BLOCKED: actual artifact verification:', e)
        return 2
    p = n.ROOT/'data'/n.FILES['synthetic']
    if p.exists():
        raw = n.grid(n.read_csv(p), '5min', n.TZ)
        w = n.check_weather(raw, idx, n.STEP)
        curve, summ = n.forecast_curve(models['curve_weather_xgb'], '2026-11-07', n.demand(raw.loc[raw.index < idx[0]]), w, 'synthetic verification')
        saved = n.ROOT/'reports/NeuralGrid_synthetic_demo_2026-11-07_curve.csv'
        if saved.exists():
            expected = n.grid(n.read_csv(saved), '5min', n.TZ)
            np.testing.assert_allclose(curve.predicted_demand_mw, expected.predicted_demand_mw, rtol=1e-5, atol=1e-3)
            print('PASS: recomputed synthetic curve matches exported model predictions.')
        print(summ.to_string(index=False))
    else:
        print('SKIP: synthetic CSV absent; add it to data/ for reproducibility verification.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
