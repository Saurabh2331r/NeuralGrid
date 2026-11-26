"""Run with python -m utils.verify_restored from the project root."""
import numpy as np
import pandas as pd
from . import neuralgrid as n, planning as p


def main():
    meta=n.metadata(n.ROOT/'models/NeuralGrid_preprocessing_metadata.json')
    models={k:n.load_model(n.ROOT/'models'/f'NeuralGrid_{k}.json',k,meta) for k in n.MODEL_KEYS}
    def dataset(key):return n.grid(n.read_csv(n.ROOT/'data'/n.FILES[key]),'5min' if key=='synthetic' else 'D',n.TZ)
    daily=dataset('daily');weather=dataset('weather');copy=daily.copy(deep=True)
    base=p.monthly_baseline(weather,'2026-11-07','2026-11-07')
    values=base[p.MANUAL].to_dict();values['temp_mean_c']=35.;values['wind_direction_mean_deg']=0.
    manual=p.manual_weather(base,values)
    assert manual.temp_mean_c==35 and manual.wind_direction_sin==0 and manual.wind_direction_cos==1
    for task in ['peak','energy']:
        for days in [1,7,30,365]:
            f,a=p.daily_scenario(models[f'daily_{task}_weather_xgb'],task,'2026-11-07',days,daily,weather,meta['daily_weather_fields'])
            assert len(f)==days and np.isfinite(f.prediction).all()
            assert (a.loc[a.index<p.day('2026-11-07'),'forecast_stage']=='bridge_estimate').all()
            assert (f.latest_actual<p.day('2026-11-07')).all()
            print('PASS:',task,days,'days; bridge dates',len(a)-days,flush=True)
        f,a=p.daily_scenario(models[f'daily_{task}_weather_xgb'],task,'2026-11-07',1,daily,weather,meta['daily_weather_fields'],values)
        assert f.weather_source.iloc[0]=='manual_weather_scenario'
    pd.testing.assert_frame_equal(copy,daily)
    try:p.daily_scenario(models['daily_peak_weather_xgb'],'peak','2026-11-07',1,daily,weather,meta['daily_weather_fields'],uploaded=pd.DataFrame(index=[p.day('2026-11-07')]))
    except ValueError:pass
    else:raise AssertionError('Missing daily weather was accepted')
    syn=dataset('synthetic')
    # Target-day isolation is separately verified by verify_neuralgrid with the actual schema.
    for days in [1,7]:
        curve=p.curve_scenario(models['curve_weather_xgb'],'2026-11-07',days,syn,syn,manual={'temp':25.,'dwpt':15.,'rhum':60.,'wdir':180.,'wspd':8.,'pres':1008.})
        assert len(curve)==288*days and len(curve.resample('h').mean(numeric_only=True))==24*days
        for _,group in curve.groupby(curve.index.normalize()):n.summary(group,'verification')
        print('PASS: curve scenario',days,'days',flush=True)
    calendar=p.load_calendar(n.ROOT/'data/festival_calendar.csv')
    effects=p.festival_impacts(daily,calendar);summary=p.impact_summary(effects)
    assert not effects.empty and not summary.empty
    for t in ['peak','energy']:
        good=effects.dropna(subset=[t+'_effect_pct'])
        assert (good[t+'_baseline_n']>=4).all()
        np.testing.assert_allclose(good[t+'_effect_pct'],(good['actual_'+t]/good['baseline_'+t]-1)*100)
    print('PASS: manual transformations, independent daily inputs, unchanged actual history, festival effects and sample counts',flush=True)

if __name__=='__main__':main()
