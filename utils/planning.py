"""Explicit scenario planning on top of the unchanged notebook inference engine.

Recursive estimates are never promoted to actual observations or test labels.
These scenarios are additional, unbacktested applications of the saved models.
"""
import numpy as np
import pandas as pd
from . import neuralgrid as ng

RAW_WEATHER = ['temp_mean_c','temp_min_c','temp_max_c','temp_range_c','dew_point_mean_c',
    'relative_humidity_mean_pct','relative_humidity_min_pct','relative_humidity_max_pct',
    'wind_speed_mean_kmh','wind_speed_max_kmh','surface_pressure_mean_hpa',
    'wind_direction_mean_deg','wind_direction_sin','wind_direction_cos',
    'precipitation_sum_mm','cloud_cover_mean_pct','shortwave_radiation_sum_wh_m2']
FACTORS = {'temp_mean_c':'Temperature (°C)','dew_point_mean_c':'Dew point (°C)',
    'relative_humidity_mean_pct':'Humidity (%)','wind_speed_mean_kmh':'Wind speed (km/h)',
    'surface_pressure_mean_hpa':'Pressure (hPa)','precipitation_sum_mm':'Rainfall (mm/day)',
    'cloud_cover_mean_pct':'Cloud cover (%)','shortwave_radiation_sum_wh_m2':'Solar radiation (Wh/m²/day)'}
MANUAL = ['temp_mean_c','dew_point_mean_c','relative_humidity_mean_pct','wind_speed_mean_kmh',
          'wind_direction_mean_deg','surface_pressure_mean_hpa','precipitation_sum_mm',
          'cloud_cover_mean_pct','shortwave_radiation_sum_wh_m2']


def day(value):
    return ng.slots(value)[0]


def monthly_baseline(weather, date, cutoff):
    """Use observed weather strictly before the scenario start/issuance cutoff."""
    w=ng.numeric(weather.reindex(columns=RAW_WEATHER))
    w=w.loc[w.index < day(cutoff)]
    if w.empty:raise ValueError('No historical weather before the scenario cutoff.')
    month=w.loc[w.index.month==pd.Timestamp(date).month]
    if month.empty:raise ValueError(f'No historical weather for month {pd.Timestamp(date).month}. Upload date-wise weather.')
    result=month.mean()
    if result.isna().any():raise ValueError('Climatology fields unavailable: '+', '.join(result.index[result.isna()]))
    # Preserve mean sine/cosine statistics; direction itself uses their circular mean.
    result['wind_direction_mean_deg']=np.degrees(np.arctan2(result.wind_direction_sin,result.wind_direction_cos))%360
    return result


def manual_weather(base, values):
    w=base.copy()
    delta=float(values['temp_mean_c'])-w.temp_mean_c
    w['temp_min_c']+=delta;w['temp_max_c']+=delta
    for c in MANUAL:w[c]=float(values[c])
    w['temp_range_c']=w.temp_max_c-w.temp_min_c
    hdelta=float(values['relative_humidity_mean_pct'])-base.relative_humidity_mean_pct
    w['relative_humidity_min_pct']=np.clip(base.relative_humidity_min_pct+hdelta,0,100)
    w['relative_humidity_max_pct']=np.clip(base.relative_humidity_max_pct+hdelta,0,100)
    w['wind_speed_max_kmh']=max(w.wind_speed_mean_kmh,base.wind_speed_max_kmh+values['wind_speed_mean_kmh']-base.wind_speed_mean_kmh)
    a=np.deg2rad(w.wind_direction_mean_deg)
    w['wind_direction_sin']=np.sin(a);w['wind_direction_cos']=np.cos(a)
    validate_daily(w.to_frame().T)
    return w


def validate_daily(w):
    bounds={'temp_mean_c':(-20,65),'temp_min_c':(-40,65),'temp_max_c':(-20,70),
        'dew_point_mean_c':(-60,60),'surface_pressure_mean_hpa':(800,1150),
        'wind_direction_mean_deg':(0,360),'cloud_cover_mean_pct':(0,100),
        'relative_humidity_mean_pct':(0,100),'relative_humidity_min_pct':(0,100),'relative_humidity_max_pct':(0,100),
        'wind_speed_mean_kmh':(0,250),'wind_speed_max_kmh':(0,300),'precipitation_sum_mm':(0,1000),
        'shortwave_radiation_sum_wh_m2':(0,20000)}
    for c,(lo,hi) in bounds.items():
        if c in w and (~pd.to_numeric(w[c],errors='coerce').between(lo,hi)).any():
            raise ValueError(f'{c}: values must be finite and between {lo} and {hi} in documented units.')
    for low,mid,high in [('temp_min_c','temp_mean_c','temp_max_c'),('relative_humidity_min_pct','relative_humidity_mean_pct','relative_humidity_max_pct')]:
        if all(c in w for c in [low,mid,high]) and ((w[low]>w[mid])|(w[mid]>w[high])).any():
            raise ValueError(f'Weather must satisfy {low} <= {mid} <= {high}.')


def daily_scenario(model, task, start, days, daily, weather, fields, overrides=None, uploaded=None):
    start=day(start);end=start+(int(days)-1)*ng.DAY
    if not 1<=int(days)<=365:raise ValueError('Choose a horizon from 1 to 365 days.')
    target=ng.TARGETS[task][0]
    if target not in daily:raise ValueError(f'Missing {target} in daily history.')
    history=pd.to_numeric(daily[target],errors='coerce').where(lambda x:x>0)
    history=history.loc[history.index<start]
    latest=history.last_valid_index()
    if latest is None:raise ValueError(f'No actual {task} before {start.date()}.')
    seed=pd.date_range(latest-13*ng.DAY,latest,freq='D')
    ng.require(history.reindex(seed),f'Initial 14 actual days for {task}',ng.DAY)
    if (end-latest).days>1095:raise ValueError('Scenario exceeds 1,095 recursive days from latest actual. Supply newer history.')
    all_days=pd.date_range(latest+ng.DAY,end,freq='D')
    history=history.reindex(pd.date_range(history.index.min(),end,freq='D'))
    observed=set(history.dropna().index)
    # No post-cutoff actual weather enters a prospective scenario.
    wx_cutoff=min(start,pd.Timestamp.now(tz=ng.TZ).normalize()+ng.DAY)
    baselines={month:monthly_baseline(weather,t,wx_cutoff) for month,t in {t.month:t for t in all_days}.items()}
    if uploaded is not None:
        if uploaded.index.duplicated().any():raise ValueError('Duplicate daily forecast weather timestamps.')
        requested=pd.date_range(start,end,freq='D')
        # Explicitly supplied weather must cover all requested days, never silently replaced.
        ready=ng.daily_weather_fields(uploaded.reindex(requested),fields)
        for c in fields:ng.require(ready[c],f'Uploaded daily weather {c}',ng.DAY)
        validate_daily(uploaded.reindex(requested))
    rows=[]
    for t in all_days:
        raw=baselines[t.month].copy();source='monthly_climatology_scenario'
        if t>=start:
            if uploaded is not None:
                raw=uploaded.loc[t].copy();source='uploaded_weather_scenario'
            if overrides is not None:
                if uploaded is not None and not set(RAW_WEATHER).issubset(raw.index):
                    raise ValueError('Manual overrides need raw daily weather fields; upload raw fields or switch manual overrides off.')
                raw=manual_weather(raw,overrides);source='manual_weather_scenario'
        raw_frame=raw.to_frame().T.set_axis(pd.DatetimeIndex([t]))
        y=ng.forecast_daily(model,task,t,history,raw_frame,fields)
        lag_window=pd.date_range(t-14*ng.DAY,t-ng.DAY,freq='D')
        estimated=sum(x not in observed for x in lag_window)
        history.loc[t]=y
        rows.append({'date':t,'prediction':y,'unit':ng.TARGETS[task][1],
            'forecast_stage':'requested' if t>=start else 'bridge_estimate',
            'weather_source':source,'estimated_history_days':estimated,
            'latest_actual':latest,'recursive':estimated>0})
    audit=pd.DataFrame(rows).set_index('date')
    return audit.loc[start:end].copy(),audit


def load_calendar(path, custom=()):
    if not path.exists():raise ValueError('Missing data/festival_calendar.csv.')
    f=pd.read_csv(path)
    if not {'date','festival'}.issubset(f):raise ValueError('Calendar needs date and festival columns.')
    if 'category' not in f:f['category']='Custom'
    if custom:f=pd.concat([f,pd.DataFrame(custom,columns=['date','festival']).assign(category='Custom')],ignore_index=True)
    f['date']=ng.times(f.date,ng.TZ).normalize()
    f['festival']=f.festival.astype(str).str.strip()
    if f.festival.eq('').any():raise ValueError('Festival names cannot be blank.')
    return f.drop_duplicates(['date','festival']).sort_values('date').reset_index(drop=True)


def festival_impacts(daily,calendar,cutoff=None):
    series=ng.numeric(daily[[v[0] for v in ng.TARGETS.values()]])
    if cutoff is not None:series=series.loc[series.index<day(cutoff)]
    blocked={t+offset*ng.DAY for t in calendar.date for offset in (-1,0,1)}
    rows=[]
    for event in calendar.itertuples():
        t=event.date
        if t not in series.index:continue
        row={'date':t,'festival':event.festival,'year':t.year}
        for task,(col,unit) in ng.TARGETS.items():
            value=series.at[t,col]
            valid=series[col].dropna()
            surrounding=valid.loc[t-10*ng.DAY:t+10*ng.DAY]
            surrounding=surrounding.loc[~surrounding.index.isin(blocked)]
            same=surrounding.loc[(surrounding.index.dayofweek>=5)==(t.dayofweek>=5)]
            base=same if len(same)>=4 else surrounding
            median=base.median() if len(base)>=4 else np.nan
            effect=(value/median-1)*100 if pd.notna(value) and pd.notna(median) and median>0 else np.nan
            row[f'actual_{task}']=value;row[f'baseline_{task}']=median;row[f'{task}_effect_pct']=effect
            row[f'{task}_baseline_n']=len(base);row[f'{task}_baseline_method']='same day type' if len(same)>=4 else 'all non-festival days'
        if any(pd.notna(row[f'{t}_effect_pct']) for t in ['peak','energy']):rows.append(row)
    return pd.DataFrame(rows,columns=['date','festival','year','actual_peak','baseline_peak','peak_effect_pct','peak_baseline_n','peak_baseline_method','actual_energy','baseline_energy','energy_effect_pct','energy_baseline_n','energy_baseline_method'])


def impact_summary(impact):
    return impact.groupby('festival',as_index=False).agg(peak_effect_pct=('peak_effect_pct','mean'),energy_effect_pct=('energy_effect_pct','mean'),peak_occurrences=('peak_effect_pct','count'),energy_occurrences=('energy_effect_pct','count'))


def curve_scenario(model,start,days,history,weather_history,hourly=None,manual=None):
    """Calendar-day model, recursively reused only for labelled multi-day scenarios."""
    start=day(start)
    if int(days) not in (1,7):raise ValueError('Curve scenarios support one or seven calendar days.')
    hist=ng.demand(history).loc[lambda s:s.index<start]
    ng.require(hist.reindex(ng.required_curve(ng.slots(start))),'Actual demand before first scenario day',ng.STEP)
    past=weather_history.loc[weather_history.index<start]
    if hourly is not None:
        expected=pd.date_range(start,periods=int(days)*24,freq='h')
        ng.check_weather(hourly,expected,pd.Timedelta(hours=1))
    frames=[]
    for t in pd.date_range(start,periods=int(days),freq='D'):
        idx=ng.slots(t)
        if hourly is not None:w=ng.hourly_weather(hourly,idx);source='uploaded_weather_scenario'
        elif manual is not None:
            w=ng.check_weather(pd.DataFrame([manual]*288,index=idx),idx,ng.STEP);source='manual_weather_scenario'
        else:
            month=ng.numeric(past.loc[past.index.month==t.month,ng.WX])
            if month.empty:raise ValueError('No historical weather for scenario month; supply hourly weather or manual values.')
            mean=month.mean();a=np.deg2rad(month.wdir);mean['wdir']=np.degrees(np.arctan2(np.sin(a).mean(),np.cos(a).mean()))%360
            w=ng.check_weather(pd.DataFrame([mean]*288,index=idx),idx,ng.STEP);source='monthly_climatology_scenario'
        curve,_=ng.forecast_curve(model,t,hist,w,source)
        curve['weather_source']=source;curve['recursive']=t>start
        frames.append(curve)
        hist=pd.concat([hist,curve.predicted_demand_mw.rename('demand')])
    return pd.concat(frames)
