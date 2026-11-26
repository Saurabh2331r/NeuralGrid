"""Compatibility interface for the original dashboard, using saved NeuralGrid JSONs.
No training occurs. Future missing demand is an explicit recursive scenario.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import streamlit as st
from . import neuralgrid as ng, planning as plan
WEATHER_COLUMNS = plan.RAW_WEATHER


def signature(path):
    p=Path(path)
    return (str(p),p.stat().st_mtime_ns,p.stat().st_size)


@st.cache_resource(show_spinner=False)
def model_cached(key,model_signature,meta_signature):
    meta=ng.metadata(Path(meta_signature[0]))
    return ng.load_model(Path(model_signature[0]),key,meta)


@st.cache_data(show_spinner=False)
def data_cached(file_signature):
    return ng.grid(ng.read_csv(file_signature[0]),'D',ng.TZ)


def forecast_daily(start,days,weather_overrides=None,future_weather_df=None):
    meta_path=ng.ROOT/'models/NeuralGrid_preprocessing_metadata.json'
    meta=ng.metadata(meta_path)
    daily=data_cached(signature(ng.ROOT/'data'/ng.FILES['daily']))
    weather=data_cached(signature(ng.ROOT/'data'/ng.FILES['weather']))
    overrides=None
    if weather_overrides is not None:
        overrides={c:weather_overrides[c] for c in plan.MANUAL if c in weather_overrides}
        overrides['wind_direction_mean_deg']=float(np.degrees(np.arctan2(weather_overrides['wind_direction_sin'],weather_overrides['wind_direction_cos']))%360)
    uploaded=None
    if future_weather_df is not None:
        uploaded=ng.grid(future_weather_df,'D',ng.TZ)
    outputs={};errors={};latest={}
    for task in ['peak','energy']:
        try:
            key=f'daily_{task}_weather_xgb'
            model=model_cached(key,signature(ng.ROOT/'models'/f'NeuralGrid_{key}.json'),signature(meta_path))
            f,audit=plan.daily_scenario(model,task,start,days,daily,weather,meta['daily_weather_fields'],overrides,uploaded)
            outputs[task]=(f,audit);latest[task]=audit.latest_actual.iloc[0]
        except Exception as e:errors[task]=str(e)
    if errors:
        # Preserve independently obtained values for diagnostic inspection without presenting partial cards as complete.
        message='; '.join(f'{k}: {v}' for k,v in errors.items())
        raise ValueError(message)
    result=pd.DataFrame({'date':outputs['peak'][0].index.tz_localize(None),
        'predicted_peak_demand_mw':outputs['peak'][0].prediction.to_numpy(),
        'predicted_daily_energy_mu':outputs['energy'][0].prediction.to_numpy(),
        'weather_source':outputs['peak'][0].weather_source.to_numpy(),
        'forecast_stage':'requested',
        'recursive':(outputs['peak'][0].recursive | outputs['energy'][0].recursive).to_numpy(),
        'estimated_peak_history_days':outputs['peak'][0].estimated_history_days.to_numpy(),
        'estimated_energy_history_days':outputs['energy'][0].estimated_history_days.to_numpy(),
        'peak_bridge_days':len(outputs['peak'][1])-days,
        'energy_bridge_days':len(outputs['energy'][1])-days,
        'latest_actual_peak':str(latest['peak'].date()),'latest_actual_energy':str(latest['energy'].date())})
    return result,min(latest.values()).tz_localize(None)
