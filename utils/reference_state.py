"""Small state and data helpers for the reference dashboard."""
import pandas as pd
import streamlit as st
from . import neuralgrid as ng


def latest_actual_date(frame):
    dates=[]
    for c in ['peak_demand_met_mw','energy_met_mu']:
        valid=frame.loc[pd.to_numeric(frame[c],errors='coerce').gt(0),'date']
        if len(valid):dates.append(valid.max())
    if not dates:raise ValueError('No nonmissing actual daily demand targets in the integrated dataset.')
    return pd.Timestamp(min(dates))


def invalidate(scope,parts):
    files=[(str(p),p.stat().st_mtime_ns,p.stat().st_size) for folder in ['data','models'] for p in sorted((ng.ROOT/folder).glob('*')) if p.is_file()]
    fp=ng.fingerprint([parts,files])
    if st.session_state.get('_reference_'+scope)!=fp:
        for key in {'daily':['daily_forecast_result'],'curve':['curve_forecast_result'],'festival':['festival_forecast']}[scope]:st.session_state.pop(key,None)
        st.session_state['_reference_'+scope]=fp
