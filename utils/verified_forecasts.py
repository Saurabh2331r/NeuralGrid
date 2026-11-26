"""Strict notebook-compatible forecasts and saved demonstrations."""
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
from . import neuralgrid as ng
from . import neuralgrid_ui as ui
ROOT=ng.ROOT

def render(category,dataset,local,read_frame,version,models,meta,model_errors):
    mode=st.radio('Forecast mode',['Synthetic Demo','Historical Backtest','Live Forecast'],index=0 if category=='Next-Day Demand Curve' else 1,horizontal=True,key='mode_'+category)
    demo=mode=='Synthetic Demo';live=mode=='Live Forecast'
    saved=False;saved_hist=False;history_upload=weather_upload=daily_upload=daily_w_upload=None
    issued=vintage=daily_vintage=source='';verified=False;daily_ok=False;units_ok=False
    with st.container(border=True):
        ui.section('Configure your forecast','Choose a source and date. Nothing is predicted until you click the forecast button.')
        a,b=st.columns([1,1.4],gap='large')
        with a:
            if demo:
                st.markdown('#### Synthetic Demo — 7 November 2026')
                date=pd.Timestamp('2026-11-07').date()
                st.caption('Uses the included synthetic dataset. Demand through 6 November only; 7 November weather supplies the forecast inputs.')
                if category=='Next-Day Demand Curve':
                    saved=st.toggle('Use saved demonstration',value=True)
                    st.caption('Turn off to recompute with the trained weather-aware model.')
                tz=ng.TZ;timezone=ng.TZ;units_ok=True
                st.caption('Bundled timestamps: Asia/Kolkata. Units follow the notebook metadata.')
            else:
                if mode=='Historical Backtest' and category=='Next-Day Demand Curve':
                    saved_hist=st.toggle('Use saved held-out predictions',value=True)
                if saved_hist:
                    try:
                        test=read_frame(local('reports','NeuralGrid_real_test_curve_predictions.csv'),'5min',ng.TZ).dropna()
                        counts=test.groupby(test.index.normalize()).size();dates=[x.date() for x in counts[counts==288].index]
                        if not dates:raise ValueError('No complete saved test days were found.')
                    except Exception as e:
                        st.warning(str(e));dates=[pd.Timestamp('2024-12-11').date()]
                    date=st.selectbox('Complete test day',dates,index=len(dates)-1)
                    st.caption('Four complete common test days are available. These are observed-weather backtests.')
                else:
                    default=(pd.Timestamp.now(tz=ng.TZ)+ng.DAY).date() if live else pd.Timestamp(meta['split_dates']['peak' if category=='Separate Daily Forecasts' else 'curve']['test'][1] if meta else '2024-12-11').date()
                    date=st.date_input('Target date (IST)',default,key='date_'+mode+category)
                if live:
                    timezone=st.selectbox('Timezone for naive uploaded timestamps',['Declare timezone',ng.TZ,'UTC'])
                    tz=None if timezone=='Declare timezone' else timezone
                else:
                    timezone=st.selectbox('Dataset timezone',[ng.TZ,'UTC'])
                    tz=timezone
        with b:
            if category=='Next-Day Demand Curve':
                st.markdown('#### 288 points. One complete day.')
                st.write('A five-minute curve from 00:00 to 23:55 IST, with peak demand, peak time, daily energy and load factor.')
                st.caption('Weather-aware XGBoost · demand lags of 1, 2, 7 and 14 days · pre-midnight rolling statistics')
            else:
                st.markdown('#### Two independently trained daily models')
                st.write('Predict daily peak demand in MW and total energy in MU. These estimates are separate from the curve-derived summary.')
                st.caption('Requires 14 consecutive days of actual daily history and all weather fields used during training.')
    if not saved and not saved_hist and (not demo or category=='Separate Daily Forecasts'):
        with st.expander('Input data & weather',expanded=live or demo):
            a,b=st.columns(2,gap='large')
            if category=='Next-Day Demand Curve':
                with a:history_upload=st.file_uploader('Five-minute actual demand CSV',type='csv',key='history')
                with b:weather_upload=st.file_uploader('Hourly forecast weather CSV',type='csv',key='weather_curve')
                st.caption('Demand: datetime,demand_mw. Hourly weather: datetime,temp,dwpt,rhum,wdir,wspd,pres. Live demand also needs available_at.')
                units_ok=st.checkbox('Inputs use MW, °C, °C, %, degrees, km/h and hPa',value=not live and not history_upload and not weather_upload)
                if not live:st.caption('Without uploads, the original historical demand and observed weather are used.')
            else:
                with a:daily_upload=st.file_uploader('Daily actual target history CSV',type='csv',key='daily_history')
                with b:daily_w_upload=st.file_uploader('Daily weather CSV',type='csv',key='daily_weather')
                weather_upload=st.file_uploader('Optional hourly weather for verified daily aggregates',type='csv',key='weather_daily')
                st.caption('Targets: date,peak_demand_met_mw,energy_met_mu. Live history additionally needs available_at. Daily weather requires rain, cloud and radiation; these cannot be recovered from the six hourly variables.')
                daily_ok=st.checkbox('Daily weather follows the documented units and notebook transformations',value=not live and not demo and not daily_w_upload and not weather_upload)
                if meta:
                    with st.expander('Required daily weather fields'):st.code(', '.join(meta['daily_weather_fields']))
                if not live and not demo:st.caption('Without uploads, the included integrated daily dataset and verified historical weather are used.')
    if live:
        with st.expander('Issuance & actual-data verification',expanded=True):
            st.info('The curve needs yesterday through 23:55; daily models need yesterday’s completed totals. Inputs must already be available at issuance. The app reports timing incompatibilities instead of filling missing actuals.')
            a,b=st.columns(2)
            issued=a.text_input('Forecast issued at',placeholder='ISO timestamp, including +05:30')
            vintage=b.text_input('Hourly weather forecast issued at',placeholder='ISO timestamp, including +05:30')
            if category=='Separate Daily Forecasts':daily_vintage=st.text_input('Daily weather forecast issued at')
            source=st.text_input('Verified actual-demand provider / reference')
            verified=st.checkbox('I verified that demand is actual and the availability and weather issuance times are genuine')
    uploads=[u.getvalue() if u else None for u in [history_upload,weather_upload,daily_upload,daily_w_upload]]
    signatures=[version(p) for folder in ['data','models','reports'] for p in sorted((ROOT/folder).glob('*')) if p.is_file()]
    fp=ng.fingerprint([category,mode,date,timezone,saved,saved_hist,units_ok,daily_ok,issued,vintage,daily_vintage,source,verified,*uploads,signatures])
    ng.reset_results(st.session_state,fp)
    label='Load saved forecast' if saved or saved_hist else 'Generate demand curve' if category=='Next-Day Demand Curve' else 'Generate daily forecasts'
    if st.button(label,type='primary',width='stretch'):
        results={}
        def need_model(key):
            if key not in models:
                raise ValueError(model_errors.get(key, model_errors.get('metadata', 'Model unavailable.')))
            return models[key]
        def issue_check(weather_time):
            if not verified or not source.strip():
                raise ValueError('Supply the verified actual-demand source and confirm provenance.')
            if date < pd.Timestamp.now(tz=ng.TZ).date():
                raise ValueError('Use Historical Backtest for a past IST target date.')
            return ng.live_times(date, issued, weather_time, tz)
        if category == "Next-Day Demand Curve":
            try:
                if saved_hist:
                    all_test = read_frame(local('reports', 'NeuralGrid_real_test_curve_predictions.csv'), '5min', ng.TZ)
                    selected = all_test.reindex(ng.slots(date))
                    if selected[['actual','weather_xgb']].isna().any().any():
                        raise ValueError('Choose a complete saved test day.')
                    c = selected[['weather_xgb','actual']].rename(columns={'weather_xgb':'predicted_demand_mw','actual':'actual_demand_mw'})
                    s = ng.summary(c, 'saved observed-weather backtest')
                    results['curve'] = (c, s)
                elif saved:
                    c = read_frame(local('reports', 'NeuralGrid_synthetic_demo_2026-11-07_curve.csv'), '5min', tz)
                    if not c.index.equals(ng.slots('2026-11-07')):
                        raise ValueError('Saved demo must cover exactly 7 November 2026.')
                    s = ng.summary(c, 'saved demonstration — synthetic')
                    exported = ng.read_csv(local('reports', 'NeuralGrid_synthetic_demo_2026-11-07_summary.csv'))
                    for field in ['peak_mw', 'energy_mu', 'load_factor_percent']:
                        if len(exported) != 1 or not np.isclose(float(exported[field].iloc[0]), float(s[field].iloc[0]), equal_nan=True):
                            raise ValueError(f'Saved summary mismatch: {field}')
                    results['curve'] = (c, s)
                else:
                    model = need_model('curve_weather_xgb')
                    if not units_ok:
                        raise ValueError('Confirm documented curve units before forecasting.')
                    idx = ng.slots(date)
                    if demo:
                        # Parse weather first; exclude target-day rows when reading demand.
                        blob = local('data', ng.FILES['synthetic'])
                        import io
                        raw_w = pd.read_csv(io.BytesIO(blob), usecols=lambda c: ng.normal(c) in {'datetime', 'timestamp', 'date', 'time', *ng.WX})
                        raw_w.columns = [ng.normal(c) for c in raw_w]
                        stamps = ng.times(raw_w[ng.stamp_column(raw_w)], tz)
                        skip = set(np.flatnonzero(stamps >= idx[0])+1)
                        hist_raw = pd.read_csv(io.BytesIO(blob), skiprows=skip, usecols=lambda c: ng.normal(c) in {'datetime', 'timestamp', 'date', 'time', 'power_demand', 'demand_mw', 'demand'})
                        hist_raw.columns = [ng.normal(c) for c in hist_raw]
                        h = ng.grid(hist_raw, '5min', tz)
                        w = ng.check_weather(ng.grid(raw_w, '5min', tz), idx, ng.STEP)
                    else:
                        h = read_frame(uploads[0] or local('data', ng.FILES['curve']), '5min', tz)
                        if live:
                            if not uploads[0] or not uploads[1]:
                                raise ValueError('Live mode requires uploaded actual demand and forecast hourly weather.')
                            issue = issue_check(vintage)
                            h = ng.available_history(h, ng.required_curve(idx), issue, '5min', tz)
                        if uploads[1]:
                            w = ng.hourly_weather(read_frame(uploads[1], 'h', tz), idx)
                        else:
                            w = ng.check_weather(h, idx, ng.STEP)
                        if not live:
                            lo, hi = meta['split_dates']['curve']['test']
                            if not pd.Timestamp(lo).date() <= date <= pd.Timestamp(hi).date():
                                raise ValueError(f'Historical backtest target must be in held-out interval {lo} through {hi}.')
                    c, s = ng.forecast_curve(model, date, ng.demand(h), w, mode)
                    if not live:
                        actual_frame = read_frame(blob, '5min', tz) if demo else h
                        c['synthetic_actual_demand_mw' if demo else 'actual_demand_mw'] = ng.demand(actual_frame).reindex(idx)
                    results['curve'] = (c, s)
            except Exception as e:
                results['curve_error'] = str(e)
        else:
            # Fail independently: incomplete daily inputs never discard a valid curve.
            for task, (target, unit) in ng.TARGETS.items():
                try:
                    model = need_model(f'daily_{task}_weather_xgb')
                    if not daily_ok:
                        raise ValueError('Confirm daily weather units and transformations.')
                    if demo and (not uploads[2] or not uploads[3]):
                        raise ValueError('Separate synthetic daily forecasts require explicit synthetic daily history and weather CSVs; real history is not substituted.')
                    if live and not uploads[2]:
                        raise ValueError('Upload verified recent daily actual targets, including available_at.')
                    h = read_frame(uploads[2] or local('data', ng.FILES['daily']), 'D', tz)
                    if target not in h:
                        raise ValueError(f'Missing daily target history column: {target}')
                    idx = ng.slots(date)
                    if live:
                        issue = issue_check(daily_vintage if uploads[3] else vintage)
                        if uploads[3] and uploads[1]:
                            issue_check(vintage)
                        required = pd.date_range(idx[0]-14*ng.DAY, periods=14, freq='D')
                        h = ng.available_history(h, required, issue, '1D', tz)
                    if uploads[3]:
                        w = read_frame(uploads[3], 'D', tz)
                        if uploads[1]:
                            base = ng.aggregate_hourly(read_frame(uploads[1], 'h', tz), idx)
                            w = w.combine_first(base)
                    elif uploads[1]:
                        w = ng.aggregate_hourly(read_frame(uploads[1], 'h', tz), idx)
                    elif not live and not demo:
                        w = ng.supplement_weather(h, dataset('weather', tz), ng.read_csv(local('data', 'DelhiGridAI_Data_Dictionary.csv')))
                    else:
                        raise ValueError('Supply daily forecast weather or hourly weather plus the required missing daily fields.')
                    if not live and not demo:
                        lo, hi = meta['split_dates'][task]['test']
                        if not pd.Timestamp(lo).date() <= date <= pd.Timestamp(hi).date():
                            raise ValueError(f'{task} held-out interval: {lo} through {hi}.')
                    results[task] = ng.forecast_daily(model, task, date, pd.to_numeric(h[target], errors='coerce'), w, meta['daily_weather_fields'])
                except Exception as e:
                    results[task+'_error'] = str(e)
        st.session_state['results']=results
    results=st.session_state.get('results',{})
    if not results:
        st.markdown('<div class="ng-empty"><div style="font-size:28px;color:#f5a524">ϟ</div><b>Your forecast starts here</b><p>Confirm the inputs above and click the forecast button. Results and downloads will appear in this space.</p></div>',unsafe_allow_html=True)
    elif category=='Next-Day Demand Curve':
        if 'curve' in results:
            st.caption('SAVED SYNTHETIC DEMONSTRATION' if saved else 'SAVED OBSERVED-WEATHER BACKTEST' if saved_hist else mode.upper())
            ui.curve_result(*results['curve'])
        else:
            st.error('Forecast needs attention')
            st.write(results.get('curve_error','No forecast was produced.'))
    else:
        ui.section('Separate Daily Forecasts','Independent estimates — these are not calculated from the five-minute curve.')
        for col,(task,label,unit) in zip(st.columns(2),[('peak','Peak Demand','MW'),('energy','Total Energy','MU')]):
            with col:
                if task in results:ui.kpi('Separate Daily Model — '+label,f'{results[task]:,.3f}',unit,f'{date} · {mode}',ui.AMBER if task=='peak' else ui.GREEN)
                else:st.warning(task.title()+': '+results.get(task+'_error','Not run'))
        values=[{'date':str(date),'task':task,'prediction':results[task],'unit':unit,'mode':mode} for task,unit in [('peak','MW'),('energy','MU')] if task in results]
        if values:st.download_button('↓ Download daily forecasts',pd.DataFrame(values).to_csv(index=False),'NeuralGrid_daily_forecasts.csv','text/csv')
