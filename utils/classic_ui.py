"""Reference dashboard presentation and restored planning pages."""
from html import escape
import calendar as cal
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from . import neuralgrid as ng
from . import planning as plan
from .neuralgrid_ui import CSS
AMBER='#F5A524'
ORANGE='#FF7A1A'
SKY='#38BDF8'
GREEN='#34D399'
YELLOW='#FBBF24'
RED='#F87171'
VIOLET='#A78BFA'
GRID='#1A212C'
def section(title: str, sub: str = ""):

    st.markdown(
        f"<div class='dg-section'><div class='dg-section-bar'></div>"
        f"<div class='dg-section-title'>{title}</div>"
        f"<div class='dg-section-sub'>{sub}</div></div>",
        unsafe_allow_html=True,
    )

def kpi_card(label, value, unit="", sub="", accent=AMBER, icon="⚡"):
    label,value,unit,sub = [escape(str(x)) for x in (label,value,unit,sub)]

    st.markdown(
        f'<div class="dg-kpi" style="--accent:{accent}">'
        f'<div class="dg-kpi-top">'
        f'<div class="dg-kpi-label">{label}</div>'
        f'<div class="dg-kpi-icon">{icon}</div>'
        f'</div>'
        f'<div class="dg-kpi-value">{value}'
        f'<span class="dg-kpi-unit">{unit}</span></div>'
        f'<div class="dg-kpi-sub">{sub}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

def style_fig(fig, title=None, height=360):

    fig.update_layout(
        template="plotly_dark",
        title=dict(
            text=title,
            font=dict(size=14, color="#E2E8F0"),
            x=0.01,
        ) if title else None,
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,19,25,.9)",
        font=dict(
            family="Inter, sans-serif",
            color="#AEB9C9",
            size=12,
        ),
        hovermode="x unified",
        hoverlabel=dict(
            bgcolor="#141A22",
            bordercolor="#2A3342",
            font=dict(color="#F1F5F9"),
        ),
        legend=dict(
            orientation="h",
            y=1.13,
            x=1,
            xanchor="right",
            bgcolor="rgba(0,0,0,0)",
        ),
        margin=dict(l=10, r=10, t=56, b=10),
    )

    fig.update_xaxes(
        gridcolor=GRID,
        zeroline=False,
        showline=False,
        title=None,
    )

    fig.update_yaxes(
        gridcolor=GRID,
        zeroline=False,
        showline=False,
    )

    return fig

def make_demand_chart(
    actual_df,
    forecast_df,
    actual_column,
    forecast_column,
    title,
    y_label,
    history_days=60,
):

    fig = go.Figure()

    forecast = forecast_df[["date", forecast_column]].dropna()

    if (
        actual_df is not None
        and not actual_df.empty
        and actual_column in actual_df.columns
    ):
        actual = (
            actual_df[["date", actual_column]]
            .dropna()
            .tail(history_days)
        )

        fig.add_trace(
            go.Scatter(
                x=actual["date"],
                y=actual[actual_column],
                name="Actual",
                mode="lines",
                line=dict(color=SKY, width=2),
            )
        )

        if not actual.empty and not forecast.empty:

            last_actual = actual.iloc[-1]

            fig.add_trace(
                go.Scatter(
                    x=[
                        last_actual["date"],
                        forecast["date"].iloc[0],
                    ],
                    y=[
                        last_actual[actual_column],
                        forecast[forecast_column].iloc[0],
                    ],
                    mode="lines",
                    showlegend=False,
                    hoverinfo="skip",
                    line=dict(
                        color="#475569",
                        width=1.5,
                        dash="dot",
                    ),
                )
            )

    if len(forecast) > 1:

        fig.add_shape(
            type="rect",
            xref="x",
            yref="paper",
            x0=forecast["date"].iloc[0],
            x1=forecast["date"].iloc[-1],
            y0=0,
            y1=1,
            fillcolor="rgba(245,165,36,.07)",
            line=dict(width=0),
            layer="below",
        )

    fig.add_trace(
        go.Scatter(
            x=forecast["date"],
            y=forecast[forecast_column],
            name="Forecast",
            mode="lines+markers" if len(forecast) > 1 else "markers",
            line=dict(color=AMBER, width=2.6),
            marker=dict(
                size=14 if len(forecast) == 1 else 6,
                color=AMBER,
                line=dict(
                    color="rgba(245,165,36,.35)",
                    width=7 if len(forecast) == 1 else 0,
                ),
            ),
        )
    )

    if not forecast.empty:

        fig.add_shape(
            type="line",
            x0=forecast["date"].iloc[0],
            x1=forecast["date"].iloc[0],
            y0=0,
            y1=1,
            yref="paper",
            line=dict(
                color="#475569",
                width=1,
                dash="dot",
            ),
        )

    style_fig(fig, title)

    fig.update_yaxes(title_text=y_label)

    return fig

def festival_window_chart(result, fest_date, festival, column, title, y_label):

    fig = go.Figure()

    data = result[["date", column]].dropna()

    fig.add_trace(
        go.Scatter(
            x=data["date"],
            y=data[column],
            name="Model forecast",
            mode="lines+markers",
            line=dict(color=AMBER, width=2.6),
            marker=dict(size=7, color=AMBER),
        )
    )

    hit = data[data["date"] == fest_date]

    if not hit.empty:

        fig.add_trace(
            go.Scatter(
                x=hit["date"],
                y=hit[column],
                name=festival,
                mode="markers",
                marker=dict(
                    size=16,
                    color=ORANGE,
                    line=dict(color="rgba(255,122,26,.35)", width=8),
                ),
            )
        )

        fig.add_shape(
            type="line",
            x0=fest_date,
            x1=fest_date,
            y0=0,
            y1=1,
            yref="paper",
            line=dict(color="#475569", width=1, dash="dot"),
        )

    style_fig(fig, title, height=340)

    fig.update_yaxes(title_text=y_label)

    return fig


def theme():
    st.markdown(CSS,unsafe_allow_html=True)


def header(page):
    subtitles={'Forecast Lab':'Generate daily and short-term demand forecasts.',
        'Festival Calendar':'Plan for festival-day demand using forecasts and measured historical effects.',
        'Weather Impact':'How demand varies with temperature, wind and other weather factors.',
        'Data Explorer':'Inspect observations, coverage and data quality.',
        'Model Evaluation':'Observed-weather backtests of the saved XGBoost models.'}
    if page=='Overview':
        st.markdown('''<div class="dg-hero"><div class="dg-eyebrow">NEURALGRID — DELHI ELECTRICITY DEMAND FORECASTING</div>
        <h1>Grid intelligence,<br>made actionable.</h1><p>Explore historical demand, generate short-term forecasts and model daily peak load and energy consumption for the Delhi grid.</p>
        <div class="dg-chips"><span class="dg-chip">Daily peak &amp; energy</span><span class="dg-chip">Short-term curve</span><span class="dg-chip">Festival planning</span><span class="dg-chip">Weather scenarios</span></div></div>''',unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="dg-eyebrow">NEURALGRID</div><h1>{escape(page)}</h1>',unsafe_allow_html=True)
        st.write(subtitles.get(page,''));st.divider()


def remember(key, parts):
    # Files and all relevant controls participate, including uploaded file contents.
    signatures=[(str(p),p.stat().st_mtime_ns,p.stat().st_size) for d in ['data','models','reports'] for p in sorted((ng.ROOT/d).glob('*')) if p.is_file()]
    sig=ng.fingerprint([parts,signatures])
    if st.session_state.get(key+'_signature')!=sig:
        st.session_state.pop(key,None);st.session_state[key+'_signature']=sig


def download(frame,name,key):
    st.download_button('Download '+name.replace('_',' '),frame.to_csv(index=True).encode(),name+'.csv','text/csv',key=key)


def plot(frame,unit,title='',markers=False):
    fig=go.Figure()
    for i,c in enumerate(frame):
        fig.add_trace(go.Scatter(x=frame.index,y=frame[c],name=c,mode='lines+markers' if markers else 'lines',line=dict(color=[AMBER,SKY,VIOLET,GREEN][i%4],width=2.4),connectgaps=False))
    style_fig(fig,title);fig.update_yaxes(title_text=unit)
    st.plotly_chart(fig,width='stretch')


def baseline(weather,start):
    return plan.monthly_baseline(weather,start,min(plan.day(start),pd.Timestamp.now(tz=ng.TZ).normalize()+ng.DAY))


def daily_controls(weather,start,key):
    with st.expander('Weather inputs and scenario settings'):
        st.caption('Upload date-wise daily weather, or use a manual scenario. Without an upload, unedited fields use the selected month’s historical baseline. These are weather assumptions, not live observations.')
        upload=st.file_uploader('Upload future daily weather CSV (optional)',type='csv',key=key+'_weather')
        manual=st.checkbox('Apply a manual weather scenario to the requested forecast dates',key=key+'_manual')
        values=None
        if manual:
            base=baseline(weather,start)
            st.caption('The same scenario is applied to each requested date. Temperature and humidity ranges shift with their means; wind maximum shifts with mean wind. Bridge dates retain climatology.')
            labels=['Mean temperature (°C)','Mean dew point (°C)','Wind direction (°)','Precipitation (mm/day)',
                'Mean humidity (%)','Wind speed (km/h)','Surface pressure (hPa)','Cloud cover (%)']
            fields=['temp_mean_c','dew_point_mean_c','wind_direction_mean_deg','precipitation_sum_mm',
                'relative_humidity_mean_pct','wind_speed_mean_kmh','surface_pressure_mean_hpa','cloud_cover_mean_pct']
            bounds=[(-20.,60.),(-60.,60.),(0.,360.),(0.,1000.),(0.,100.),(0.,250.),(800.,1150.),(0.,100.)]
            values={}
            for row in range(2):
                cols=st.columns(4)
                for j,col in enumerate(cols):
                    i=row*4+j;c=fields[i];lo,hi=bounds[i]
                    with col:values[c]=st.number_input(labels[i],lo,hi,float(np.clip(base[c],lo,hi)),key=f'{key}_{c}')
            c='shortwave_radiation_sum_wh_m2'
            values[c]=st.number_input('Solar radiation (Wh/m²/day)',0.,20000.,float(base[c]),key=key+'_'+c)
        with st.expander('Daily weather CSV template and units'):
            st.write('Raw fields follow the dataset dictionary. All requested dates need complete weather; rain, clouds and solar radiation are not inferred from six-variable hourly weather.')
            st.code(','.join(['date']+plan.RAW_WEATHER))
            sample=baseline(weather,start).to_frame().T.set_axis(pd.DatetimeIndex([plan.day(start)],name='date'))
            download(sample,'daily_weather_template',key+'_template')
        return upload,values


def run_daily(models,meta,start,days,daily,weather,values=None,uploaded=None):
    result={}
    for task in ['peak','energy']:
        try:
            key=f'daily_{task}_weather_xgb'
            if key not in models:raise ValueError(f'Missing saved {task} model. Check models/ and setup messages.')
            result[task]=plan.daily_scenario(models[key],task,start,days,daily,weather,meta['daily_weather_fields'],values,uploaded)
        except Exception as e:result[task+'_error']=str(e)
    return result


def daily_results(result,daily,start,key):
    cols=st.columns(2)
    for task,col in zip(['peak','energy'],cols):
        with col:
            if task not in result:
                st.warning(f'{task.title()}: '+result.get(task+'_error','Not available'));continue
            frame,audit=result[task];unit=ng.TARGETS[task][1]
            label='Separate Daily Model — '+('Peak Demand (MW)' if task=='peak' else 'Total Energy (MU)')
            kpi_card(label,f'{frame.prediction.iloc[0]:,.2f}' if len(frame)==1 else f'{frame.prediction.mean():,.2f}',unit,
                     'Requested day' if len(frame)==1 else f'Average of {len(frame)} requested days',AMBER if task=='peak' else SKY)
            if len(frame)>1:
                st.caption(f'Maximum peak: {frame.prediction.max():,.2f} MW' if task=='peak' else f'Total requested energy: {frame.prediction.sum():,.2f} MU')
            actual=daily.loc[daily.index<plan.day(start),[ng.TARGETS[task][0]]].tail(60).copy()
            actual.index.name='date';f=frame[['prediction']].reset_index()
            st.plotly_chart(make_demand_chart(actual.reset_index(),f,ng.TARGETS[task][0],'prediction',label,unit),width='stretch')
            bridge=(audit.forecast_stage=='bridge_estimate').sum()
            st.caption(f'{bridge} bridge dates estimated. Latest actual {task}: {audit.latest_actual.iloc[0]:%d %b %Y}. Recursive estimates remain separate from actual observations.')
            with st.expander(task.title()+' forecast table and provenance'):
                st.dataframe(frame,width='stretch');download(frame,key+'_'+task,key+'_download_'+task)
                download(audit,key+'_'+task+'_including_bridge',key+'_audit_'+task)
    st.caption('Scenario planning is not the observed-weather test evaluation. Long horizons and estimated lag inputs have not been validated by those test scores.')


def daily_lab(dataset,models,meta,read_frame):
    daily=dataset('daily');weather=dataset('weather')
    section('Daily peak demand and energy','Separate peak and energy models')
    a,b=st.columns(2)
    with a:start=st.date_input('Forecast start date',pd.Timestamp.now(tz=ng.TZ).date(),key='plan_start')
    with b:days=st.selectbox('Forecast horizon',[1,7,30,365],format_func=lambda n:f'{n} day'+('s' if n!=1 else ''),key='plan_days')
    with st.expander('Demand history and upload timezone'):
        history_upload=st.file_uploader('Upload recent daily actual demand (optional)',type='csv',key='plan_history')
        tz=st.selectbox('Timezone for naive uploaded timestamps',['Declare timezone',ng.TZ,'UTC'],key='plan_tz')
        st.caption('Bundled data is Asia/Kolkata. Uploaded history replaces bundled history; provide date, peak_demand_met_mw and/or energy_met_mu.')
    if history_upload:
        try:daily=read_frame(history_upload.getvalue(),'D',None if tz=='Declare timezone' else tz)
        except Exception as e:st.error(str(e));daily=pd.DataFrame()
    latest=[]
    for task,(target,_) in ng.TARGETS.items():
        t=pd.to_numeric(daily[target],errors='coerce').where(lambda x:x>0).last_valid_index() if target in daily else None
        latest.append(f'{task}: {t:%d %b %Y}' if t is not None else task+': unavailable')
    st.info('Latest actual daily demand — '+ ' · '.join(latest)+'. Missing dates before the requested start are explicit bridge estimates, never actual observations.')
    upload,values=daily_controls(weather,start,'plan')
    remember('daily_plan',[start,days,values,tz,upload.getvalue() if upload else None,history_upload.getvalue() if history_upload else None])
    if st.button('Generate daily forecast',type='primary',width='stretch'):
        try:
            uploaded=read_frame(upload.getvalue(),'D',None if tz=='Declare timezone' else tz) if upload else None
            with st.spinner('Forecasting daily peak and energy…'):st.session_state.daily_plan=run_daily(models,meta,start,days,daily,weather,values,uploaded)
        except Exception as e:st.error(str(e))
    if 'daily_plan' in st.session_state:daily_results(st.session_state.daily_plan,daily,start,'daily_plan')


def curve_lab(dataset,models,read_frame):
    section('Short-term five-minute and hourly curve','Saved next-calendar-day XGBoost model')
    st.info('This model predicts a calendar day starting at midnight. First-hour and hourly options are views of that curve. Seven-day forecasts recursively reuse the model and are scenario estimates.')
    source=st.selectbox('Demand source',['Included synthetic demonstration','Local actual demand','Uploaded actual demand'],key='short_source')
    synthetic=source=='Included synthetic demonstration'
    a,b=st.columns(2)
    with a:start=st.date_input('Target calendar day (IST)',pd.Timestamp('2026-11-07').date() if synthetic else (pd.Timestamp.now(tz=ng.TZ)+ng.DAY).date(),key='short_date_'+source)
    options=['Next calendar day · 288 five-minute points','First hour of target day · 12 five-minute points','Next calendar day · 24 hourly means','Next 7 calendar days · 168 hourly means (scenario)']
    with b:horizon=st.selectbox('Curve horizon / display',options,key='short_horizon')
    days=7 if horizon==options[3] else 1
    a,b=st.columns(2)
    with a:hu=st.file_uploader('Upload recent five-minute demand history CSV',type='csv',key='short_history')
    with b:wu=st.file_uploader('Upload hourly future weather CSV (optional)',type='csv',key='short_weather')
    tz=st.selectbox('Timezone for naive curve uploads',['Declare timezone',ng.TZ,'UTC'],key='short_tz')
    st.caption('Weather columns: datetime,temp,dwpt,rhum,wdir,wspd,pres. Units: °C, °C, %, degrees, km/h, hPa. Uploaded hourly weather must cover every hour of the selected horizon.')
    manual=None
    with st.expander('Manual short-term weather scenario'):
        use=st.checkbox('Apply constant manual weather to the curve',key='short_manual')
        if use:
            manual={};cols=st.columns(3)
            for i,(c,label,lo,hi,val) in enumerate([('temp','Temperature (°C)',-20.,60.,25.),('dwpt','Dew point (°C)',-60.,60.,15.),('rhum','Humidity (%)',0.,100.,60.),('wdir','Wind direction (°)',0.,360.,180.),('wspd','Wind speed (km/h)',0.,250.,8.),('pres','Pressure (hPa)',800.,1150.,1008.)]):
                with cols[i%3]:manual[c]=st.number_input(label,lo,hi,val,key='short_'+c)
            st.caption('A constant weather scenario is repeated across all five-minute slots. It overrides the synthetic-weather default; switch off or remove the weather upload to avoid ambiguous inputs.')
    hist=None;w=None;problem=None
    try:
        if source=='Uploaded actual demand':
            if not hu:raise ValueError('Upload a recent actual demand CSV to use this source.')
            hist=read_frame(hu.getvalue(),'5min',None if tz=='Declare timezone' else tz)
        else:hist=dataset('synthetic' if synthetic else 'curve')
        if hu and source!='Uploaded actual demand':st.caption('Demand upload is not selected. Choose Uploaded actual demand to use it.')
        actual=ng.demand(hist).loc[lambda s:s.index<plan.day(start)]
        latest=actual.last_valid_index();cols=st.columns(3)
        with cols[0]:kpi_card('Latest observation',latest.strftime('%d %b %H:%M') if latest is not None else 'Unavailable',sub=str(latest.year) if latest is not None else '')
        with cols[1]:kpi_card('History age',f'{(pd.Timestamp.now(tz=ng.TZ)-latest).total_seconds()/3600:,.1f}' if latest is not None else '—','hours',accent=RED)
        with cols[2]:kpi_card('Source','Synthetic' if synthetic else 'Actual',sub=source,accent=SKY)
        ng.require(actual.reindex(ng.required_curve(ng.slots(start))),'Required actual demand',ng.STEP)
        if wu:w=read_frame(wu.getvalue(),'h',None if tz=='Declare timezone' else tz)
        elif synthetic and manual is None and days==1 and str(start)=='2026-11-07':
            w=hist.reindex(pd.date_range(plan.day(start),periods=24,freq='h'))[ng.WX]
        if wu and manual is not None:raise ValueError('Choose hourly uploaded weather or manual weather, not both.')
    except Exception as e:problem=str(e);st.warning(problem)
    if synthetic:st.warning('Synthetic Demo — 7 November 2026. Synthetic observations are isolated from real-data evaluation. Other selected dates/horizons are synthetic scenarios.')
    else:st.caption('Planning mode does not certify issuance availability. Use Verified forecasts & backtests → Live Forecast for operational input checks.')
    remember('short_result',[source,start,horizon,tz,manual,hu.getvalue() if hu else None,wu.getvalue() if wu else None])
    if st.button('Generate short-term curve',type='primary',width='stretch'):
        try:
            if problem:raise ValueError(problem)
            if 'curve_weather_xgb' not in models:raise ValueError('Missing models/NeuralGrid_curve_weather_xgb.json.')
            with st.spinner('Generating calendar-day curve…'):
                result=plan.curve_scenario(models['curve_weather_xgb'],start,days,hist,hist,w,manual)
                st.session_state.short_result=result
        except Exception as e:st.error(str(e))
    if 'short_result' in st.session_state:
        result=st.session_state.short_result
        summaries=pd.concat([ng.summary(group,'synthetic scenario' if synthetic else 'planning scenario') for _,group in result.groupby(result.index.normalize())],ignore_index=True)
        section('Summary Calculated from the Five-Minute Curve')
        first=summaries.iloc[0];cols=st.columns(4)
        for col,label,value,unit in zip(cols,['Peak demand','Expected peak time (IST)','Total daily energy','Implied load factor'],[f'{first.peak_mw:,.2f}',pd.Timestamp(first.peak_time_ist).strftime('%H:%M'),f'{first.energy_mu:,.3f}',f'{first.load_factor_percent:,.2f}'],['MW','','MU','%']):
            with col:kpi_card(label,value,unit,sub='First requested day' if days>1 else '')
        view=result[['predicted_demand_mw']]
        if horizon==options[1]:view=view.iloc[:12];st.caption('Partial view: 00:00–00:55 IST. Summary cards still describe the complete 288-point day.')
        if horizon in [options[2],options[3]]:view=view.resample('h').mean();st.caption('Hourly mean MW, aggregated from five-minute predictions.')
        plot(view.rename(columns={'predicted_demand_mw':'Forecast'}),'MW',markers=len(view)<=168)
        with st.expander('Forecast table'):st.dataframe(view,width='stretch')
        if days>1:st.dataframe(summaries,width='stretch')
        download(result,'curve_full_5min','short_download');download(summaries,'curve_daily_summary','short_summary')
        download(view,'curve_display','short_view')


def overview(dataset,models,meta,calendar):
    daily=dataset('daily');weather=dataset('weather');now=pd.Timestamp.now(tz=ng.TZ).normalize()
    next_events=calendar.loc[calendar.date>=now];event=next_events.iloc[0] if len(next_events) else None
    section('System status','Dataset coverage and model assets')
    cols=st.columns(4)
    latest={task:pd.to_numeric(daily[target],errors='coerce').where(lambda x:x>0).last_valid_index() for task,(target,_) in ng.TARGETS.items()}
    with cols[0]:kpi_card('Daily records',f'{len(daily):,}',sub='Integrated daily dataset',icon='▤')
    with cols[1]:kpi_card('Latest daily actual',latest['peak'].strftime('%d %b %Y') if latest['peak'] is not None else 'Unavailable',sub='Peak target; energy freshness below',accent=SKY,icon='◷')
    with cols[2]:kpi_card('Next festival',str((event.date-now).days) if event is not None else '—','days',sub=f'{event.festival} · {event.date:%d %b %Y}' if event is not None else 'Add calendar dates',accent=ORANGE,icon='✦')
    with cols[3]:kpi_card('Models ready',f'{len(models)}/4',sub='Four saved XGBoost models',accent=GREEN,icon='◎')
    section('Next-day forecast','Daily models · monthly weather scenario')
    st.caption('Runs on click. Any gap since the latest actual demand is estimated recursively and disclosed.')
    tomorrow=(now+ng.DAY).date();remember('overview_result',[tomorrow])
    if st.button('Generate next-day forecast',type='primary',width='stretch'):
        with st.spinner('Forecasting tomorrow…'):st.session_state.overview_result=run_daily(models,meta,tomorrow,1,daily,weather)
    if 'overview_result' in st.session_state:daily_results(st.session_state.overview_result,daily,tomorrow,'overview')
    section('Data freshness','Actual demand targets are separate from weather coverage')
    curve=dataset('curve');lastcurve=ng.demand(curve).last_valid_index()
    lastwx=weather[plan.RAW_WEATHER].dropna(how='all').index.max()
    for col,(name,t) in zip(st.columns(4),[('Daily peak demand',latest['peak']),('Daily energy',latest['energy']),('Daily weather history',lastwx),('Five-minute demand',lastcurve)]):
        age=(now-t.normalize()).days if t is not None and pd.notna(t) else None
        with col:kpi_card(name,str(age) if age is not None else '—','days old',f'Latest: {t:%d %b %Y}' if age is not None else 'Unavailable',GREEN if age is not None and age<=2 else AMBER if age is not None and age<=7 else RED,icon='◷')
    section('Recent daily demand','Latest 180 nonmissing observations per target')
    for task,(c,unit) in ng.TARGETS.items():
        valid=pd.to_numeric(daily[c],errors='coerce').dropna().tail(180)
        plot(valid.to_frame('Peak demand' if task=='peak' else 'Daily energy'),unit)


def festivals(dataset,models,meta,calendar):
    daily=dataset('daily');weather=dataset('weather');now=pd.Timestamp.now(tz=ng.TZ).normalize()
    impact=plan.festival_impacts(daily,calendar,cutoff=now+ng.DAY);summary=plan.impact_summary(impact)
    forecast_tab,history_tab,calendar_tab=st.tabs(['Festival forecast','Historical impact','Calendar'])
    with forecast_tab:
        upcoming=calendar.loc[calendar.date>=now]
        if upcoming.empty:st.info('No upcoming festivals. Add an entry in Calendar.')
        else:
            a,b=st.columns([2,1])
            with a:i=st.selectbox('Festival',list(upcoming.index),format_func=lambda i:f'{calendar.loc[i,"date"]:%a, %d %b %Y} · {calendar.loc[i,"festival"]}',key='fest_choice')
            with b:window=st.slider('Days shown either side',1,7,3,key='fest_window')
            event=calendar.loc[i];date=event.date;name=event.festival
            # Only occurrences before this festival can inform its historical profile.
            profile=plan.impact_summary(impact.loc[impact.date<date]);hit=profile.loc[profile.festival==name]
            effect=hit.peak_effect_pct.iloc[0] if len(hit) else np.nan
            n=int(hit.peak_occurrences.iloc[0]) if len(hit) else 0
            cols=st.columns(3)
            with cols[0]:kpi_card('Festival',date.strftime('%d %b'),str(date.year),name+' · '+date.strftime('%A'),ORANGE,'✦')
            with cols[1]:kpi_card('Days away',str((date-now).days),'days','From today (Delhi time)',SKY,'◷')
            with cols[2]:kpi_card('Typical peak effect',f'{effect:+.1f}' if pd.notna(effect) else 'N/A','%' if pd.notna(effect) else '',f'Average of {n} past occurrences',RED if effect<0 else GREEN,'↕')
            st.caption('Uses monthly historical weather scenarios. For specific weather use Forecast Lab. The model has no explicit festival feature; historical-profile estimates are shown separately.')
            remember('festival_result',[str(date),name,window,calendar.to_csv(index=False)])
            if st.button('Generate festival forecast',type='primary',width='stretch'):
                with st.spinner('Forecasting the festival window…'):st.session_state.festival_result=run_daily(models,meta,date-window*ng.DAY,2*window+1,daily,weather)
            if 'festival_result' in st.session_state:
                result=st.session_state.festival_result;section('Forecast around the festival',escape(name))
                cols=st.columns(3)
                for task,col in zip(['peak','energy'],cols):
                    with col:
                        if task in result:
                            f,audit=result[task];val=f.loc[date,'prediction']
                            kpi_card('Model forecast '+task,f'{val:,.2f}',ng.TARGETS[task][1],'Scenario for the festival day',AMBER if task=='peak' else SKY)
                        else:st.warning(result.get(task+'_error','Unavailable'))
                with cols[2]:
                    reference=np.nan
                    if 'peak' in result and pd.notna(effect):
                        f=result['peak'][0];reference=f.loc[f.index!=date,'prediction'].mean()*(1+effect/100)
                    kpi_card('Historical-profile estimate',f'{reference:,.0f}' if pd.notna(reference) else 'N/A','MW', 'Surrounding forecast × historical effect',VIOLET,'≈')
                st.caption('The historical-profile estimate is an independent heuristic, not an adjusted XGBoost prediction. These scenario forecasts use estimated bridge/history values; real test metrics do not validate this horizon.')
                for task,col in zip(['peak','energy'],st.columns(2)):
                    with col:
                        if task in result:
                            f,audit=result[task]
                            st.plotly_chart(festival_window_chart(f.reset_index(),date,name,'prediction','Daily '+task,ng.TARGETS[task][1]),width='stretch')
                            with st.expander(task.title()+' forecast table'):
                                st.dataframe(f,width='stretch');download(f,'festival_'+task,'festival_dl_'+task)
                                download(audit,'festival_'+task+'_bridge_audit','festival_audit_'+task)
    with history_tab:
        section('Measured historical festival effects','Computed from available actual demand')
        st.caption('Each occurrence is compared with the median of non-festival days within ±10 days. Days within ±1 day of any festival are excluded. Use the same weekday/weekend type when at least four observations exist; otherwise use all surrounding eligible days. At least four baseline observations are required. These are associations, not causal estimates.')
        task=st.radio('Historical target',['Peak demand','Daily energy'],horizontal=True,key='impact_task');t='peak' if task=='Peak demand' else 'energy'
        data=summary.dropna(subset=[t+'_effect_pct']).sort_values(t+'_effect_pct')
        fig=go.Figure(go.Bar(x=data[t+'_effect_pct'],y=data.festival,orientation='h',marker_color=[RED if x<0 else GREEN for x in data[t+'_effect_pct']],text=[f'{x:+.1f}%' for x in data[t+'_effect_pct']],textposition='outside'))
        style_fig(fig,'Average historical effect',height=max(360,35*len(data)));fig.update_xaxes(title_text='Difference from surrounding baseline (%)')
        st.plotly_chart(fig,width='stretch');st.dataframe(summary,width='stretch')
        st.dataframe(impact,width='stretch');download(impact,'festival_historical_occurrences','impact_dl')
    with calendar_tab:
        section('Festival calendar','Reference dates and custom planning entries')
        st.caption('Dates are preserved from your original app, not independently verified here. Lunar observances can vary; edit data/festival_calendar.csv or add corrected planning dates below. Custom entries last for this session; download to keep them.')
        year=st.selectbox('Calendar year',sorted(set(calendar.date.dt.year)|{now.year}),index=sorted(set(calendar.date.dt.year)|{now.year}).index(now.year))
        shown=calendar.loc[calendar.date.dt.year==year].copy();shown['days_away']=(shown.date-now).dt.days
        st.dataframe(shown,width='stretch',hide_index=True);download(calendar.set_index('date'),'festival_calendar','calendar_dl')
        with st.form('custom_festival'):
            a,b=st.columns(2)
            with a:new_name=st.text_input('Custom festival / event name')
            with b:new_date=st.date_input('Custom event date',now.date())
            if st.form_submit_button('Add calendar entry'):
                if new_name.strip():
                    st.session_state.setdefault('custom_festivals',[]).append((str(new_date),new_name.strip()));st.rerun()
                else:st.error('Enter an event name.')
        if st.button('Clear custom entries'):
            st.session_state.custom_festivals=[];st.rerun()


def weather_impact(dataset):
    daily=dataset('daily')
    target=st.radio('Demand target',['Peak demand','Daily energy'],horizontal=True,key='wx_target')
    col=ng.TARGETS['peak' if target=='Peak demand' else 'energy'][0];unit='MW' if target=='Peak demand' else 'MU'
    section('Which factors relate most strongly','Historical correlations, not model feature importance')
    rows=[]
    for field,label in plan.FACTORS.items():
        if field not in daily:continue
        pair=ng.numeric(daily[[field,col]]).dropna()
        r=pair[field].corr(pair[col]) if len(pair)>2 else np.nan
        if pd.notna(r):rows.append({'field':field,'factor':label,'correlation':r,'paired_observations':len(pair)})
    correlations=pd.DataFrame(rows)
    if correlations.empty:st.warning('No overlapping nonmissing demand and weather observations.');return
    correlations=correlations.sort_values('correlation',key=lambda x:x.abs())
    fig=go.Figure(go.Bar(x=correlations.correlation,y=correlations.factor,orientation='h',marker_color=[GREEN if x>=0 else RED for x in correlations.correlation],text=[f'{x:+.2f}' for x in correlations.correlation],textposition='outside',customdata=correlations.paired_observations,hovertemplate='%{y}<br>r=%{x:.3f}<br>Paired observations=%{customdata}<extra></extra>'))
    style_fig(fig,height=500);fig.update_xaxes(title_text='Relation with demand (−1 to +1)',range=[-1.08,1.08],zeroline=True)
    st.plotly_chart(fig,width='stretch')
    st.caption('Pearson correlations use only dates with both an actual target and observed weather. Seasonality and other factors can affect these associations; they do not establish causation.')
    factor=st.selectbox('Explore a weather factor',list(plan.FACTORS),format_func=plan.FACTORS.get)
    pair=ng.numeric(daily[[factor,col]]).dropna()
    fig=go.Figure(go.Scattergl(x=pair[factor],y=pair[col],mode='markers',name='Actual observations',marker=dict(color=SKY,size=5,opacity=.32)))
    if pair[factor].nunique()>1:
        grouped=pair.groupby(pd.qcut(pair[factor],12,duplicates='drop'),observed=True).mean()
        fig.add_trace(go.Scatter(x=grouped[factor],y=grouped[col],mode='lines+markers',name='Binned mean',line=dict(color=AMBER,width=3)))
    style_fig(fig,f'{target} and {plan.FACTORS[factor]}');fig.update_xaxes(title_text=plan.FACTORS[factor]);fig.update_yaxes(title_text=unit)
    st.plotly_chart(fig,width='stretch');st.caption(f'{len(pair):,} paired actual observations. The amber line is the mean in up to 12 equal-count weather bins.')
    with st.expander('Correlation table and sample counts'):
        st.dataframe(correlations,width='stretch');download(correlations,'weather_correlations','wx_dl')
