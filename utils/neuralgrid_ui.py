"""Presentation components for NeuralGrid. No model inference here."""
from html import escape
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

CSS = '\n    <style>\n\n    :root {\n        --bg: #07090D;\n        --surface: #0F1319;\n        --surface-2: #141A22;\n        --border: #1E2530;\n        --border-2: #2A3342;\n        --amber: #F5A524;\n        --orange: #FF7A1A;\n        --sky: #38BDF8;\n        --green: #34D399;\n        --text: #F1F5F9;\n        --muted: #8B97A8;\n        --faint: #5B6677;\n    }\n\n    html, body, .stApp, [class*="css"] {\n        font-family: \'Inter\', -apple-system, \'Segoe UI\', sans-serif;\n    }\n\n    .stApp {\n        background:\n            radial-gradient(1100px 500px at 100% -10%, rgba(245,165,36,.07), transparent 60%),\n            radial-gradient(900px 500px at -10% 110%, rgba(56,189,248,.05), transparent 60%),\n            var(--bg);\n        color: var(--text);\n    }\n\n    .block-container {\n        max-width: 1480px;\n        padding-top: 1.4rem;\n        padding-bottom: 3rem;\n    }\n\n    h1, h2, h3, h4, h5 {\n        color: var(--text) !important;\n        letter-spacing: -0.02em;\n        font-weight: 700 !important;\n    }\n\n    h4 { font-size: 1.05rem !important; }\n\n    p, label, span, div { color: inherit; }\n\n    [data-testid="stCaptionContainer"],\n    .stCaption, small {\n        color: var(--muted) !important;\n    }\n\n    hr { border-color: var(--border) !important; }\n\n    /* ---------- sidebar ---------- */\n\n    [data-testid="stSidebar"] {\n        background: #090C11;\n        border-right: 1px solid var(--border);\n    }\n\n    [data-testid="stSidebar"] > div { background: transparent; }\n\n    [data-testid="stSidebar"] [role="radiogroup"] { gap: 4px; }\n\n    [data-testid="stSidebar"] [role="radiogroup"] label {\n        width: 100%;\n        padding: 10px 14px;\n        border-radius: 10px;\n        border: 1px solid transparent;\n        color: var(--muted);\n        font-weight: 600;\n        font-size: .93rem;\n        transition: all .15s ease;\n        cursor: pointer;\n    }\n\n    [data-testid="stSidebar"] [role="radiogroup"] label:hover {\n        background: var(--surface);\n        color: var(--text);\n    }\n\n    [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {\n        background: linear-gradient(90deg, rgba(245,165,36,.16), rgba(245,165,36,.04));\n        border-color: rgba(245,165,36,.35);\n        color: var(--amber);\n    }\n\n    /* ---------- horizontal mode chips (main area) ---------- */\n\n    [data-testid="stMain"] [data-testid="stRadio"] [role="radiogroup"] { gap: 8px; }\n\n    [data-testid="stMain"] [data-testid="stRadio"] [role="radiogroup"] label {\n        background: var(--surface);\n        border: 1px solid var(--border);\n        border-radius: 999px;\n        padding: 8px 18px;\n        color: var(--muted);\n        font-weight: 600;\n        font-size: .88rem;\n        cursor: pointer;\n        transition: all .15s ease;\n    }\n\n    [data-testid="stMain"] [data-testid="stRadio"] [role="radiogroup"] label:hover {\n        border-color: var(--border-2);\n        color: var(--text);\n    }\n\n    [data-testid="stMain"] [data-testid="stRadio"] [role="radiogroup"] label:has(input:checked) {\n        background: linear-gradient(95deg, var(--amber), var(--orange));\n        border-color: transparent;\n        color: #1A1203;\n    }\n\n    [data-testid="stMain"] [data-testid="stRadio"] [role="radiogroup"] label:has(input:checked) * {\n        color: #1A1203 !important;\n    }\n\n    /* ---------- brand ---------- */\n\n    .dg-brand {\n        display: flex;\n        align-items: center;\n        gap: 12px;\n        padding: 6px 4px 18px 4px;\n    }\n\n    .dg-logo {\n        width: 40px;\n        height: 40px;\n        border-radius: 11px;\n        background: linear-gradient(135deg, var(--amber), var(--orange));\n        display: flex;\n        align-items: center;\n        justify-content: center;\n        font-size: 1.3rem;\n        color: #1A1203;\n        box-shadow: 0 6px 20px rgba(245,165,36,.35);\n    }\n\n    .dg-brand-name {\n        font-size: 1.2rem;\n        font-weight: 800;\n        color: var(--text);\n        letter-spacing: -0.02em;\n        line-height: 1.1;\n    }\n\n    .dg-brand-name span { color: var(--amber); }\n\n    .dg-brand-tag {\n        font-size: .66rem;\n        letter-spacing: .18em;\n        color: var(--faint);\n        font-weight: 700;\n        margin-top: 3px;\n    }\n\n    .dg-nav-label {\n        font-size: .68rem;\n        letter-spacing: .16em;\n        font-weight: 700;\n        color: var(--faint);\n        text-transform: uppercase;\n        margin: 6px 4px 8px 4px;\n    }\n\n    .dg-live {\n        display: flex;\n        align-items: center;\n        gap: 8px;\n        padding: 10px 12px;\n        border: 1px solid var(--border);\n        border-radius: 10px;\n        background: var(--surface);\n        font-size: .8rem;\n        color: var(--muted);\n    }\n\n    .dg-dot {\n        width: 8px;\n        height: 8px;\n        border-radius: 50%;\n        background: var(--green);\n        box-shadow: 0 0 0 4px rgba(52,211,153,.15);\n    }\n\n    /* ---------- hero and page header ---------- */\n\n    .dg-hero {\n        position: relative;\n        overflow: hidden;\n        border: 1px solid var(--border);\n        border-radius: 22px;\n        padding: 34px 36px;\n        margin-bottom: 26px;\n        background:\n            radial-gradient(600px 260px at 90% 0%, rgba(245,165,36,.20), transparent 65%),\n            linear-gradient(135deg, #10151D 0%, #0B0F15 100%);\n    }\n\n    .dg-hero::before {\n        content: "";\n        position: absolute;\n        inset: 0;\n        background-image:\n            linear-gradient(rgba(255,255,255,.035) 1px, transparent 1px),\n            linear-gradient(90deg, rgba(255,255,255,.035) 1px, transparent 1px);\n        background-size: 38px 38px;\n        mask-image: linear-gradient(90deg, transparent 0%, #000 70%);\n        -webkit-mask-image: linear-gradient(90deg, transparent 0%, #000 70%);\n        pointer-events: none;\n    }\n\n    .dg-hero > * { position: relative; }\n\n    .dg-eyebrow {\n        color: var(--amber);\n        font-size: .72rem;\n        font-weight: 800;\n        letter-spacing: .18em;\n        text-transform: uppercase;\n    }\n\n    .dg-hero h1 {\n        margin: 8px 0 10px 0;\n        font-size: 2.5rem;\n        line-height: 1.12;\n        font-weight: 800 !important;\n        background: linear-gradient(95deg, #FFFFFF 30%, #FFC56B 100%);\n        -webkit-background-clip: text;\n        -webkit-text-fill-color: transparent;\n    }\n\n    .dg-hero p {\n        color: #A9B4C4;\n        max-width: 640px;\n        font-size: 1rem;\n        margin: 0 0 18px 0;\n    }\n\n    .dg-chips { display: flex; gap: 8px; flex-wrap: wrap; }\n\n    .dg-chip {\n        padding: 6px 12px;\n        border-radius: 999px;\n        border: 1px solid var(--border-2);\n        background: rgba(255,255,255,.03);\n        color: #C5CFDD;\n        font-size: .76rem;\n        font-weight: 600;\n    }\n\n    .dg-page-head {\n        display: flex;\n        align-items: flex-end;\n        justify-content: space-between;\n        gap: 16px;\n        padding-bottom: 14px;\n        margin-bottom: 18px;\n        border-bottom: 1px solid var(--border);\n    }\n\n    .dg-page-head h2 {\n        padding: 0 !important;\n        margin: 4px 0 0 0 !important;\n        font-size: 1.8rem !important;\n        line-height: 1.2 !important;\n        font-weight: 800 !important;\n    }\n\n    .dg-page-sub {\n        color: var(--muted);\n        font-size: .92rem;\n        margin-top: 6px;\n        line-height: 1.4;\n    }\n\n    /* ---------- section header ---------- */\n\n    .dg-section {\n        display: flex;\n        align-items: center;\n        gap: 10px;\n        margin: 26px 0 12px 0;\n    }\n\n    .dg-section-bar {\n        width: 4px;\n        height: 18px;\n        border-radius: 2px;\n        background: linear-gradient(180deg, var(--amber), var(--orange));\n    }\n\n    .dg-section-title {\n        font-size: 1.02rem;\n        font-weight: 700;\n        color: var(--text);\n        letter-spacing: -0.01em;\n    }\n\n    .dg-section-sub {\n        font-size: .82rem;\n        color: var(--faint);\n        margin-left: 4px;\n    }\n\n    /* ---------- KPI card ---------- */\n\n    .dg-kpi {\n        position: relative;\n        overflow: hidden;\n        background: linear-gradient(160deg, var(--surface-2) 0%, var(--surface) 100%);\n        border: 1px solid var(--border);\n        border-radius: 16px;\n        padding: 18px 20px 16px 20px;\n        height: 100%;\n        transition: border-color .15s ease, transform .15s ease;\n    }\n\n    .dg-kpi:hover {\n        border-color: var(--border-2);\n        transform: translateY(-1px);\n    }\n\n    .dg-kpi::before {\n        content: "";\n        position: absolute;\n        top: 0; left: 0; right: 0;\n        height: 2px;\n        background: var(--accent, #F5A524);\n    }\n\n    .dg-kpi-top {\n        display: flex;\n        align-items: center;\n        justify-content: space-between;\n    }\n\n    .dg-kpi-label {\n        color: var(--muted);\n        font-size: .7rem;\n        font-weight: 700;\n        letter-spacing: .12em;\n        text-transform: uppercase;\n    }\n\n    .dg-kpi-icon {\n        width: 28px;\n        height: 28px;\n        border-radius: 8px;\n        display: flex;\n        align-items: center;\n        justify-content: center;\n        font-size: .9rem;\n        color: var(--accent, #F5A524);\n        background: rgba(255,255,255,.04);\n        border: 1px solid var(--border);\n    }\n\n    .dg-kpi-value {\n        font-family: \'JetBrains Mono\', ui-monospace, monospace;\n        color: var(--text);\n        font-size: 2rem;\n        font-weight: 700;\n        line-height: 1.2;\n        margin-top: 10px;\n        letter-spacing: -0.03em;\n    }\n\n    .dg-kpi-unit {\n        font-family: \'Inter\', sans-serif;\n        color: var(--muted);\n        font-size: .9rem;\n        font-weight: 600;\n        margin-left: 6px;\n        letter-spacing: 0;\n    }\n\n    .dg-kpi-sub {\n        color: var(--faint);\n        font-size: .78rem;\n        margin-top: 4px;\n    }\n\n    /* ---------- containers and inputs ---------- */\n\n    div[data-testid="stExpander"] {\n        border: 1px solid var(--border);\n        border-radius: 14px;\n        background: var(--surface);\n    }\n\n    div[data-testid="stExpander"] summary { font-weight: 600; }\n\n    [data-testid="stAlert"] {\n        border-radius: 12px;\n        border: 1px solid var(--border);\n        background: var(--surface);\n    }\n\n    [data-testid="stFileUploaderDropzone"] {\n        background: var(--surface);\n        border: 1px dashed var(--border-2);\n        border-radius: 12px;\n    }\n\n    [data-baseweb="input"] > div,\n    [data-baseweb="select"] > div,\n    [data-baseweb="textarea"] > div {\n        background: var(--surface) !important;\n        border-color: var(--border-2) !important;\n        border-radius: 10px !important;\n    }\n\n    [data-baseweb="input"] > div:focus-within,\n    [data-baseweb="select"] > div:focus-within {\n        border-color: var(--amber) !important;\n    }\n\n    /* ---------- buttons ---------- */\n\n    .stButton > button,\n    .stDownloadButton > button {\n        border: none;\n        border-radius: 11px;\n        color: #1A1203;\n        background: linear-gradient(95deg, var(--amber), var(--orange));\n        font-weight: 700;\n        letter-spacing: .01em;\n        min-height: 2.8rem;\n        box-shadow: 0 8px 24px rgba(245,165,36,.20);\n        transition: all .18s ease;\n    }\n\n    .stButton > button p,\n    .stDownloadButton > button p {\n        color: #1A1203 !important;\n        font-weight: 700;\n    }\n\n    .stButton > button:hover,\n    .stDownloadButton > button:hover {\n        color: #1A1203;\n        filter: brightness(1.08);\n        transform: translateY(-1px);\n        box-shadow: 0 12px 28px rgba(245,165,36,.30);\n    }\n\n    .stButton > button:disabled {\n        background: #1E2530;\n        color: var(--faint);\n        box-shadow: none;\n    }\n\n    /* ---------- tabs ---------- */\n\n    [data-baseweb="tab-list"] {\n        gap: 6px;\n        border-bottom: 1px solid var(--border);\n    }\n\n    [data-baseweb="tab"] {\n        color: var(--muted);\n        padding: 10px 16px;\n        font-weight: 600;\n    }\n\n    [aria-selected="true"][data-baseweb="tab"] { color: var(--amber) !important; }\n\n    [data-baseweb="tab-highlight"] { background-color: var(--amber) !important; }\n\n    /* ---------- tables ---------- */\n\n    [data-testid="stDataFrame"] {\n        border: 1px solid var(--border);\n        border-radius: 12px;\n        overflow: hidden;\n    }\n\n    /* ---------- footer ---------- */\n\n    .dg-footer {\n        margin-top: 10px;\n        padding: 18px 0 4px 0;\n        border-top: 1px solid var(--border);\n        color: var(--faint);\n        font-size: .78rem;\n        line-height: 1.6;\n    }\n\n    .dg-footer b { color: var(--muted); }\n\n    /* ---------- header, sidebar toggle, radio circles ---------- */\n\n    [data-testid="stToolbarActions"],\n    [data-testid="stMainMenu"],\n    [data-testid="stAppDeployButton"],\n    .stDeployButton,\n    footer {\n        display: none !important;\n    }\n\n    [data-testid="stHeader"] {\n        background: transparent !important;\n        backdrop-filter: none !important;\n    }\n\n    [data-testid="stExpandSidebarButton"],\n    [data-testid="collapsedControl"] {\n        visibility: visible !important;\n        display: flex !important;\n        opacity: 1 !important;\n        align-items: center;\n        justify-content: center;\n        background: linear-gradient(95deg, #F5A524, #FF7A1A) !important;\n        border-radius: 10px !important;\n        box-shadow: 0 6px 18px rgba(245,165,36,.30);\n    }\n\n    [data-testid="stExpandSidebarButton"] *,\n    [data-testid="collapsedControl"] * {\n        color: #1A1203 !important;\n        fill: #1A1203 !important;\n    }\n\n    [data-testid="stSidebarCollapseButton"] button { color: var(--muted) !important; }\n\n    [role="radiogroup"] label[data-baseweb="radio"] > div:first-of-type {\n        display: none !important;\n    }\n\n    [role="radiogroup"] label[data-baseweb="radio"] input {\n        position: absolute !important;\n        opacity: 0 !important;\n        width: 0 !important;\n        height: 0 !important;\n    }\n\n    [data-testid="stSidebar"] [role="radiogroup"] label {\n        margin: 0 !important;\n        min-height: 44px;\n        display: flex;\n        align-items: center;\n    }\n\n    [data-testid="stSidebar"] [role="radiogroup"] label p {\n        margin: 0 !important;\n        font-size: .93rem;\n    }\n\n    [data-testid="stSidebarContent"] { overflow-x: hidden; }\n    </style>\n    '

AMBER, BLUE, GREEN, PURPLE = '#F5A524', '#38BDF8', '#34D399', '#A78BFA'


def theme():
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown('''<style>
    [data-testid="stHeader"] {background:transparent;}
    .block-container {max-width:1500px;padding-top:2rem;}
    [data-testid="stSidebar"] {min-width:255px;max-width:255px;}
    [data-testid="stSidebar"] [data-testid="stRadio"] label>div:first-child {display:none;}
    [data-testid="stVerticalBlockBorderWrapper"]>div {border-color:#242d39!important;border-radius:16px!important;}
    [data-testid="stMetric"] {background:#111720;border:1px solid #253040;border-radius:14px;padding:20px;}
    [data-testid="stMetricValue"] {color:#f3f6fb;font-size:1.8rem;}
    [data-testid="stMetricLabel"] {color:#aab6c5;}
    .ng-kpi {background:linear-gradient(140deg,#151c26,#10151d);border:1px solid #253040;border-radius:16px;padding:20px 22px;min-height:148px;position:relative;overflow:hidden;margin-bottom:14px;}
    .ng-kpi:before {content:'';position:absolute;top:0;left:22px;width:35px;height:3px;background:var(--accent);border-radius:0 0 3px 3px;}
    .ng-label {font-size:11px;font-weight:700;text-transform:uppercase;letter-spacing:1.3px;color:#9caabb;}
    .ng-value {font-size:30px;line-height:1.5;font-weight:750;letter-spacing:-1px;color:#f1f5f9;}
    .ng-unit {font-size:13px;font-weight:500;letter-spacing:0;color:#95a4b8;margin-left:6px;}
    .ng-note {font-size:12px;color:#8291a4;line-height:1.6;}
    .ng-tag {display:inline-block;padding:5px 9px;border-radius:6px;background:#16302c;color:#6ee7b7;font-size:10px;font-weight:700;letter-spacing:.8px;margin-right:6px;}
    .ng-tag-amber {background:#312615;color:#f5b84f;}
    .ng-tag-blue {background:#152c3d;color:#7dd3fc;}
    .ng-section {display:flex;align-items:center;justify-content:space-between;margin:22px 0 12px;gap:12px;}
    .ng-section h3 {font-size:18px!important;margin:0!important;padding:0!important;}
    .ng-section p {font-size:12px;color:#8797aa;margin:4px 0 0;}
    .ng-rule {border-top:1px solid #26303d;margin:15px 0;}
    .ng-empty {text-align:center;padding:40px 20px;border:1px dashed #334155;border-radius:16px;background:#0e141c;margin-top:16px;}
    .ng-empty b {display:block;color:#e2e8f0;font-size:19px;margin:10px;}
    .ng-empty p {font-size:13px;color:#91a0b5;max-width:550px;margin:auto;}
    .ng-hero-title {font-size:44px!important;line-height:1.12!important;max-width:750px;letter-spacing:-1.5px!important;margin:15px 0!important;}
    .ng-hero-title span {color:#f5a524;}
    .ng-eyebrow {font-size:10px;font-weight:700;letter-spacing:2px;color:#f5a524;text-transform:uppercase;}
    .ng-foot {font-size:11px;color:#6f8095;border-top:1px solid #222c39;padding-top:16px;margin-top:30px;}
    [data-testid="stButton"] button[kind="primary"] {background:linear-gradient(100deg,#f5a524,#ed8b22)!important;color:#16100a!important;border:0!important;font-weight:700!important;}
    [data-testid="stButton"] button {border-radius:10px!important;min-height:42px;}
    [data-testid="stExpander"] {background:#0f151e;border-radius:12px;}
    @media(max-width:800px) {.ng-hero-title {font-size:30px!important;} .ng-value {font-size:24px;} .dg-hero {padding:24px!important;}}
    </style>''', unsafe_allow_html=True)


def section(title, subtitle=''):
    st.markdown(f'<div class="ng-section"><div><h3>{escape(title)}</h3><p>{escape(subtitle)}</p></div></div>', unsafe_allow_html=True)


def kpi(label, value, unit='', note='', color=AMBER):
    st.markdown(f'<div class="ng-kpi" style="--accent:{color}"><div class="ng-label">{escape(str(label))}</div><div class="ng-value">{escape(str(value))}<span class="ng-unit">{escape(unit)}</span></div><div class="ng-note">{escape(note)}</div></div>', unsafe_allow_html=True)


def header(page):
    subtitles = {'Forecast Lab':'One day. Two forecasting approaches. Clearly separated results.',
        'Data Explorer':'Inspect the observations behind your forecasts.',
        'Model Evaluation':'Compare held-out predictions with measured demand.'}
    if page == 'Overview':
        st.markdown('''<div class="dg-hero"><div class="ng-eyebrow">NeuralGrid — Delhi Electricity Demand Forecasting</div>
        <h1 class="ng-hero-title">Understand the demand.<br><span>Prepare for tomorrow.</span></h1>
        <p>Weather-aware electricity forecasting for Delhi. Explore demand patterns,<br>inspect model performance, and build a detailed next-day forecast.</p>
        <div class="dg-chips"><span class="dg-chip">5-minute demand curves</span><span class="dg-chip">Daily peak &amp; energy</span><span class="dg-chip">Weather-aware XGBoost</span></div></div>''', unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="ng-eyebrow">NeuralGrid / Delhi electricity demand forecasting</div><h1 style="font-size:32px;margin-bottom:0">{escape(page)}</h1><p style="color:#92a2b7;margin-bottom:22px">{subtitles[page]}</p>',unsafe_allow_html=True)


def chart(frame, unit, markers=False, title='', height=360, peak=False):
    names={'predicted_demand_mw':'Forecast demand','synthetic_actual_demand_mw':'Synthetic comparison',
        'actual_demand_mw':'Observed demand','actual':'Observed','weather_xgb':'Weather-aware XGBoost',
        'demand_calendar_xgb':'Demand/calendar XGBoost','weekly_naive':'Weekly baseline',
        'peak_demand_met_mw':'Daily peak demand','energy_met_mu':'Daily energy'}
    fig=go.Figure()
    x=frame.index.tz_convert('Asia/Kolkata').tz_localize(None) if getattr(frame.index,'tz',None) else frame.index
    for i,c in enumerate(frame.select_dtypes('number')):
        color=BLUE if c in ['actual','actual_demand_mw','synthetic_actual_demand_mw'] else [AMBER,GREEN,PURPLE,BLUE][i%4]
        if c in ['weather_xgb','predicted_demand_mw']:color=AMBER
        fig.add_trace(go.Scatter(x=x,y=frame[c],name=names.get(c,c.replace('_',' ').title()),
            mode='lines+markers' if markers else 'lines',connectgaps=False,
            marker=dict(size=7),line=dict(color=color,width=2.4,dash='dot' if c=='weekly_naive' else 'solid'),
            fill='tozeroy' if len(frame.select_dtypes('number').columns)==1 and not markers else None,
            fillcolor='rgba(245,165,36,.07)',hovertemplate='%{y:,.2f} '+unit+'<extra>%{fullData.name}</extra>'))
    if peak and 'predicted_demand_mw' in frame:
        v=frame.predicted_demand_mw; pos=int(np.argmax(v.to_numpy()))
        fig.add_trace(go.Scatter(x=[x[pos]],y=[v.iloc[pos]],mode='markers',name='Forecast peak',marker=dict(size=11,color=AMBER,line=dict(width=3,color='#fff0c2'))))
    fig.update_layout(template='plotly_dark',height=height,paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='#0e141c',
        font=dict(family='Segoe UI, sans-serif',color='#95a4b8',size=12),hovermode='x unified',
        margin=dict(l=12,r=15,t=45,b=10),legend=dict(orientation='h',y=1.15,x=0),
        title=dict(text=title,font=dict(size=13)),yaxis_title=unit,xaxis_title='Asia/Kolkata (IST)')
    fig.update_xaxes(gridcolor='#1d2734',zeroline=False)
    fig.update_yaxes(gridcolor='#1d2734',zeroline=False,rangemode='tozero')
    st.plotly_chart(fig,width='stretch',config={'displaylogo':False})


def curve_result(curve,summ):
    s=summ.iloc[0]
    section('Summary Calculated from the Five-Minute Curve',f'{s.date} · 288 five-minute intervals · Asia/Kolkata')
    values=[('Peak demand',f'{s.peak_mw:,.2f}','MW','Highest predicted five-minute load',AMBER),
        ('Expected peak time',pd.Timestamp(s.peak_time_ist).strftime('%H:%M'),'IST','Time of the predicted maximum',BLUE),
        ('Daily energy',f'{s.energy_mu:,.3f}','MU','Integrated over the full 24 hours',GREEN),
        ('Load factor','N/A' if pd.isna(s.load_factor_percent) else f'{s.load_factor_percent:.2f}','%','Average demand / peak demand',PURPLE)]
    for col,args in zip(st.columns(4),values):
        with col:kpi(*args)
    with st.container(border=True):
        chart(curve,'MW',height=410,peak=True)
        a,b=st.tabs(['Forecast values','Calculation details'])
        with a:st.dataframe(curve,width='stretch',height=240)
        with b:st.caption('Daily energy (MU) = sum of predicted MW × (5 / 60) / 1,000. Load factor (%) = mean predicted MW / maximum predicted MW × 100. Zero peak returns N/A.')
    a,b,_=st.columns([1,1,2])
    a.download_button('↓ Download demand curve',curve.to_csv(),'NeuralGrid_curve.csv','text/csv',width='stretch')
    b.download_button('↓ Download summary',summ.to_csv(index=False),'NeuralGrid_summary.csv','text/csv',width='stretch')


def overview(dataset,local,read_frame,ng,models,go_to):
    try:
        daily=dataset('daily'); peak=pd.to_numeric(daily.peak_demand_met_mw,errors='coerce'); energy=pd.to_numeric(daily.energy_met_mu,errors='coerce')
        latest=peak.last_valid_index(); last_energy=energy.last_valid_index()
        vals=[('Latest daily peak',f'{peak.loc[latest]:,.0f}','MW',f'Observed {latest:%d %b %Y}',AMBER),
              ('Latest daily energy',f'{energy.loc[last_energy]:,.2f}','MU',f'Observed {last_energy:%d %b %Y}',BLUE),
              ('Daily peak observations',f'{peak.notna().sum():,}','','Nonmissing actual labels',GREEN),
              ('Models available',f'{len(models)} / 4','','Saved XGBoost models',PURPLE)]
        for col,args in zip(st.columns(4),vals):
            with col:kpi(*args)
        a,b=st.columns([1.9,1],gap='large')
        with a:
            with st.container(border=True):
                section('Delhi demand history','Actual daily observations — no forecast values in this chart')
                c1,c2=st.columns(2)
                target=c1.selectbox('Measure',['Daily peak (MW)','Daily energy (MU)'],label_visibility='collapsed')
                window=c2.selectbox('History window',['Last 90 days','Last year','Full history'],label_visibility='collapsed')
                col='peak_demand_met_mw' if target.startswith('Daily peak') else 'energy_met_mu'
                f=daily[[col]].apply(pd.to_numeric,errors='coerce'); last=f[col].last_valid_index(); f=f.loc[:last]
                if window!='Full history':f=f.loc[last-pd.Timedelta(days=89 if window=='Last 90 days' else 364):]
                chart(f,'MW' if col.startswith('peak') else 'MU',height=340)
        with b:
            with st.container(border=True):
                section('Your forecasting workspace','Start with the included demonstration')
                st.markdown('<span class="ng-tag ng-tag-amber">SYNTHETIC DEMONSTRATION</span>',unsafe_allow_html=True)
                st.markdown('#### A full day, every five minutes')
                st.write('Explore the saved 7 November 2026 forecast, then recompute it with your trained model.')
                st.button('Open Forecast Lab →',on_click=go_to,args=('Forecast Lab',),type='primary',width='stretch')
                st.markdown('<div class="ng-rule"></div>',unsafe_allow_html=True)
                age=(pd.Timestamp.now(tz=ng.TZ).normalize()-latest.normalize()).days
                st.caption(f'Daily demand ends {latest:%d %B %Y} ({age} days ago). Live forecasts require newer actual demand and forecast weather.')
                st.button('Explore data coverage →',on_click=go_to,args=('Data Explorer',),width='stretch')
        section('Saved forecast preview','Synthetic Demo — 7 November 2026 · not a live forecast')
        c=read_frame(local('reports','NeuralGrid_synthetic_demo_2026-11-07_curve.csv'),'5min',ng.TZ)
        s=ng.summary(c,'saved synthetic demonstration').iloc[0]
        a,b=st.columns([2.4,1],gap='large')
        with a:
            with st.container(border=True):chart(c,'MW',height=300,peak=True)
        with b:
            kpi('Demo peak',f'{s.peak_mw:,.2f}','MW',f'Expected at {pd.Timestamp(s.peak_time_ist):%H:%M} IST')
            kpi('Demo energy',f'{s.energy_mu:,.3f}','MU','Calculated from the saved curve',GREEN)
    except Exception as e:st.error(str(e))


def explorer(dataset,local,ng):
    labels={'Daily demand & weather':'daily','Five-minute demand':'curve','Daily weather coverage':'weather'}
    key=labels[st.selectbox('Choose dataset',list(labels))]
    try:
        f=dataset(key); num=ng.numeric(f.select_dtypes(include='number'))
        if key=='curve':
            s=ng.demand(f);num=s.to_frame();unit='MW'
        else:
            candidates=[v[0] for v in ng.TARGETS.values()] if key=='daily' else [c for c in num if 'temp' in c]
            selected=st.selectbox('Target / weather field',[c for c in candidates if c in num])
            s=num[selected];unit='MU' if selected=='energy_met_mu' else 'MW' if selected=='peak_demand_met_mw' else '°C'
        latest=s.last_valid_index();missing=s.index[s.isna()]
        for col,args in zip(st.columns(4),[('Grid rows',f'{len(f):,}','','Missing intervals preserved',AMBER),('Observed values',f'{s.notna().sum():,}','','Selected field',BLUE),('Missing values',f'{len(missing):,}','','Not imputed',PURPLE),('Latest nonmissing',latest.strftime('%d %b %Y') if latest is not None else 'None','','Demand and weather tracked separately',GREEN)]):
            with col:kpi(*args)
        a,b,c,d=st.tabs(['Explore observations','Coverage & gaps','Weather relationship','Documentation'])
        with a:
            selected_range=st.date_input('Date range',(max(f.index.min().date(),f.index.max().date()-pd.Timedelta(days=89)),f.index.max().date()),min_value=f.index.min().date(),max_value=f.index.max().date())
            if len(selected_range)==2:
                view=s.loc[str(selected_range[0]):str(selected_range[1])].to_frame()
                if len(view)>5000:
                    chart(view.resample('D').mean(),unit);st.caption('Chart shows daily means for this large selection. Download retains original intervals.')
                else:chart(view,unit)
                st.dataframe(view,width='stretch',height=260)
                st.download_button('↓ Download selection',view.to_csv(),'NeuralGrid_data_selection.csv','text/csv')
        with b:
            section('Exact missing intervals','Gaps remain missing; they are never compressed into adjacent observations.')
            st.text(ng.intervals(missing,ng.STEP if key=='curve' else ng.DAY) or 'No missing intervals in this field.')
            section('Independent target freshness')
            daily=dataset('daily')
            st.dataframe(pd.DataFrame([{'Target':label,'Latest actual':str(pd.to_numeric(daily[col],errors='coerce').last_valid_index())} for label,col in [('Daily peak','peak_demand_met_mw'),('Daily energy','energy_met_mu')]]),hide_index=True)
            section('Prepared dataset cross-checks','Compared against integrated targets; never appended as duplicate labels.')
            for task,(target,_) in ng.TARGETS.items():
                p=dataset(task);alias='target_peak_demand_mw' if task=='peak' else 'target_energy_met_mu'
                pair=pd.concat([pd.to_numeric(daily[target],errors='coerce'),pd.to_numeric(p[target if target in p else alias],errors='coerce')],axis=1).dropna()
                st.write(f'{task.title()}: {len(pair):,} overlapping labels · {int((~np.isclose(pair.iloc[:,0],pair.iloc[:,1])).sum())} differences')
        with c:
            section('Temperature and demand','Observed association only — this does not establish a causal effect.')
            daily=dataset('daily');v=daily[['temp_mean_c','peak_demand_met_mw']].apply(pd.to_numeric,errors='coerce').dropna()
            fig=go.Figure(go.Scattergl(x=v.temp_mean_c,y=v.peak_demand_met_mw,mode='markers',marker=dict(size=5,color=v.index.month,colorscale='Teal',opacity=.5),hovertemplate='%{x:.1f} °C<br>%{y:,.0f} MW<extra></extra>'))
            fig.update_layout(template='plotly_dark',paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='#0e141c',height=400,xaxis_title='Daily mean temperature (°C)',yaxis_title='Observed daily peak (MW)')
            st.plotly_chart(fig,width='stretch');st.caption(f'{len(v):,} paired observations. Missing target labels are excluded.')
        with d:
            for name in ['DelhiGridAI_DATASET_README.txt','DelhiGridAI_Data_Dictionary.csv','DelhiGridAI_Data_Quality_Report.json']:
                with st.expander(name):st.text(local('data',name).decode('utf-8-sig'))
    except Exception as e:st.error(str(e))


def evaluation(local,read_frame,ng):
    try:
        metrics=ng.read_csv(local('reports','NeuralGrid_real_test_metrics.csv'))
        labels={'Five-minute demand':'five_minute_demand','Curve-derived peak':'curve_derived_peak','Curve-derived energy':'curve_derived_energy','Separate daily peak':'separate_daily_peak','Separate daily energy':'separate_daily_energy'}
        st.markdown('<span class="ng-tag ng-tag-blue">OBSERVED-WEATHER BACKTEST</span>',unsafe_allow_html=True)
        st.caption('Recorded target-day weather was used as a forecast proxy. These metrics do not include real forecast-weather errors.')
        task=labels[st.selectbox('Evaluation task',list(labels))]
        rows=metrics.loc[metrics.task==task].copy()
        if rows.empty:raise ValueError('No exported metrics for this task.')
        model_row=rows.loc[rows.method=='weather_xgb'].iloc[0];unit=str(model_row.unit)
        for col,args in zip(st.columns(4),[('Mean absolute error',f'{model_row.mae:,.2f}',unit,'Weather-aware XGBoost',AMBER),('Root mean squared error',f'{model_row.rmse:,.2f}',unit,'Larger errors receive more weight',BLUE),('MAPE',f'{model_row.mape_percent:.2f}','%','Error percentage, not accuracy',PURPLE),('Test samples',f'{int(model_row.n):,}','','Common evaluated observations',GREEN)]):
            with col:kpi(*args)
        if task.startswith('curve_'):st.warning('Only four complete common test days support these curve-derived metrics. Treat this as a limited comparison.')
        elif task.startswith('separate_'):st.info('Separate daily models were evaluated on 309 days over a different period from the curve model.')
        a,b=st.tabs(['Prediction comparison','Methods & metrics'])
        with a:
            name='NeuralGrid_real_test_curve_predictions.csv' if task.startswith(('five_','curve_')) else f'NeuralGrid_real_test_daily_{task.split("_")[-1]}_predictions.csv'
            f=ng.numeric(read_frame(local('reports',name),'5min' if task.startswith(('five_','curve_')) else 'D',ng.TZ));f=f.loc[f.actual.notna()]
            if task.startswith('curve_'):
                common=f.dropna();g=common.groupby(common.index.normalize());dates=g.size().loc[lambda s:s==288].index
                f=(g.max() if task.endswith('peak') else g.sum()*(5/60)/1000).reindex(dates)
            if task=='five_minute_demand':
                days=f.index.normalize().unique();day=st.selectbox('Observed test date',[x.date() for x in days],index=len(days)-2 if len(days)>1 else 0)
                f=f.loc[str(day)]
            methods=st.multiselect('Show series',list(f),default=[c for c in ['actual','weather_xgb'] if c in f],format_func=lambda x:x.replace('_',' ').title())
            if methods:chart(f[methods],unit,markers=task!='five_minute_demand',height=420)
            st.caption(f'{len(f):,} displayed observations · {f.index.min()} to {f.index.max()}')
        with b:
            shown=rows[['method','mae','rmse','mape_percent','n']].rename(columns={'method':'Method','mae':f'MAE ({unit})','rmse':f'RMSE ({unit})','mape_percent':'MAPE (%)','n':'Samples'})
            st.dataframe(shown,hide_index=True,width='stretch')
            st.download_button('↓ Download all evaluation metrics',metrics.to_csv(index=False),'NeuralGrid_real_test_metrics.csv','text/csv')
            section('How to read these results')
            st.write('Lower MAE, RMSE and MAPE indicate smaller errors. Each task retains its own units and test sample. No accuracy percentage is derived from MAPE.')
    except Exception as e:st.error(str(e))
