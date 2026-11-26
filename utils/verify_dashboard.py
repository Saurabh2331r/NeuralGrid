from pathlib import Path
from streamlit.testing.v1 import AppTest
app=AppTest.from_file(str(Path(__file__).resolve().parents[1]/'app.py'),default_timeout=180).run()
def check(label):
 assert not app.exception,[(e.message,e.stack_trace) for e in app.exception]
 assert not app.error,[e.value for e in app.error]
 print('PASS',label,flush=True)
check('Original Overview')
assert app.sidebar.radio[0].options==['◉   Overview','⚡   Forecast Lab','✦   Festival Calendar','≋   Weather Impact'],app.sidebar.radio[0].options
app.sidebar.radio[0].set_value('Forecast Lab').run();check('Original Forecast Lab')
app.button(key='generate_daily_forecast').click().run();check('Daily prediction')
assert len(app.session_state['daily_forecast_result'])==1
print(app.session_state['daily_forecast_result'].to_string(index=False),flush=True)
app.selectbox(key='daily_forecast_horizon').set_value(7).run();assert 'daily_forecast_result' not in app.session_state
app.checkbox(key='daily_manual_weather_toggle').check().run();check('Original manual controls')
print('manual',[(x.key,x.label) for x in app.number_input],flush=True)
app.button(key='generate_daily_forecast').click().run();check('Seven-day manual prediction')
assert len(app.session_state['daily_forecast_result'])==7
app.number_input[0].set_value(30.).run();assert 'daily_forecast_result' not in app.session_state
app.sidebar.radio[0].set_value('Festival Calendar').run();check('Original Festival Calendar')
next(x for x in app.button if x.label=='Generate festival forecast').click().run();check('Festival predictions')
assert 'festival_forecast' in app.session_state
app.sidebar.radio[0].set_value('Weather Impact').run();check('Original Weather Impact')
app.sidebar.radio[0].set_value('Forecast Lab').run();app.radio[0].set_value('Short-term curve').run()
assert not app.exception
if not (Path(__file__).resolve().parents[1]/'models/delhigrid_5min_bundle.joblib').exists():
 assert any('delhigrid_5min_bundle.joblib' in x.value for x in app.error)
print('PASS missing original intraday artifact is identified; no fake JSON substitution',flush=True)
