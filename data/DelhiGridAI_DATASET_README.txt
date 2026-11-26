DELHIGRIDAI — INTEGRATED DAILY DEMAND & WEATHER DATASET

CONTENTS
1. DelhiGridAI_Integrated_Daily_Dataset_Detailed.csv
   Complete daily calendar from 2021-01-01 through 2026-10-24. Includes Delhi demand variables, daily weather summaries, calendar features, past-only demand lags and rolling statistics, and data/model-readiness flags.

2. DelhiGridAI_Modeling_Peak_Demand.csv
   Supervised learning table for predicting daily peak demand (MW). Target column: target_peak_demand_mw. All selected feature values are populated.

3. DelhiGridAI_Modeling_Daily_Energy.csv
   Supervised learning table for predicting daily energy met (MU). Target column: target_energy_met_mu. All selected feature values are populated.

4. DelhiGridAI_Weather_Daily_History.csv
   Daily weather summaries for the full available weather period, including dates after the demand source stops.

5. DelhiGridAI_Data_Dictionary.csv
   Column definitions, units/values, roles and notes.

6. DelhiGridAI_Data_Quality_Report.json
   Machine-readable source details, coverage, row counts, quality checks and modelling notes.

SOURCE & COVERAGE
- Demand source: study3_states(1).csv; Delhi rows only. Daily demand coverage in the overlap: 2021-01-01 to 2026-09-29.
- Weather source: open-meteo-28.58N77.19E214m(1).csv; hourly weather converted to daily features, timezone Asia/Kolkata. Coverage: 2021-01-01 to 2026-10-24.
- The integrated calendar contains 2,123 daily rows. It contains 2,082 Delhi demand records and 41 dates without a demand record. Missing demand is left blank; no demand values were fabricated or interpolated.
- There are 2,123 complete weather days, each with 24 hourly observations.

FEATURE ENGINEERING
- Calendar: year, quarter, month, day, weekday, week number, weekend/month-boundary flags and cyclical sine/cosine encodings.
- Weather: daily mean/min/max/range temperature, dew point, humidity, wind speed, pressure, circular wind direction encoding, precipitation total, cloud cover mean and shortwave radiation sum.
- Demand history: exact calendar-day lags (1, 2, 3, 7, 14, 28 days) and rolling means/standard deviations (7, 14, 28 days). Rolling features use only previous dates, never the current date.
- Model CSVs contain weather/calendar features and historical demand lags. Same-day demand-side operational variables are excluded to avoid target leakage. Rows are retained only when the target and every selected feature are present.

IMPORTANT LIMITATION
The provided Delhi demand data ends on 2026-09-29. Weather continues to 2026-10-24, but there is no demand target after 2026-09-29 in the supplied file. For current operational forecasts, obtain newer daily demand observations. For future dates, use weather forecast inputs when available; historical weather or climatology must not be described as an actual forecast.

TARGET DEFINITIONS
- target_peak_demand_mw: maximum demand met, in MW, based on the source field max_demand_met_mw.
- target_energy_met_mu: daily energy met, in MU, based on the source field energy_met_mu.

HOLIDAYS
No holiday variable is included because an official India/Delhi holiday calendar was not part of the supplied source files.
