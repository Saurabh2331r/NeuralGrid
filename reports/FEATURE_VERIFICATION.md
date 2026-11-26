# Original-interface restoration: verification

Source: supplied app(9).py, reused directly as the application presentation.
The displayed name is NeuralGrid. Data Explorer and Model Evaluation are absent
from navigation. Original buttons, labels, control ordering, tabs and layout are
preserved. Model-path/input-schema text and factual availability messages are
corrected where necessary for the actual supplied artifacts.

## Executed checks in this environment

- Compared all st.button/form_submit_button literal labels and counts with the
  attachment: identical, including Generate daily forecast and Generate festival
  forecast. Original short-term controls and button remain in their original branch.
- Streamlit AppTest: Overview, Forecast Lab, nine manual weather controls,
  Festival Calendar and Weather Impact all rendered without application exceptions.
- Daily forecast returned actual saved-model results. Example 2026-11-07 with
  default monthly weather: peak 3422.000732 MW; energy 67.515465 MU. These are scenario
  predictions, not actual observations. The model used 38 estimated bridge dates
  after the latest actual 2026-09-29.
- Seven-day manual daily scenario returned seven rows and both target outputs.
- Changing horizon or manual temperature removed the previous result.
- Festival button returned the festival-window predictions.
- Missing original intraday bundle produced the exact missing filename; no silent
  substitution with a differently trained model.
- Saved JSON verification: four models loaded, model feature order matched metadata,
  288-slot synthetic curve reproduced exported predictions, formulas and isolation
  checks passed. This checks the JSON inference core; it does not validate missing
  legacy intraday artifacts.
- Python syntax compilation.

## Not executed / unresolved

- The original 12-point next-hour and 24/168-point hourly workflows cannot run until
  models/delhigrid_5min_bundle.joblib and models/delhigrid_hourly_bundle.joblib are
  supplied. The available phase-3 direct-horizon artifacts are different contracts,
  not these recursive bundles. No inference or compatibility claim is made for
  absent models.
- Recent actual demand is needed for live intraday forecasting; bundled actual
  five-minute observations end in December 2024.
- Windows execution and pixel-level browser rendering need local confirmation.
  The environment's browser process is blocked by socket restrictions; automated
  Streamlit interaction tests do not establish pixel-identical rendering.
- Recursive long-horizon scenarios are not validated by the original observed-weather
  test metrics. Original models and exported evaluation artifacts were not retrained
  or edited.

## Changed files

- app.py: original UI, NeuralGrid name, daily JSON model paths, freshness corrections,
  source-cache invalidation, input/result validation and clear legacy-model blocker.
- utils/daily_forecasting.py: original app API backed by cached saved JSON models.
- utils/forecasting.py: original recursive-bundle helper; strict demand CSV ingestion
  preserves missing intervals and rejects conflicting/off-grid readings.
- utils/reference_state.py: nonmissing-target freshness and stale-result clearing.
- utils/verify_dashboard.py: tests for this exact interface revision.
- README.md and this report.

Local verification: stop older servers, copy ALL replacement files (not app.py alone),
run .\run_neuralgrid.bat, and open its printed URL. Test Daily hybrid with default
weather and then with a manual temperature change. Test Festival Calendar. Supply
the two missing original model bundles before testing the original intraday branch.
