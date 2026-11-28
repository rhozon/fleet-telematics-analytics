# Fleet telematics: driving behaviour, fuel, maintenance and an in-cab camera

Four questions a connected-fleet operator asks, answered on public data:

1. **Which driving habits cost fuel**, once the vehicle, the road, the weather and the month are taken
   out, and what they are worth in reais a month at the diesel price of the ANP survey.
2. **Which trucks should go to the workshop**, with an alert threshold chosen on the cost of a missed
   failure versus an early inspection.
3. **What a small camera model can see on the device**: a distracted-driving classifier exported to
   ONNX int8, with its latency and a labelling loop.
4. **How big a coaching trial must be** to detect a 3% to 5% fuel saving when branches, not drivers,
   are randomised.

Case study page, with an interactive app (savings simulator, trip viewer, alert threshold, the camera
model running in the browser, trial planner):
<https://rhozon.github.io/portfolio/fleet-telematics.html>

## Data

| Source | What | Licence |
|---|---|---|
| [Vehicle Energy Dataset](https://github.com/gsoh/VED) (Oh, LeBlanc and Peng) | 22.4 million OBD-II samples of 383 cars, Ann Arbor, Nov 2017 to Nov 2018 | Apache-2.0 |
| [SCANIA Component X](https://doi.org/10.5878/jvb5-d390) (Scania CV AB, SND) | Operational readouts of 23,550 trucks, repair times, validation labels (IDA 2024 Industrial Challenge) | CC BY 4.0 |
| [Driver Behavior Image Dataset](https://doi.org/10.17632/6y3g6vs2k4.2) (Sahin Afridi et al., Mendeley Data) | 464 in-cab photos, five classes | CC BY 4.0 |
| [ANP, Levantamento de Preços de Combustíveis](https://www.gov.br/anp/pt-br/assuntos/precos-e-defesa-da-concorrencia/precos/levantamento-de-precos-de-combustiveis-ultimas-semanas-pesquisadas) | Weekly retail price of diesel S10 by state | Brazilian open government data |

The data are not in the repository. `tests/data` holds a small VED sample (9 trips, Apache-2.0) and a
synthetic trip with known answers. Paths: `FLEET_DATA` (raw files, default `C:/Users/rodri/data`),
`FLEET_WORK` (Parquet, DuckDB, models), `FLEET_MLFLOW` (tracking URI, default a SQLite file).

## Method

| Part | Where | What |
|---|---|---|
| Ingestion | `fleet/ved.py` | CSV to Parquet with DuckDB (explicit schema; `NaN` text to null) |
| Transformations | `dbt/models/*.sql` (dbt-duckdb) | Fuel from mass air flow and fuel trims; sample increments; acceleration over 1.5 to 3 s; harsh events counted at onset; idling, speeding; road class of ~220 m GPS cells from median speed; one row per trip |
| Same, on Spark | `spark/trip_features_spark.py` | Trip totals in PySpark; `tests/test_spark.py` checks they equal dbt's |
| Behaviour vs condition | `fleet/drive.py` | L/100 km on harsh braking, harsh launches, idling, speeding and speed variability, with car and month fixed effects and controls (temperature, road mix, distance, speed, stops); errors clustered by car |
| Prediction | `fleet/drive.py` | LightGBM trained Nov 2017 to Jul 2018, scored Aug to Nov 2018, against the car's own mean and the panel; SHAP |
| Maintenance | `fleet/scania.py` | Counters, rates per unit of time in use and recent change; binary LightGBM for failure within 48 time units, folds grouped by truck; threshold chosen on training trucks cut at a random readout, minimising the challenge's cost matrix |
| Camera | `fleet/camera.py` | MobileNetV2 (ImageNet weights) fine-tuned in PyTorch; split by capture block (no driver id in the data); ONNX export, static int8 quantization; latency |
| Labelling | `labeling/` | Label Studio interface; uncertainty sampling (margin) writing the next batch as Label Studio tasks |
| Coaching trial | `fleet/experiment.py` | Power of a branch-randomised trial; branches and weeks for 80% power |
| Savings | `fleet/savings.py` | Consumption and diesel cost of a fleet under a driving profile |
| Site app | `app/core.js` | JavaScript port of `savings.py`, `experiment.py` and the alert cost; `tests/test_js_port.py` runs it under Node against Python |
| Tracking | `fleet/cli.py` | MLflow runs for the fuel model, the maintenance model and the camera model |

## Results (from `results/`)

**Fuel.** 10,577 trips of 194 petrol cars (at least 2 km and 3 minutes, fuel on 90% of samples), 10.2
L/100 km on average. Within the same car and month (relative to the mean):

| Habit | Effect per unit | Per 10 units |
|---|---|---|
| Harsh braking per 100 km | +0.0052 L/100 km (t = 7.7) | +0.5% |
| Harsh launches per 100 km | +0.0035 L/100 km (t = 4.7) | +0.3% |
| Idling share of time | +2.60 L/100 km (t = 4.2) | +2.6% per 10 points |
| Share of moving time above 113 km/h | +4.10 L/100 km (t = 9.3) | +4.0% per 10 points |

From the 90th percentile of the fleet to the median: about 9.8% less fuel. Out of time (2,029 trips,
Aug to Nov 2018), mean absolute error: LightGBM 0.80, panel 0.96, car's own mean 1.43 L/100 km.

**Maintenance** (5,046 validation trucks, 136 with a failure ahead; cost in the challenge's units):

| Policy | Cost |
|---|---|
| Never alert | 57,400 |
| Alert every truck | 49,566 |
| Expected-cost decision on the 5-class model | 46,773 |
| **Alert if P(failure within 48) >= 0.180 (chosen on training data)** | **39,629** |
| Best threshold in hindsight (0.185) | 39,249 |

AUC 0.79 on held-out training trucks cut at random readouts, 0.64 on validation.

**Camera** (five-fold cross-validation grouped by capture block, 20 blocks): accuracy
29%, macro F1 0.32, against 33% for the most common class: the model does not generalise to
unseen sessions. Each class was shot in its own sessions, so the scene gives the class away; a linear
probe on ImageNet features gets 51% with random folds and 15% with block folds. Recall:
safe driving 27%; turning 8%; talking phone 56%; texting phone 19%; other activities 37%. The pipeline (export, int8, latency, browser, labelling loop) is the deliverable here. The exported
model is the fold model whose held-out blocks cover every class; on its 93 held-out images,
float32 27% and int8 26% right, 92% agreement. int8 file 2.6 MB (float32
8.9 MB); latency on one CPU thread 21.0 ms (float32 24.7 ms).

**Trial size.** 15 trucks per branch, 8 weeks, week-to-week CV 10%, between-truck CV 12.8% (both from
VED), ICC 0.1, 80% power: 17 branches per arm for a 5% saving, 27 for 4%, 48 for 3%.

## Limits

Cars, not trucks: the fuel effects are applied to trucks as percentages, an order of magnitude only.
Fuel is computed from air flow. Scania's variables are anonymised and the challenge warns that repair
and readout frequencies may have been altered. The image set has posed photos, few drivers, no
drowsiness class and no driver id; a driver whose photos straddle two capture blocks can appear on
both sides of the split.

## How to run

```bash
pip install -e ".[dev,ml]"     # Python 3.12; Java 17 for the Spark test, Node for the JS port test
pytest -v
python -m fleet.cli ved        # VED to Parquet, then dbt build (dbt/)
python -m fleet.cli drive
python -m fleet.cli scania
python -m fleet.cli camera     # --epochs 6 --aug 4
python -m fleet.cli anp
python -m fleet.cli export     # results/site.json and example images for the page
mlflow ui --backend-store-uri sqlite:///<FLEET_DATA>/fleet-mlflow/mlflow.db
```

## Licence

MIT for the code. The data keep their own licences (table above).
