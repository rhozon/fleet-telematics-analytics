# Fleet telematics: driving behaviour, fuel, maintenance and an in-cab camera

Four questions a connected-fleet operator asks, answered on public data:

1. **Which driving habits cost fuel**, once the vehicle, the road, the weather and the month are taken
   out, and what they are worth in reais a month at the diesel price of the ANP survey.
2. **Which trucks should go to the workshop**, with an alert threshold chosen on the cost of a missed
   failure versus an early inspection.
3. **Whether a small camera model can raise a drowsiness alarm on the device**: an eye-state
   classifier tested on people and on a camera it never saw, turned into PERCLOS, exported to ONNX
   int8 and run in the browser.
4. **How big a coaching trial must be** to detect a 3% to 5% fuel saving when branches, not drivers,
   are randomised.

Case study page, with an interactive app (savings simulator, trip viewer, alert threshold, the eye
model and a PERCLOS simulator in the browser, trial planner):
<https://rhozon.github.io/portfolio/fleet-telematics.html>

## Data

| Source | What | Licence |
|---|---|---|
| [Vehicle Energy Dataset](https://github.com/gsoh/VED) (Oh, LeBlanc and Peng) | 22.4 million OBD-II samples of 383 cars, Ann Arbor, Nov 2017 to Nov 2018 | Apache-2.0 |
| [SCANIA Component X](https://doi.org/10.5878/jvb5-d390) (Scania CV AB, SND) | Operational readouts of 23,550 trucks, repair times, validation labels (IDA 2024 Industrial Challenge) | CC BY 4.0 |
| [MRL Eye Dataset](https://mrl.cs.vsb.cz/eyedataset.html) (Fusek, 2018) | 84,898 infrared eye images of 37 people, open or closed, with glasses, reflections, lighting and sensor | Public; cite the paper (no licence stated; images not redistributed here) |
| [Annotated Drowsiness Detection Dataset, Raspberry Pi 5](https://doi.org/10.17632/chvz7vh2dc.1) (Isworo and Liawatimena, Mendeley Data) | Visible-light face frames of 3 people with every eye boxed and labelled | CC BY 4.0 |
| [Driver Behavior Image Dataset](https://doi.org/10.17632/6y3g6vs2k4.2) (Sahin Afridi et al., Mendeley Data) | 464 in-cab photos, five classes (first version of the camera module) | CC BY 4.0 |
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
| Eye state | `fleet/eyes.py` | Small CNN (about 60 thousand weights) on 48 x 48 grey crops; five folds grouped by person; pixel logistic-regression baseline on the same folds and on random folds; error rates per person; ONNX export, static int8 quantization; latency |
| PERCLOS | `fleet/eyes.py` | Rolling share of closed frames; measured = p TPR + (1 - p) FPR and its inverse; synthetic blink and microsleep streams |
| Another camera | `fleet/cli.py eyes-cross` | The int8 model on the Raspberry Pi eye boxes; crop size and threshold chosen on the dataset's training frames, results on its testing frames |
| Camera, first version | `fleet/camera.py` | MobileNetV2 on distraction photos, split by capture block; kept as the record of why the splits matter |
| Labelling | `labeling/` | Label Studio interface; uncertainty sampling (margin) writing the next batch as Label Studio tasks |
| Coaching trial | `fleet/experiment.py` | Power of a branch-randomised trial; branches and weeks for 80% power |
| Savings | `fleet/savings.py` | Consumption and diesel cost of a fleet under a driving profile |
| Site app | `app/core.js` | JavaScript port of `savings.py`, `experiment.py`, the alert cost and PERCLOS; `tests/test_js_port.py` runs it under Node against Python |
| Tracking | `fleet/cli.py` | MLflow runs for the fuel model, the maintenance model and the eye model |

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

**Eye state** (five folds grouped by person, 37 people, 84,898 images): accuracy 95.1%, AUC
0.989, closed eyes caught 95.0%, open eyes called closed 4.7%. Pixel logistic regression: 87.0%
(AUC 0.929) by person, 91.8% on random folds. Open eyes called closed: 2.5% without glasses,
12.2% with; 3.3% without reflections, 10.9% with strong ones. Per person (25 people with at
least 100 images of each state): median 1.8%, worst tenth 24%; a true PERCLOS of 10% reads as
8.3% to 30.7% (10th to 90th percentile of people). int8 file 73 KB (float 244 KB),
99.85% agreement with float, 0.17 ms per eye on one CPU thread.

**Another camera** (Raspberry Pi 5, visible light; 49 closed and 225 open eyes in the testing frames):
AUC 0.987. At the default threshold 0.5, closed eyes caught 63%, false alarms 0.4%; at the
threshold chosen on the training frames, 90% and 3.6%. A true PERCLOS of 10% reads as 6.7% and
12.2%. The tight eye box is the best crop (AUC 0.90 at 2.4 times the box).

**Camera, first version** (distraction photos, folds grouped by capture block): 29% accuracy against
33% for the most common class; a linear probe gets 51% with random folds and 15% with block folds,
because each class was shot in its own sessions.

**Trial size.** 15 trucks per branch, 8 weeks, week-to-week CV 10%, between-truck CV 12.8% (both from
VED), ICC 0.1, 80% power: 17 branches per arm for a 5% saving, 27 for 4%, 48 for 3%.

## Limits

Cars, not trucks: the fuel effects are applied to trucks as percentages, an order of magnitude only.
Fuel is computed from air flow. Scania's variables are anonymised and the challenge warns that repair
and readout frequencies may have been altered. The eye model was trained on 37 people, mostly men,
in infrared; the second camera has three people. PERCLOS from eye state alone does not see head nods
or yawns, and the simulator's blinks and microsleeps are synthetic.

## How to run

```bash
pip install -e ".[dev,ml]"     # Python 3.12; Java 17 for the Spark test, Node for the JS port test
pytest -v
python -m fleet.cli ved        # VED to Parquet, then dbt build (dbt/)
python -m fleet.cli drive
python -m fleet.cli scania
python -m fleet.cli eyes       # --epochs 5 --max-train 25000 (MRL zip in FLEET_DATA/mrl-eye)
python -m fleet.cli eyes-cross # Raspberry Pi files in FLEET_DATA/rpi-drowsiness
python -m fleet.cli camera     # first version: --epochs 6 --aug 4
python -m fleet.cli anp
python -m fleet.cli export     # results/site.json for the page
mlflow ui --backend-store-uri sqlite:///<FLEET_DATA>/fleet-mlflow/mlflow.db
```

## Licence

MIT for the code. The data keep their own licences (table above).
