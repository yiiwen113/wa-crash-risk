# WA Road · Crash severity and hotspot analysis

**If a team could review 2,736 crash reports, which model would find the most serious cases?** This project follows 132,880 Western Australian crash reports from the Main Roads WA API to a Streamlit app. It compares severity models under the same review budget and tests whether a learned hotspot ranking beats a simple historical average.

[Run the app](#run-the-app) · [Model comparison](notebooks/11_model_comparison.ipynb) · [Model explanations](notebooks/12_explainable_ai.ipynb) · [Hotspot replay](notebooks/13_hotspot_backtest.ipynb) · [Reproduction guide](docs/methods.md)

![Model scores by hour at the William St grid centre in Perth. Both models score this hypothetical report higher at 03:00 than at 16:00.](docs/hourly-scores.png)

The models estimate severity **given that a crash has been reported**. The scores are uncalibrated. Estimating the probability of a crash on a trip would also require exposure data such as traffic volumes.

## What the backtests showed

In the 2025 test year, 1,459 of 27,919 reports carried a Fatal or Hospital (F/H) label. A model that never flagged a report would achieve 94.77% accuracy and miss every F/H case. I therefore compared average precision (AP) across the full ranking and counted detections at a fixed workload.

| 2025 severity model | AP | F/H cases found | Precision | Recall |
|---|---:|---:|---:|---:|
| Original gradient boosting | 0.1380 | 475 | 17.36% | 32.56% |
| Boosting with updated training years | 0.1347 | 475 | 17.36% | 32.56% |
| Boosting with prior local reports | 0.1453 | **494** | **18.06%** | **33.86%** |
| Random forest with prior local reports | **0.1480** | 493 | 18.02% | 33.79% |

- **The best ranking and the best shortlist differed.** Random forest led on AP. Spatial boosting found one more F/H case at 2,736 reviews. The forest's paired weekly bootstrap interval for the AP change against the original model included zero.
- **The improvement varied by location.** The forest found 68 cases the original model missed and lost 50 it had found. The net change was +21 away from intersections and −3 at intersections. [Subgroup results](data/processed/severity_lab/subgroups.csv)
- **A simple baseline won the hotspot test.** The 100 cells selected by the two-year mean covered 7,194 reports in 2025. Poisson regression covered 7,025. I kept the mean on the main map and labelled the 2027 lists as planning scenarios. [Compare seven review budgets](docs/hotspot-replay.png)

## Run the app

Use Python 3.12 from the repository root. The app includes its fitted trees and derived dashboard inputs. No API key, raw CSV or training run is required.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
sh start.sh
```

Open the local address printed in the terminal. On Windows, activate the environment with `.venv\Scripts\Activate.ps1` and run `python -m streamlit run dashboard_ml/app.py`. The optional street tiles on the hotspot map need an internet connection.

### A one-minute walkthrough

1. **ML Playground** — Start at the William St grid centre on 20 June 2025. Save the 16:00 scenario, then change the time to 03:00. Inspect each model's score change, grouped Shapley contributions and hourly curve.
2. **Model comparison** — Move the review limit from 2,736 to 500. Check how the advantage changes as the list gets shorter.
3. **Explain a prediction** — Compare a detection with a missed case. The gallery deliberately balances 96 examples. Use the complete test-set metrics to assess overall performance.
4. **Hotspot backtest** — Compare the 2025 replay, then inspect the 20 cells unique to each model's 2027 top 100.

## Repository guide

| Area | Start here |
|---|---|
| API and quality checks | [Paginated downloader](src/download_crashes.py), [audit](notebooks/02_data_audit_extended.ipynb), [cleaning](notebooks/03_data_cleaning.ipynb) |
| Exploration and modelling | [EDA](notebooks/04_eda.ipynb), [features](notebooks/05_feature_engineering.ipynb), [training](notebooks/06_model_training.ipynb), [evaluation](notebooks/07_model_evaluation.ipynb) |
| Spatial analysis | [Prior-year enrichment](notebooks/08_model_improvement.ipynb), [1 km² ranking](notebooks/09_hotspot_prediction.ipynb) |
| Application | [Streamlit](dashboard_ml/app.py), [inference](dashboard_ml/inference.py), [interactive scenarios](dashboard_ml/playground.py) |
| Validation | [Forward validation chart](docs/validation.png), [case explanations](docs/case-explanations.png), [backtest table](data/processed/severity_lab/backtest.csv) |

Run the tests with `python -m unittest discover -s dashboard_ml -v`. They exercise all ten views, both time routes, feature contributions and the scenario controls.

## Data and scope

[Main Roads Western Australia · Crash Information](https://catalogue.data.wa.gov.au/dataset/mrwa-crash-information-last-5-years-) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The 18 December 2026 snapshot covers 2021–2025. Transformations include cleaning, temporal and spatial features, aggregation, model fitting and evaluation. The [methods guide](docs/methods.md) documents the inputs, limitations and reproduction steps.

The Commissioner of Main Roads is the creator and owner of the data and licensed material, which is accessed pursuant to a Creative Commons Attribution Licence, which has a disclaimer of warranties and limitation of liability.
