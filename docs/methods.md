# Reproducing the WA Road analysis

[Project overview](../README.md) · [Validation scores](../data/processed/severity_lab/validation.csv) · [2025 comparisons](../data/processed/severity_lab/backtest.csv) · [Hotspot capture](../data/processed/hotspot_lab/capture.csv)

## What the models can answer

A report counts as positive if its severity is Fatal or Hospital. Severity scores rank **reported crashes**. Neither the individual scores nor the hotspot counts measure the chance that a driver will crash. Traffic exposure, changes in road design and differences in reporting could all influence the patterns.

Two models run in the playground. The original gradient boosting model uses calendar and location features. The random forest also uses historical crash counts within 250 m and 1 km, distance to a prior intersection report and a 50 m intersection indicator. These proxies describe recorded history. They cannot establish the current road layout.

- The history window uses January through September of the previous year. The 2025 replay uses 2024 history. The 2026 option uses 2025 history and has no observed outcomes here.
- Each model has a separate route for unknown crash times. The code never substitutes midnight for an unknown time.
- The original model remains available under Severity prediction. The playground compares it with the selected forest. The other two boosting fits isolate the effects of updating the training years and adding history.

## How to interpret the evidence

[Notebook 11](../notebooks/11_model_comparison.ipynb) fits candidates on 2022 for validation in 2023, then on 2022–2023 for validation in 2024. Mean average precision across these two years selected the forest with a minimum leaf size of 30. It was refitted on 2022–2024. The 2025 results are retrospective because earlier project stages had already examined that year.

Average precision rewards ranking positives near the top. At a fixed budget, compare counts of positives among the highest-scoring reports. A live score cutoff does not guarantee a fixed review count on a new population. The [paired bootstrap](../data/processed/severity_lab/intervals.csv) resampled weeks 500 times. The forest gained 0.0100 AP over the original model, with a 95% percentile interval from −0.00009 to +0.01940. The data are consistent with little or no improvement.

[Notebook 12](../notebooks/12_explainable_ai.ipynb) measures the drop in AP after shuffling related features together. Local grouped Shapley values split the difference between the reference score and one prediction. They describe model behaviour. Changing the hour in the app does not demonstrate a causal effect on injury severity.

[Notebook 13](../notebooks/13_hotspot_backtest.ipynb) compares 1 km² cells in Australian Albers. For the 2025 replay, the Poisson model learns from 2021 inputs paired with 2023 counts and scores cells using 2023 inputs. Only one full replay is available. The 2027 scenario also trains on the 2022 → 2024 and 2023 → 2025 pairs. Future performance remains unknown.

## Run from the published files

Follow the [app instructions](../README.md#run-the-app) in a clean checkout. The application reads model arrays, a compact JSON export and derived tables locally. The exports include coded report attributes, scores and labels, historical locations and grid summaries derived from the public data. The source CSV and intermediate Parquet tables are excluded.

For a quick check, open Model comparison at 2,736 reviews. The forest should find 493 cases and the original model 475. At the William St grid centre on 20 June 2025, the forest should score 8.48% at 03:00 and 3.18% at 16:00.

## Rebuild the fitted models

Use a separate working copy because training regenerates the published outputs. From the project root, create a Python 3.12 analysis environment and select it as the notebook kernel in VS Code.

```bash
python3.12 -m venv .venv-analysis
source .venv-analysis/bin/activate
python -m pip install -r requirements-analysis.txt
```

1. **Acquire the data.** Run `python src/download_crashes.py` to fetch the current rolling layer. The downloader validates pagination and writes a dated file in `data/raw/`. Notebook 01 explores the API separately.
2. **Check the snapshot.** The published analysis expects `data/raw/crash_information_2026-12-18.csv`, with 132,880 reports covering 2021–2025. Exact retraining requires that original snapshot. The live service can revise records or change coverage. For a new extraction, keep its true date and review the file paths, expected counts, split years, history windows and model checks before retraining.
3. **Prepare the inputs.** Run notebooks 02 through 09 in order from the notebooks directory. They audit, clean, explore, engineer features, fit the original classifier, evaluate it, enrich the inputs and create the grid ranking. Stage 10 is the dashboard code.
4. **Run the comparisons.** Execute 11, 12 and 13 in sequence. They generate the severity and hotspot tables, including intermediate Parquet files required for the exports.
5. **Rebuild the app inputs.** From the root, run the following commands with the analysis environment active.

```bash
python dashboard_ml/build_data.py data/processed
cp data/processed/wa_hotspots_top100_2027.geojson dashboard_ml/
python tools/export_review_curve.py
python dashboard_ml/build_playground.py
python tools/plot_scenario.py
```

The boosting exporter reads scikit-learn tree internals, so use the pinned analysis versions. The playground builder checks the spatial features and compares the exported models against the notebook scores for both time routes across all 27,919 test records before replacing the archive. Switch back to the dashboard environment to run the app tests.

## Sources

- [Main Roads WA Crash Information](https://catalogue.data.wa.gov.au/dataset/mrwa-crash-information-last-5-years-) · [ArcGIS layer](https://gisservices.mainroads.wa.gov.au/arcgis/rest/services/OpenData/RoadSafety_DataPortal/MapServer/2) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The project cleans and encodes reports, calculates location histories, aggregates grid counts and derives model outputs.
- [Western Australian public holidays](https://www.wa.gov.au/sites/default/files/announcements/public-holidays-western-australia) informed an exploratory feature in Notebook 08. The selected forest does not use a holiday indicator.

The Commissioner of Main Roads is the creator and owner of the data and licensed material, which is accessed pursuant to a Creative Commons Attribution Licence, which has a disclaimer of warranties and limitation of liability.
