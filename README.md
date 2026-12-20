# Predictive Maintenance

A synthetic industrial-equipment monitoring system that estimates failure risk
from sensor readings and presents fleet health and maintenance recommendations.

## Setup

Use Python 3.10 or later:

```bash
python -m pip install -r requirements.txt
python data_generator.py
python train_model.py
streamlit run app.py
```

The generator writes a reproducible 10,000-row `sensor_data.csv` dataset with
about 6.5% failures. `train_model.py` engineers per-machine rolling sensor
features, compares stratified logistic-regression, random-forest, and gradient-
boosting classifiers, then saves the selected model and evaluation summary in
`models/`.

## Dashboard

The Streamlit app includes:

- **Fleet Health Overview:** machine risk counts, fleet risk distribution, and
  searchable/filterable equipment readings.
- **Live Equipment Simulator:** interactive sensor inputs, predicted failure
  probability, maintenance tier, and out-of-range sensor readings.
- **Model Performance & Insights:** holdout and cross-validation metrics,
  ROC curve, confusion matrix, and feature importance.

Risk tiers are Healthy below 30%, Warning from 30% through 70%, and Critical
above 70%.

## Architecture

- `data_generator.py` creates correlated sensor readings and imbalanced failure
  labels.
- `train_model.py` engineers rolling means, rolling standard deviations, power
  and thermal-stress interactions, then trains and evaluates the model pipelines.
- `app.py` loads the saved pipeline for fleet scoring and interactive inference.
