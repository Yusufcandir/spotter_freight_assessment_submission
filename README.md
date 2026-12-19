# Spotter Freight Rate Prediction

## Setup
Python 3.10+ is recommended.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
```

Place the supplied files in `data/` using these names:
- `train-test.csv`
- `validation.csv`
- `validation-predictions-template.csv`
- `december_chart_inputs.csv`

## Train and predict
Run from the repository root:

```bash
python src/train_predict.py
```

This prints chronological October holdout metrics and writes:
- `validation_predictions.csv`
- `december_chart_inputs_completed.csv`

## Run the supplied scorer
```bash
python score.py --predictions validation_predictions.csv --december-predictions december_chart_inputs_completed.csv
```
The scorer creates `scorer_results/candidate_december.png`.
