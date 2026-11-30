# Hour Detective

Predicts `hours_spent` for Hack Club projects from their git history, code, art, README and live site.

**Cross-validated RMSLE: 0.658** (5-fold, rows that are identical apart from `project_id` kept in the same fold).
Guessing one number for every project scores 0.962 on the same data.

## Usage

```bash
pip install -r requirements.txt
python train.py --train train.csv --cv   # fits on all rows, writes model.joblib, prints CV score
python predict.py --test test.csv         # writes predictions.csv (project_id, hours_spent)
```

`predict.py` loads `model.joblib`. If it can't (for example a scikit-learn version mismatch), it refits
from `train.csv`, so keep `train.csv` next to it if you rely on that fallback.

## How it works

- **Target:** `log1p(hours_spent)`. Squared error on that target is exactly RMSLE, the competition metric.
  Predictions are mapped back with `expm1` and clipped to 0.1-140.7 hours.
- **Features** (`hour_detective/features.py`): every raw column plus ~35 engineered ones, e.g. commits per
  active day, idle days inside the project span, lines added per active day, code added after the first
  commit, lines per file, files per directory, asset counts. Missing cells (dead link, no README, no git
  history) are left as missing. Features are pure functions of a single row, so nothing is fitted on test data.
- **Model** (`hour_detective/model.py`): 0.6 x five HistGradientBoosting models (different seeds)
  + 0.4 x ExtraTrees. Unseen categories at predict time are tolerated.
- Only scikit-learn, numpy, pandas and joblib are needed.

## Results

| Model | CV RMSLE |
|---|---|
| Constant guess | 0.962 |
| Ridge | 0.702 |
| RandomForest | 0.672 |
| ExtraTrees | 0.668 |
| HistGradientBoosting | 0.663 |
| **Blend (shipped)** | **0.658** |

Tuning plateaued: reasonable hyperparameters all landed within about 0.003 of each other.

## Limits

Roughly 9% of projects (30+ hours) cause about 29% of the squared error and are under-predicted. Many of
the 100+ hour ones have very little activity (for example 12 commits over 2 days), so their approved hours
can't be recovered from code alone. That is the noise floor this approach hits.
