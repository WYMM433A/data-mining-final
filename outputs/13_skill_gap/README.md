# Skill-gap model pilot

Regenerate the model and held-out metrics from the repository root with the `data-mining`
environment:

```powershell
conda run -n data-mining python analysis_scripts\train_skill_gap_model.py
```

Test one recognized-skill profile against the saved model:

```powershell
conda run -n data-mining python analysis_scripts\predict_skill_gaps.py --family software --skills "React,JavaScript,Python,SQL,Git"
```

The CLI accepts canonical skill column names from the matrix, not raw CV text. The dashboard's
dictionary matcher is responsible for converting free text to recognized skills.

The script uses the description-level matrix, an 80/20 stratified posting split (seed 42), three
training masks per posting, and three test-mask seeds. It fits one-vs-rest balanced logistic
regression on skills with at least 30 training-posting occurrences. The test comparison also
includes family-frequency and training-only family association-rule baselines.

## Pilot result

Refreshed on 12 December 2026 from the updated description-level matrix. The run used 5,881
postings and 460 skill columns; 300 skills met the training threshold of 30 training postings.
Model fit, baseline generation, test scoring, and artifact writing completed in about 53 seconds.
Mean overall top-10 scores across the three test-mask seeds:

| Method | Recall@10 | Precision@10 |
|---|---:|---:|
| Logistic regression | 0.027 | 0.010 |
| Family frequency | 0.433 | 0.159 |
| Association rules | 0.475 | 0.174 |

This pilot model still substantially underperforms both baselines and should **not** replace the
frequency-based Skill gap page. Keep it as an experimental artifact. The metrics use one
train/test split. Listing-level sensitivity and uncertainty intervals remain outstanding. The
previous 6,135 × 412 run had the same ranking (rules, then family frequency, then the model).

## Files

- `skill_gap_model.joblib` — fitted model and ordered skill/family metadata.
- `metrics_by_seed.csv` — overall and per-family metrics for each test-mask seed.
- `run_summary.json` — input checksum, split/seeds, versions, runtime, and overall metrics.
