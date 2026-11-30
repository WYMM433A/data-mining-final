# Training plan: CV text to skills to add

Train on the description-level job–skill matrix, not on CV text. A pasted CV is turned into a skill vector only at the end, with the matcher the dashboard already uses.

The cleaned description text is not in this repo. `GETTING_STARTED.md` says the files under `outputs/04_text_cleaning_and_groups/` were not kept. There is nothing here to train a text model on. The supervision available is the 0/1 skill vector of each unique posting.

## Files and what each one is for

| File | Role in this model |
|---|---|
| `outputs/09_job_skill_matrix/job_skill_matrix_description_level.csv` | Training table. 6,125 unique postings, 391 skill columns. |
| `outputs/09_job_skill_matrix/skill_shortlist_final.csv` | Names and categories for the 391 columns. Not a feature. |
| `outputs/09_job_skill_matrix/job_metadata.csv` | Titles for examples in the report. Not a feature. |
| `outputs/09_job_skill_matrix/matrix_summary.txt` | Sanity check: 6,125 rows, median 13 skills, 8 families. |
| `outputs/09_job_skill_matrix/job_skill_matrix_listing_level.csv` | Repeat the test after training, to see whether reposts change Recall@10. 8,363 rows, same 391 columns. |
| `outputs/11_association_rules/rules_overall.csv` and `rules_all_families.csv` | The pattern for the baseline. Re-mine on the training postings. Do not score the published files, because they were built from all 6,125 rows. |

Load the matrix the same way the other analyses do:

```python
meta_cols = ["job_id", "description_group_id", "job_family"]
skill_cols = [c for c in df.columns if c not in meta_cols]  # 391 columns
```

`job_id` and `description_group_id` stay out of the model. On this file each row is already one description group, so a row split does not leak a repost into both sides. `job_family` is an input only because the user picks a target family. It is not the thing being predicted. That is separate from RQ4, where family is the label and must not be a feature.

Family sizes in this file: Software 1,037, Cloud & DevOps 1,033, AI & ML 991, Database 852, Data & BI 817, Cyber & Network 721, QA & Testing 406, Enterprise IT 268. Enterprise IT will have the least stable suggestions.

## What one training example is

Each posting is a finished profile of about 13 skills. Hide some of them. The model learns to name the hidden ones from the skills left in view.

For a posting whose positive skills are the set `S`:

1. Skip it when `|S| < 4`. There is nothing useful to hide.
2. Hold out `k = max(1, round(0.30 * |S|))` skills, chosen at random. On a typical posting that is about 4 skills.
3. Input `x`: the original 0/1 row, with those `k` skills set to 0, plus 8 family indicator columns taken from `job_family`.
4. Label `y`: a 0/1 vector of length 391 that is 1 only on the hidden skills. Skills that remain visible in `x` are 0 in `y`. The model is not rewarded for copying the input.

Make 3 masked copies of each training posting with different hidden sets and a fixed seed. Keep every copy of a posting on the same side of the split. One posting must not appear in both train and test.

About 80% of the 6,125 postings go to train, so the fitting set is on the order of `0.8 × 6,125 × 3` rows, each of width `391 + 8`. That is small enough for logistic regression.

## Fit

Use one logistic regression per skill (`OneVsRestClassifier` in scikit-learn), with `class_weight="balanced"`. Each skill is rare — the matrix is only 3.7% ones — so an unweighted model will predict 0 for almost everything.

Fit only on the masked training rows. The classifiers for very rare skills will be noisy. Keep every skill that has at least 30 positives in the training postings, and drop the rest from the suggestion list rather than reporting a probability for a skill the model barely saw.

Save the fitted object, the skill-column order, and the train-set family frequencies. The frequencies are needed for the baseline and for the report table.

## Two baselines, scored the same way

**Family frequency.** This is the current Skill gap page. For a test input, rank skills by how often they appear in the training postings of that family, then remove skills already in the input. Compute those frequencies from the training postings only.

**Association rules.** Mine them from the training postings with the same settings as `analysis_scripts/rq1_association_rules.py`: support at least 2% overall and 5% inside one family, confidence at least 0.40, lift at least 1.2. For a test input, fire rules whose left-hand side is contained in the visible skills, drop skills already present, and keep the higher-confidence direction when both directions share a lift. The published `rules_overall.csv` is the wrong file to score, because those rules were mined on the full 6,125 rows, including the test postings.

## Test

On each test posting, hide 30% of its skills once. Ask all three methods for their top 10 skills. A hidden skill counts as found only if it is in that top 10.

Report, for the regression, the frequency baseline, and the rules baseline:

- Recall@10: of the hidden skills, how many made the top 10.
- Precision@10: of the 10 suggestions, how many were actually hidden.
- The same two numbers inside each family. Enterprise IT and QA are small, so a single overall number will hide a weak family.

Run the hide step with two more seeds and check that Recall@10 does not jump around. Then repeat the whole test on `job_skill_matrix_listing_level.csv`, splitting so that all rows with the same `description_group_id` stay together. The report only needs the difference in Recall@10 between the two matrix views.

## Using it on a CV

The model never sees the paragraph. The dashboard matcher does.

1. The user pastes text and picks a family, as on the Skill gap page.
2. The matcher turns the text into the 391-length vector. The sample paragraph becomes React, JavaScript, Python, SQL, and Git.
3. Append the 8 family indicators for the chosen family.
4. Read a probability for every skill.
5. Set the probability to 0 for the skills already in the text.
6. Show the top 10. Next to each one, show the probability and the share of training postings in that family that list it, using `skill_shortlist_final.csv` for the display name and category.

The probability means “postings with a skill set like this one usually also list this skill.” It is not a judgment that the person is unqualified.

## What to write down

A short `outputs/13_skill_gap/` folder is enough: the fitted model, a metrics table with the three methods, and one worked example of the sample CV against Software. In the report, lead with whether Recall@10 beat both baselines. If it did not, the frequency list on the current Skill gap page is still the better feature.
