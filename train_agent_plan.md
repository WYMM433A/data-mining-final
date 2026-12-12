# Skill-gap recommendation model: implementation plan

## 1. Goal and scope

Test whether a model can suggest skills that are absent from a partial skill profile, using only
the skill combinations in job postings. The intended dashboard flow is: a user pastes skills or a
short CV excerpt, the existing dictionary matcher maps recognized terms to canonical skills, the
user selects a target job family, and the model ranks additional skills for that family.

This is a **job-posting pattern recommender**, not a CV evaluator, qualification score, or claim
that a person lacks a skill. It does not train on CV text. The model learns from the binary
job-skill matrix and only receives a CV-derived vector at inference time.

The primary question is whether the model improves top-10 recovery of hidden skills over a
family-frequency list and association-rule suggestions. If it does not, keep the current
frequency-based Skill gap experience rather than presenting the model as an improvement.

## 2. Current data and repository facts

Use the current CSV headers and contents as the source of truth; older summaries and this plan's
snapshot counts may become stale.

| File | Current role and verified shape |
|---|---|
| `outputs/09_job_skill_matrix/job_skill_matrix_description_level.csv` | Primary dataset: 5,881 rows, 3 metadata columns, and 460 binary skill columns. `description_group_id` is unique in this file. |
| `outputs/09_job_skill_matrix/job_skill_matrix_listing_level.csv` | Repost-weighted comparison: 7,857 rows with the same 460 skill columns. It has 5,882 distinct `description_group_id` values. Group `3657` is absent from the primary file, so validate group IDs before comparing results. |
| `outputs/09_job_skill_matrix/skill_shortlist_final.csv` | Display names/categories for recognized skills; metadata only, not a model feature. |
| `outputs/09_job_skill_matrix/job_metadata.csv` | Human-readable title/company examples; use only for qualitative examples, never as a feature. |
| `analysis_scripts/rq1_association_rules.py` | Source of the existing FP-Growth thresholds and rule-mining settings. |

The three metadata columns are `job_id`, `description_group_id`, and `job_family`; all remaining
columns are the skill features. The 12 December 2026 description-level family counts are Software
1,027; Cloud & DevOps 1,013; AI & ML 966; Database 827; Data & BI 771; Cyber & Network 652; QA &
Testing 389; and Enterprise IT 236. Recalculate these and all dimensions at run time.

The dashboard has a dictionary-based text matcher and a family-frequency Skill gap page. The
Skill gap sentence now uses the live matrix column count. The masked-skill logistic model in
`outputs/13_skill_gap/` was retrained on this 460-column matrix. Mean Recall@10 was about 0.027
for the model, 0.433 for family frequency, and 0.475 for association rules, so the model still
loses to both baselines. The shortlist does not cover 147 current columns, so category labels are
incomplete.

## 3. Leakage-safe experiment design

### 3.1 Hold out postings before generating masks

1. Load the description-level matrix and validate that skill cells are binary, metadata columns
   are present, family labels are nonempty, and group IDs are unique.
2. Make a deterministic 80/20 train/test asplit, stratified by `job_family`, with a recorded seed.
   Split by `description_group_id`, not by generated masked rows. No posting or group may occur in
   both partitions.
3. Keep the test partition sealed until feature/model choices and baseline settings are fixed.
   All frequencies, rare-skill eligibility decisions, rules, and fitted parameters must be
   calculated from the training partition only.
4. Report rows with fewer than two positive skills. They cannot provide both a visible skill and
   a hidden target and are excluded from masked-example scoring.

The description-level rows currently have unique group IDs, but the listing-level file has one
more distinct group than the description-level file. Do not silently assume the two matrices
align. For the repost comparison, verify group membership first, use a shared group split for
groups present in both files, and report any unmatched groups and their handling. If the mismatch
cannot be explained, defer the paired comparison rather than leak or mislabel rows.

### 3.2 Create partial-profile examples

For each eligible posting with positive skill set `S`:

1. Select `k = min(|S|-1, max(1, round(0.30 * |S|)))` skills to hide without replacement.
2. Build the input from the remaining visible 0/1 skill values plus one-hot indicators for the
   posting's `job_family` (8 family features).
3. Build the target as a multi-label vector with one position per current skill column. It is 1 only for the hidden skills.
   Visible skills and skills absent from the original posting are not positive targets.
4. Generate three independently masked copies per training posting using fixed, recorded seeds.
   Every copy stays in its source posting's training partition.
5. At test time generate one mask per test posting for each of three fixed seeds. Report each
   seed's metrics and their mean and spread; do not treat masks of the same posting as independent
   postings for uncertainty estimates.

The family indicators are valid because the intended user chooses a target family. They are
available at inference time and are not prediction labels. Do not use `job_id`, group ID, title,
company, or any data derived from the held-out posting as model features.

## 4. Model and fair baselines

### 4.1 Primary model: per-skill logistic regression

- Train a one-vs-rest binary logistic-regression classifier for each skill, using the visible
  skills and family indicators as input and hidden-skill targets as labels.
- Use `OneVsRestClassifier(LogisticRegression(class_weight="balanced", max_iter=1000))` (or an
  equivalent explicit per-skill implementation). Record the scikit-learn version and model
  parameters.
- Determine rare-skill eligibility from the number of **distinct training postings** containing
  each skill, not the number of masked copies. Use 30 positive training postings as the initial
  minimum. Exclude ineligible skills from all three methods' shared recommendation candidate set.
- Keep every current skill column in the evaluation denominators. A hidden skill outside the eligible candidate
  set remains a miss, and candidate coverage is reported so the threshold cannot inflate scores
  invisibly.
- Rank eligible skills by model probability, remove skills already visible in the input, then
  return the top 10. A visible skill must never be recommended.

Do not tune on test results. If tuning `C`, the minimum-positive threshold, or masking rate later
becomes necessary, use grouped cross-validation within the training partition and record the
search before opening the test results.

### 4.2 Baseline A: family skill frequency

For a selected family, count each skill's occurrences in the **training postings of that family**.
Rank by descending count (equivalently, family share because the denominator is the same within a
family), remove visible skills, apply the shared candidate set, and return the top 10. This is the
honest held-out version of the frequency approach used on the current dashboard.

### 4.3 Baseline B: association rules

Re-mine rules independently on the training postings only; the checked-in full-data rule CSVs
include future test rows and must not be used for test scoring.

- Match `analysis_scripts/rq1_association_rules.py`: FP-Growth, `max_len=4`, overall minimum
  support 0.02, family minimum support 0.05, minimum confidence 0.40, and minimum lift 1.20.
- For a test input, use rules mined for the selected family. A rule fires when all antecedent
  skills are visible. Suggest eligible consequent skills that are not already visible.
- Rank candidates by their best supporting rule's confidence, then lift, then support, with a
  stable skill-name tie-break. If fewer than 10 candidates are produced, leave the remaining
  positions empty; do not silently substitute full-data rules or test-derived frequencies.
- Record how often rules produce fewer than 10 suggestions. This is a baseline limitation, not a
  reason to leak in full-data rules.

For fair method comparison, apply the same eligible skill catalog, visible-skill exclusion, and
top-10 metric conventions to every method. Precision@10 uses 10 as its denominator even when a
method returns fewer suggestions.

## 5. Evaluation and reporting

For each test posting and mask seed, compare the ranked top 10 with the hidden set:

- **Recall@10** = hidden skills in top 10 / all hidden skills.
- **Precision@10** = hidden skills in top 10 / 10.
- Report overall pooled scores and each of the eight families separately. Include test posting
  counts and hidden-skill counts alongside family scores.
- Report eligible-catalog coverage: percentage of all hidden skill instances that are eligible
  under the 30-positive threshold.
- Report mean and standard deviation across the three masking seeds. For uncertainty intervals,
  bootstrap test postings (or groups for listing-level analysis), not individual masks.
- Include a paired comparison against both baselines on the same test postings and masks. State
  clearly whether model Recall@10 exceeds each baseline; do not claim success based only on
  aggregate performance if a family materially degrades.
- Track the number of returned suggestions, especially for the rule baseline, and verify that no
  method recommends an already visible skill.

Use the description-level matrix for the primary conclusion. Then repeat the experiment on the
listing-level matrix as a sensitivity analysis: use the same group-level partition for shared
groups, keep all listings from a group on one side, fit frequencies/rules/model on training groups
only, and report row-weighted results (which intentionally give reposted groups more weight).
Also provide a group-weighted summary if practical, so the influence of reposting is interpretable.
Do not compare scores from different split populations without disclosing unmatched groups.

## 6. Inference and dashboard integration

At inference time:

1. Reuse the dashboard's existing dictionary matcher to convert pasted text into canonical matrix
   skill columns. Do not train a text model or infer unrecognized skills.
2. Let the user select one target family, append its one-hot family vector, and score the partial
   profile with the saved model.
3. Remove recognized skills from recommendations and show at most 10 eligible suggestions.
4. Display each skill's readable name/category, model probability, and training-family share
   (`training family count / training family posting count`) for context.
5. Explain that probabilities estimate which skills tend to co-occur in postings with a similar
   visible profile; they are not measures of a person's ability, suitability, or employability.
6. Preserve the frequency ranking as a clearly labeled baseline or fallback. Do not silently fall
   back to it while labeling the output as a model prediction.

For a user-entered profile with no recognized skills, show a clear prompt rather than generating
personalized-looking scores. For fewer than two recognized skills, the model may still score the
profile, but label the results as lower-context suggestions and make no claim of validated
performance for that input length.

## 7. Implementation sequence and deliverables

1. **Validate inputs:** add a reproducible script that checks dimensions, skill columns, group-ID
   alignment, family counts, and row eligibility; print and save the exact data snapshot details.
2. **Build the experiment:** add `analysis_scripts/train_skill_gap_model.py` (or the repository's
   agreed training-script location) to create the group split, masks, training-only baselines, and
   fitted model. Keep split/mask seeds and parameters in one explicit configuration section.
3. **Evaluate:** save per-method overall and per-family metrics, per-seed metrics, candidate
   coverage, returned recommendation counts, and the paired listing-level comparison.
4. **Save inference artifacts** under `outputs/13_skill_gap/`: fitted model, ordered feature/skill
   schema, family encoding, training-family counts/denominators, split and seed metadata, and a
   metrics CSV. Use a versioned serialization format such as `joblib`; never rely on the current
   CSV column order without checking it against the saved schema at load time.
5. **Add one worked example:** use a held-out posting, showing its family, visible skills, hidden
   skills, and top-10 outputs from all three methods. Label it as a demonstration, not an
   independently sampled CV.
6. **Integrate only after evaluation:** update the Skill gap page, which already states the live column count,
   load the artifact with schema validation, and show model and frequency results without implying
   the hidden posting or any user's CV was used for training.
7. **Document the conclusion:** report whether the model improves Recall@10 and Precision@10 over
   both baselines, family-level weaknesses, listing-vs-description sensitivity, limitations, and
   whether the existing frequency experience should remain the default.

The outputs folder should contain the reproducible model/evaluation artifacts and a short README
describing how to regenerate them. Do not hand-edit generated metric CSVs or model files; update
the script and rerun it.

## 8. Completion checks

The experiment is ready to report only when:

- The active matrix schema and group counts are recorded and the listing/description group
  discrepancy is explained or explicitly bounded.
- No group crosses the train/test boundary; all learned counts and rules are train-only.
- Results are reproducible from recorded seeds and schema metadata.
- Every method excludes visible skills and uses the same candidate set and top-10 scoring rules.
- Overall, per-family, per-seed, candidate-coverage, and repost-sensitivity results are available.
- The dashboard validates artifact compatibility and does not present recommendations as an
  assessment of a person's skill or hiring suitability.
