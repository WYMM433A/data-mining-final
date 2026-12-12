# Beyond Job Titles: Discovering Hidden Skill Relationships and Job Profiles in US IT Job Postings

Introduction to Data Mining course project. We collected US IT job postings, extracted technical
skills from the description text, and are building a **Job-Skill Matrix** to mine skill relationships,
similarity between postings, clustering-based skill profiles, and how well job titles predict actual
skill requirements.

## Research questions

| ID | Question |
|---|---|
| RQ1 | Which technical skills are frequently requested together? |
| RQ2 | Which postings have similar requirements despite different titles? |
| RQ3 | Do postings form recurring skill-based profiles when titles are ignored? |
| RQ4 | How well do conventional job titles represent the actual skill requirements? |

### RQ3 subspace clustering experiment

Run `python scripts\11_rq3_clustering_method2.py` from the project root. This
separate experiment uses the pilot's four- and six-category views and discovers
maximal frequent combinations of **present** skills using FP-growth. Each combination
defines a skill subspace and its cluster contains all postings with those skills;
postings can belong to multiple clusters or none. Titles, families and search
keywords are used only for interpretation. The matrix and skill shortlist are
read dynamically, so no skill count is hard-coded. Skills missing from the
included shortlist categories are reported and excluded from both views; update
the shortlist when adding skills to the matrix.

By default, a combination must occur in at least 2% of **all** description groups
in a view and contain 2–4 skills. Change these with `--min-support`,
`--min-skills` and `--max-skills`; lowering support or raising the maximum can
greatly increase runtime and output size. Maximality is only within the configured
maximum, so a four-skill result may be part of a larger frequent combination.
This is a positive-cell, frequent-pattern subspace approach, not the full CLIQUE
algorithm or a partitioning method. It favors common combinations, ignores
absence of skills, and can leave rare profiles or zero-skill rows unmatched.
Overlap and support thresholds mean cluster counts are not directly comparable
to the pilot's K-means k or silhouette scores.

Results are written separately to `outputs/11_rq3_clustering_subspace/`:
`subspace_profiles.csv` describes each subspace and its member families;
`subspace_memberships.csv` lists every posting–cluster membership;
`subspace_coverage.csv` includes every posting, including unmatched ones; and
`subspace_summary.csv` records parameters, coverage, overlap and the skills excluded
from both views. Cluster IDs are local to each view and run. Use `--output-dir` to choose another folder.
Inspect coverage and profiles and test different thresholds before drawing conclusions.

### RQ3 PCA comparison

Run `python scripts\11_rq3_pca_comparison.py`. This leaves the overlapping
subspace analysis unchanged and compares two *partitioning* baselines: TF-IDF +
centered PCA + K-means and TF-IDF + the pilot's randomized SVD + K-means. Both
use the same four/six-category views, up to 30 components, k values, three seeds,
and scikit-learn K-means settings. The best-inertia run is scored; the reported
ARI is the mean of all pairwise agreements across the three runs, not agreement
with job-family labels. The SVD comparison uses the pilot's reduction but
scikit-learn K-means, so its values need not reproduce the pilot's custom K-means.

The main silhouette is calculated on the same sampled postings in the original
TF-IDF space for both methods. A second silhouette uses each method's reduced
space; those values use different geometries and are less directly comparable.
Neither metric evaluates the overlapping FP-growth clusters. PCA mixes skills
and centers the data; it is not an interpretable original-skill subspace method
and may not improve the scores.

`outputs/11_rq3_pca_comparison/` contains the metrics, per-seed-pair ARI values,
best-run assignments and a chart per category view. Each chart has stacked bars
as requested and separate bars for direct comparison: adding silhouette and ARI
has no statistical meaning. Use `--output-dir` to choose another folder.

### RQ3 analysis with the new data

Run `python scripts\13_rq3_clustering_pilot_method2.py` to analyze the dictionary
and both binary matrices under `outputs/13_new_data/`. It matches skill columns
to the dictionary dynamically and compares four- and six-category views. Unknown
skills or categories are errors rather than silently omitted. Description groups
are the main view; listings are a duplicate-sensitive check, and can share a
description group ID.

The script runs the earlier TF-IDF + PCA/SVD + K-means comparison, positive-skill
FP-growth subspace analysis, and sampled Jaccard average-linkage clustering.
Both reduction methods use up to 30 components and k=5, 8, 10, 12, 15, with
three K-means seeds. Silhouette uses the same sample in each level/view, measured
in the shared original TF-IDF space; ARI is mean agreement between random starts,
not agreement with job-family labels. A reduced-space silhouette is also recorded,
but its geometry differs between methods. Each level/view selects its highest
TF-IDF silhouette; ARI breaks exact ties. This is exploratory, not proof of an
optimal model. Job families are used only for interpretation and for stratifying
the hierarchical sample, never as clustering features.

Results go to `outputs/13_rq3_clustering/`: comparison metrics, pairwise
stability, assignments and score charts; selected runs and profiles; and
`cluster_names.md` with automatically suggested names based on distinctive
skills. Names are provisional, not validated job titles. Subspace profiles,
memberships, coverage and summaries are separate: they overlap and do not have
comparable K-means silhouette/ARI scores. The hierarchical files contain
sampled Jaccard results. Input matrices do not contain titles, so those are not
used or inferred. Adjust `--min-support`, `--min-skills` or `--max-skills` for
subspace mining, and `--input-dir` / `--output-dir` to change locations.

The dashboard's **RQ2 · Skill clusters** page reads the saved description-level
PCA k=15 results, including the dedicated `pca_k15_description_profiles.csv`,
and compares the four- and six-category views. It does not refit clustering.
Reviewed names are shown only when the saved assignments match the reviewed
snapshot; otherwise the page warns and uses skill-based names. The old-data
boundary reviews are replaced with new PCA k=15 boundary and low-fit reviews;
old-data keywords and titles are not mixed into this page. Other dashboard pages
continue to use their existing data sources.

**New to this repo? Start with [GETTING_STARTED.md](./GETTING_STARTED.md)** — a walkthrough of
what's been done, how to read the data files, and exactly what to open next for RQ1–4.

The full plan — methods, owners, timeline, dashboard design, report outline, study references —
is in [IT_Job_Market_Project_Plan_v2.md](./IT_Job_Market_Project_Plan_v2.md). This README is only
a quick entry point and a current-status summary.

## Current status

The data pipeline (collection → cleaned, deduplicated postings → skill dictionary → skill
extraction → validation → job-skill matrix) is **done**. The RQ1–RQ4 analyses (association rules,
similarity, clustering, titles-vs-skills, decision tree) and the dashboard are **not started yet** —
that's the next phase.

| Stage | Status | Key numbers |
|---|---|---|
| Data collection | Done | 10,188 raw rows, 8,882 distinct job IDs, 8 job families |
| Cleaning & deduplication | Done | 8,879 postings retained, 6,458 unique description groups |
| Skill dictionary | Done | 419 mining skills (423 total), 6 categories |
| Skill extraction | Done | validated at Precision 89.8% / Recall 97.0% / **F1 93.3%** on 120 sampled postings |
| Job-Skill Matrix | Done | description-level **6,125 rows × 391 columns** (main view), listing-level 8,363 × 391 (duplicate-effect check view) |
| RQ1–RQ4 analyses, dashboard | **Not started** | next step for whoever picks this up |

## Where to start if you're picking up the analysis work

Use the matrix directly — it's already deduplicated, filtered, and uses canonical skill names as columns:

- `outputs/09_job_skill_matrix/job_skill_matrix_description_level.csv` — **main analysis view**, one row
  per unique job posting (reposts collapsed), 391 binary skill columns. Use this for association rules,
  similarity, clustering, and the classifier.
- `outputs/09_job_skill_matrix/job_skill_matrix_listing_level.csv` — **check view**, one row per
  individual posting (reposts included). Run your main analyses on this too and report whether results
  change, per the plan's Step 5.4 design.
- `outputs/09_job_skill_matrix/skill_shortlist_final.csv` — the skill dictionary (canonical name,
  category, status) if you need to look up or group skills by category.
- `outputs/09_job_skill_matrix/matrix_summary.txt` — quick stats on both matrix views.

Both views share the exact same 391 columns, so they're directly comparable.

## Repository layout

```
data/raw/                         Raw scraped files, one per search keyword, never edited
resources/                        Shared rules (title_family_rules.csv)
skill_extraction/                 Original cleaned-dictionary export (kept for audit trail)
scripts/                          Numbered pipeline scripts, run in order from the project root
outputs/                          Every generated file, grouped by the pipeline step that creates it
IT_Job_Market_Project_Plan_v2.md  Full project plan: methods, roles, timeline, references
```

Each step under `outputs/` is produced by one script in `scripts/`. Scripts are numbered in run
order (01, 02, 03, 04, 04b, 05_skill_candidates_v2, 06_extract_skills_v2,
07_make_validation_sample_v2, 09_build_matrix_v2, ...) and read their inputs directly from the
previous step's output folder. Run them from the project root, e.g.:

```powershell
cd data-mining-final
python scripts\04_text_cleaning_and_groups.py
```

## Key design decisions worth knowing before you touch the data

- **Two matrix views, same columns.** The description-level view is the main one — it collapses
  reposted/duplicate postings so a heavily-reposted template job doesn't skew frequency counts, rule
  support, or cluster sizes. The listing-level view exists only to sanity-check whether results change
  with reposts included.
- **The skill dictionary (`skill_shortlist_final.csv`) is hand-curated and evidence-checked**, not a
  generic seed list — every addition, merge, or split was verified against real job-posting text before
  being applied. If you want to add or change a skill, check real posting text first, not just
  intuition.
- **`Artificial Intelligence (AI)` has a known precision ceiling** — some false positives are inherent
  (company branding like "Shield AI", vague marketing language), confirmed by two independent
  validation rounds. This is a documented, accepted limitation, not a bug to chase.
- **No git safety net on generated files.** Everything under `outputs/` is regenerated by rerunning the
  scripts, not hand-edited — if you need to change something, change the script and rerun, rather than
  editing a CSV directly.
