# Streamlit Dashboard Instructions – IT Job Market Skill Analysis

## Goal
Build a clean, interactive Streamlit dashboard that visualizes the results of:
- RQ1: Which technical skills are frequently requested together? (Association rules)
- RQ2: Which postings have similar requirements despite different titles? (Similarity)
- Plus supporting analysis (skill frequencies, job family overview)

## Data Files Required
Place these files in a `data/` folder next to the app:

- `outputs/09_job_skill_matrix/job_skill_matrix_description_level.csv`
- `outputs/09_job_skill_matrix/job_metadata.csv`
- `outputs/09_job_skill_matrix/skill_shortlist_final.csv`
- `11_association_rules/rules_overall.csv`
- `11_association_rules/rules_all_families.csv` (or individual family files)
- `12_similarity/similar_pairs_cross_title.csv`
- `12_similarity/similar_pairs.csv` (optional)

## App Structure (Streamlit)

Create a multi-page or tabbed Streamlit app with these sections:

### 1. Home / Overview
- Short project description
- Key numbers: number of postings, number of skills, number of families
- Bar chart: number of postings per job family
- Top 20 most frequent skills (bar chart)

### 2. RQ1 – Skills Frequently Requested Together
- Filter controls:
  - Job family (All / specific family)
  - Minimum lift
  - Minimum confidence
  - Minimum support
- Table of association rules (sortable)
- Show columns: rule, support, confidence, lift
- Optional: simple network-style or bar visualization of top rules by lift
- Plain-English interpretation for the top 5–10 rules

### 3. RQ2 – Similar Postings with Different Titles
- Filter controls:
  - Minimum Jaccard similarity
  - Only cross-family pairs (checkbox)
  - Search by job title keyword
- Table showing:
  - Title 1 + Family 1
  - Title 2 + Family 2
  - Jaccard
  - Number of shared skills
  - Shared skills (truncated)
- Allow expanding a row to see full shared / unique skills
- Highlight interesting examples (high Jaccard + different family)

### 4. Skill Explorer (bonus)
- Select one or more skills
- Show:
  - How often it appears
  - Top co-occurring skills (from association rules)
  - Example job titles that request it

### 5. Optional: Simple Skill Gap Demo (if time)
- Text area to paste skills or CV snippet
- Dropdown to choose target job family
- Show missing skills ranked by frequency in that family

## Technical Requirements
- Use Streamlit
- Use pandas for data loading
- Use plotly or altair for charts (preferred)
- Cache data loading with `@st.cache_data`
- Make the UI clean and professional (sidebar filters, clear titles, good layout)
- Handle large tables gracefully (pagination or limiting rows)
- Add a short “How to read this” note on RQ1 and RQ2 pages

## File to Generate
Create a single file: `dashboard.py`

It should be runnable with:
```bash
streamlit run dashboard.py