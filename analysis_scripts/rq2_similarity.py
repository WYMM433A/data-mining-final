"""
RQ2: Which postings have similar requirements despite different titles?
Jaccard (primary) + cosine similarity, top-k neighbors, cross-title pairs.

Usage (from project root):
    python analysis_scripts/rq2_similarity.py

Outputs go to outputs/12_similarity/
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
MATRIX_PATH = Path("outputs/09_job_skill_matrix/job_skill_matrix_description_level.csv")
META_PATH = Path("outputs/09_job_skill_matrix/job_metadata.csv")
OUT_DIR = Path("outputs/12_similarity")
OUT_DIR.mkdir(parents=True, exist_ok=True)

MIN_SKILLS = 3
TOP_K = 10
# Optional: only keep pairs above this Jaccard for the final CSV (to reduce size)
MIN_JACCARD_TO_SAVE = 0.25

# ---------------------------------------------------------------------------
# Load
# ---------------------------------------------------------------------------
print("Loading data...")
df = pd.read_csv(MATRIX_PATH)
meta = pd.read_csv(META_PATH)

meta_cols = ["job_id", "description_group_id", "job_family"]
skill_cols = [c for c in df.columns if c not in meta_cols]

# Merge metadata (titles, etc.)
df = df.merge(meta[["job_id", "title", "company", "location"]], on="job_id", how="left")

# Filter to postings with enough skills
skill_counts = df[skill_cols].sum(axis=1)
keep = skill_counts >= MIN_SKILLS
df = df.loc[keep].reset_index(drop=True)
print(f"Postings after min-skills filter: {len(df)}")

X = df[skill_cols].astype(np.float32).values
sparse_X = csr_matrix(X)

# ---------------------------------------------------------------------------
# Similarity matrices (chunked to control memory)
# ---------------------------------------------------------------------------
print("Computing cosine similarity (chunked)...")
n = sparse_X.shape[0]
cosine_sim = cosine_similarity(sparse_X, dense_output=False)  # sparse result

# Jaccard: intersection / union
# For binary: |A∩B| / (|A| + |B| - |A∩B|)
print("Computing Jaccard...")
row_sums = np.asarray(sparse_X.sum(axis=1)).ravel()  # |A| for each posting

# We will compute top-k on the fly to avoid materializing a full dense matrix
def top_k_jaccard_and_cosine(i, top_k=TOP_K):
    """Return top-k neighbors for posting i (excluding self and same description group)."""
    # Intersection counts
    inter = sparse_X.dot(sparse_X[i].T).toarray().ravel()
    unions = row_sums + row_sums[i] - inter
    # Avoid division by zero
    jaccard = np.divide(inter, unions, out=np.zeros_like(inter), where=unions > 0)
    # Cosine from the precomputed sparse matrix (row i)
    cos = cosine_sim.getrow(i).toarray().ravel()

    # Mask: self and same description_group
    group = df.loc[i, "description_group_id"]
    mask = (df["description_group_id"] == group).values
    jaccard[mask] = -1
    cos[mask] = -1

    # Top-k by Jaccard
    idx = np.argpartition(-jaccard, top_k)[:top_k]
    idx = idx[np.argsort(-jaccard[idx])]
    return idx, jaccard[idx], cos[idx]

# ---------------------------------------------------------------------------
# Build pairs
# ---------------------------------------------------------------------------
print(f"Finding top-{TOP_K} neighbors for each posting...")
records = []

for i in range(n):
    if i % 500 == 0:
        print(f"  processed {i}/{n}")
    neigh_idx, jacc_vals, cos_vals = top_k_jaccard_and_cosine(i)

    row_i = df.iloc[i]
    for rank, (j, jac, cos) in enumerate(zip(neigh_idx, jacc_vals, cos_vals), start=1):
        if jac < MIN_JACCARD_TO_SAVE:
            continue
        row_j = df.iloc[j]

        different_family = row_i["job_family"] != row_j["job_family"]
        different_title = (row_i["title"] != row_j["title"]) if pd.notna(row_i["title"]) else False

        # Shared skills
        skills_i = set(row_i[skill_cols][row_i[skill_cols] == 1].index)
        skills_j = set(row_j[skill_cols][row_j[skill_cols] == 1].index)
        shared = sorted(skills_i & skills_j)
        only_i = sorted(skills_i - skills_j)
        only_j = sorted(skills_j - skills_i)

        records.append({
            "job_id_1": row_i["job_id"],
            "title_1": row_i["title"],
            "family_1": row_i["job_family"],
            "job_id_2": row_j["job_id"],
            "title_2": row_j["title"],
            "family_2": row_j["job_family"],
            "rank": rank,
            "jaccard": round(float(jac), 4),
            "cosine": round(float(cos), 4),
            "n_shared": len(shared),
            "shared_skills": ", ".join(shared),
            "only_in_1": ", ".join(only_i),
            "only_in_2": ", ".join(only_j),
            "different_family": different_family,
            "different_title": different_title,
            "cross_title": different_family or different_title,
        })

pairs = pd.DataFrame(records)

# Deduplicate so (A,B) and (B,A) appear only once (keep higher Jaccard)
pairs["pair_key"] = pairs.apply(
    lambda r: tuple(sorted([str(r["job_id_1"]), str(r["job_id_2"])])), axis=1
)
pairs = pairs.sort_values("jaccard", ascending=False).drop_duplicates("pair_key")
pairs = pairs.drop(columns=["pair_key"])

pairs.to_csv(OUT_DIR / "similar_pairs.csv", index=False)
print(f"Unique pairs saved: {len(pairs)}")

# Cross-title only
cross = pairs[pairs["cross_title"]].copy()
cross.to_csv(OUT_DIR / "similar_pairs_cross_title.csv", index=False)

print(f"Cross-title pairs: {len(cross)}")
print(f"\nDone. Results in {OUT_DIR}")
print("Main files:")
print("  - similar_pairs.csv")
print("  - similar_pairs_cross_title.csv")
