# RQ3 clustering pilot

Uses all 5,881 description groups for TF-IDF + randomized SVD + K-means,
and a stratified sample of 40 groups per job family for
Jaccard average-linkage hierarchical clustering. The primary `all_matrix_skills`
view uses all 460 skill columns in the current matrix, matching
the feature selection used by the RQ1 association-rule script. The four- and
six-category views are taxonomy-based comparisons with 253
and 313 mapped skills. Job titles and job families are not
clustering features; they appear only afterward to help interpret clusters.

K-means tests k=5, 8, 10, 12, 15 with 3 random starts.
The k=8 profile files are for comparison and readability, not a claim that eight
clusters are best. Average-linkage uses the same k values on the hierarchical sample.
Silhouette and stability results are exploratory and should be read alongside the
cluster profiles, not used as automatic proof of real job types.

Files:

- clustering_feature_columns.json — exact feature names and counts used for each view.
- kmeans_k_selection_metrics.csv — inertia, sampled silhouette, run stability, and
  post-cluster family alignment for each k.
- kmeans_profiles_k8.csv — full-data k=8 cluster sizes, common/distinctive skills,
  and representative titles for interpretation.
- kmeans_assignments_k8.csv — description-group cluster labels for all rows.
- kmeans_profiles_k12.csv — full-data k=12 cluster sizes, skill summaries, family
  counts, and five representative postings per cluster.
- kmeans_assignments_k12.csv — description-group cluster labels for all rows at k=12.
- cluster_keyword_family_crosstab_k12.csv — one table with keyword and job-family
  breakdowns in side-by-side columns for each k=12 cluster. Entries are ranked by
  their counts independently within each cluster; side-by-side rows are not a
  keyword-to-family pairing. A description group can have multiple keywords, so
  keyword shares can add up to more than 100%.
- search_keywords in assignment files — original collection keywords linked through
  listing job IDs. They are provenance only and are not used to form clusters.
- kmeans_boundary_review_k12.csv — the 10% of postings whose skills are nearly as
  close to a second cluster as to their assigned cluster; review these as possible
  boundary cases, not automatic errors.
- kmeans_low_fit_review_k12.csv — the 5% of postings farthest from their assigned
  cluster center; these may be unusual, mixed, or poorly represented by any cluster.
- hierarchical_jaccard_sample_metrics.csv — sample silhouette and family alignment by k.
- hierarchical_jaccard_sample_profiles.csv — skill profiles in sample clusters.
- hierarchical_jaccard_sample_assignments_k8.csv — sample-level labels at k=8.

The full-matrix view uses every skill column in the current description-level
matrix. These outputs are an exploratory
answer to RQ3, not a final validated set of job profiles. Review cluster stability
and examples before naming profiles.
