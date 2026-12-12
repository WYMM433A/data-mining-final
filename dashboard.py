"""IT job-market skill dashboard.

Reads the finished analysis files and visualizes RQ1 (association rules),
RQ3 (skill clustering), skill frequencies, a skill explorer, and a simple skill-gap demo.

Run from the project root:

    pip install streamlit pandas plotly
    streamlit run dashboard.py
"""

from __future__ import annotations

import math
import hashlib
import re
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"

# Description-level matrix is the mining population: reposts collapsed,
# family "other" removed, postings with fewer than three skills removed.
MATRIX_PATH = OUT / "09_job_skill_matrix" / "job_skill_matrix_description_level.csv"
METADATA_PATH = OUT / "09_job_skill_matrix" / "job_metadata.csv"
SHORTLIST_PATH = OUT / "09_job_skill_matrix" / "skill_shortlist_final.csv"
RULES_OVERALL_PATH = OUT / "11_association_rules" / "rules_overall.csv"
RULES_FAMILY_PATH = OUT / "11_association_rules" / "rules_all_families.csv"
RQ3_DIR = OUT / "11_rq3_clustering_pilot"
RQ3_METRICS_PATH = RQ3_DIR / "kmeans_k_selection_metrics.csv"
RQ3_PROFILES_K8_PATH = RQ3_DIR / "kmeans_profiles_k8.csv"
RQ3_PROFILES_K12_PATH = RQ3_DIR / "kmeans_profiles_k12.csv"
RQ3_ASSIGNMENTS_K12_PATH = RQ3_DIR / "kmeans_assignments_k12.csv"
RQ3_BOUNDARY_PATH = RQ3_DIR / "kmeans_boundary_review_k12.csv"
RQ3_LOW_FIT_PATH = RQ3_DIR / "kmeans_low_fit_review_k12.csv"
RQ3_CROSSTAB_PATH = RQ3_DIR / "cluster_keyword_family_crosstab_k12.csv"
RQ3_HIER_METRICS_PATH = RQ3_DIR / "hierarchical_jaccard_sample_metrics.csv"
RQ3_HIER_PROFILES_PATH = RQ3_DIR / "hierarchical_jaccard_sample_profiles.csv"
NEW_RQ3_DIR = OUT / "13_rq3_clustering"
NEW_RQ3_METRICS_PATH = NEW_RQ3_DIR / "comparison_metrics.csv"
NEW_RQ3_PROFILES_PATH = NEW_RQ3_DIR / "pca_k15_description_profiles.csv"
NEW_RQ3_ASSIGNMENTS_PATH = NEW_RQ3_DIR / "assignments.csv"
NEW_RQ3_HIER_METRICS_PATH = NEW_RQ3_DIR / "hierarchical_metrics.csv"
NEW_RQ3_HIER_ASSIGNMENTS_PATH = NEW_RQ3_DIR / "hierarchical_assignments.csv"
NEW_RQ3_BOUNDARY_PATH = NEW_RQ3_DIR / "pca_k15_boundary_review.csv"
NEW_RQ3_LOW_FIT_PATH = NEW_RQ3_DIR / "pca_k15_low_fit_review.csv"

META_COLS = ["job_id", "description_group_id", "job_family"]
RULE_COLS = [
    "support",
    "confidence",
    "lift",
    "antecedents_str",
    "consequents_str",
    "rule_size",
]

# Official family codes, with short labels that fit a chart axis.
FAMILY_LABELS = {
    "software": "Software",
    "ai_ml": "AI & ML",
    "cloud_devops": "Cloud & DevOps",
    "database_data": "Database",
    "data_bi": "Data & BI",
    "cyber_network": "Cyber & Network",
    "qa_testing": "QA & Testing",
    "enterprise_it": "Enterprise IT",
    "other": "Other",
}

# Product-style names that should not be title-cased.
KEEP_CASE = {"dbt", "npm", "pgvector", "ggplot2", "k6"}

CATEGORY_COLORS = {
    "Programming Languages": "#1F6F8B",
    "Frameworks & Libraries": "#C46B2C",
    "Platforms & Infrastructure": "#2F7D4F",
    "Software & Tools": "#5C4B8A",
    "Technical Concepts": "#8A5A44",
    "Technical Practices": "#9C3B4A",
}
BAR_COLOR = "#1F6F8B"
RQ3_CLUSTER_COLORS = [
    "#1F77B4",
    "#FF7F0E",
    "#2CA02C",
    "#D62728",
    "#9467BD",
    "#8C564B",
    "#E377C2",
    "#7F7F7F",
    "#BCBD22",
    "#17BECF",
    "#4E79A7",
    "#F28E2B",
]
DEFAULT_NODE = "#5E6A73"

PAGES = [
    "Overview",
    "RQ1 · Skills together",
    "RQ2 · Skill clusters",
    "Skill explorer",
    "Skill gap",
]

# FP-Growth thresholds used to produce the rule files.
OVERALL_MIN_SUPPORT = 0.02
FAMILY_MIN_SUPPORT = 0.05


def pretty_skill(name: str) -> str:
    """Turn a canonical column name into a readable label."""
    raw = str(name)
    text = raw.replace("_", " ")
    if raw.islower() and raw not in KEEP_CASE:
        return text.title()
    return text


def family_label(code: str) -> str:
    return FAMILY_LABELS.get(str(code), str(code).replace("_", " ").title())


def split_skills(text) -> list[str]:
    if text is None or (isinstance(text, float) and math.isnan(text)):
        return []
    raw = str(text).strip()
    if not raw or raw.lower() == "nan":
        return []
    return [part.strip() for part in raw.split(",") if part.strip()]


def pretty_skill_list(text) -> str:
    return ", ".join(pretty_skill(part) for part in split_skills(text))


def skill_variants(skill: str) -> list[str]:
    """Spellings a CV is likely to use for one canonical skill."""
    pretty = skill.replace("_", " ")
    found = {pretty}
    outside = re.sub(r"\s*\([^)]*\)", "", pretty).strip()
    if outside:
        found.add(outside)
    paren = re.search(r"\(([^)]+)\)", pretty)
    if paren and len(paren.group(1).strip()) >= 2:
        found.add(paren.group(1).strip())
    for variant in list(found):
        if "-" in variant:
            found.add(variant.replace("-", "/"))
            found.add(variant.replace("-", " "))
            found.add(variant.replace("-", ""))
    return [variant for variant in found if variant]


def compile_skill_patterns(skills: list[str]) -> list[tuple[str, re.Pattern]]:
    """Longest spelling first, so 'SQL Server' wins over 'SQL'."""
    pairs = []
    for skill in skills:
        for variant in skill_variants(skill):
            pairs.append((skill, variant))
    pairs.sort(key=lambda item: len(item[1]), reverse=True)
    compiled = []
    seen = set()
    for skill, variant in pairs:
        key = (skill, variant.lower())
        if key in seen:
            continue
        seen.add(key)
        pattern = re.compile(
            rf"(?<![A-Za-z0-9_]){re.escape(variant)}(?![A-Za-z0-9_])",
            re.IGNORECASE,
        )
        compiled.append((skill, pattern))
    return compiled


def extract_skills(text: str, patterns: list[tuple[str, re.Pattern]]) -> list[str]:
    """Find dictionary skills in free text. Longer names claim their span first."""
    if not text or not str(text).strip():
        return []
    occupied = bytearray(len(text))
    found: list[str] = []
    seen: set[str] = set()
    for skill, pattern in patterns:
        for match in pattern.finditer(text):
            start, end = match.span()
            if any(occupied[start:end]):
                continue
            occupied[start:end] = b"\x01" * (end - start)
            if skill not in seen:
                seen.add(skill)
                found.append(skill)
    return found


def series_has_token(series: pd.Series, skill: str) -> pd.Series:
    pattern = rf"(?:^|,\s*){re.escape(skill)}(?:\s*,|$)"
    return series.fillna("").str.contains(pattern, regex=True)


def prefer_higher_confidence(rules: pd.DataFrame) -> pd.DataFrame:
    """Keep one direction of each A ↔ B pairing.

    Lift is the same in both directions, so both would otherwise tie.
    The kept row is the direction with higher confidence.
    """
    if rules.empty:
        return rules
    frame = rules.copy()
    frame["_pair"] = [
        tuple(sorted((str(left), str(right))))
        for left, right in zip(frame["antecedents_str"], frame["consequents_str"])
    ]
    frame = frame.sort_values(
        ["confidence", "support", "rule_label"],
        ascending=[False, False, True],
    )
    return frame.drop_duplicates("_pair", keep="first").drop(columns="_pair")


def _norm_skill_text(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(text).lower())


def resolve_skill_keyword(keyword: str, skill_cols: list[str], skill_freq: pd.Series) -> tuple[str | None, list[str]]:
    """Match a typed keyword to a canonical skill.

    An exact name wins, including short aliases such as AI. A partial match
    is used only when the keyword is at least three characters and nothing
    matches exactly.
    """
    raw = keyword.strip()
    if not raw:
        return None, []
    norm = _norm_skill_text(raw)
    exact: list[str] = []
    partial: list[str] = []
    for skill in skill_cols:
        variant_norms = {_norm_skill_text(variant) for variant in skill_variants(skill)}
        variant_norms.add(_norm_skill_text(skill))
        if norm in variant_norms:
            exact.append(skill)
        elif len(norm) >= 3 and any(norm in variant for variant in variant_norms):
            partial.append(skill)

    def by_frequency(names: list[str]) -> list[str]:
        return sorted(names, key=lambda name: (-int(skill_freq.get(name, 0)), pretty_skill(name).lower()))

    if len(exact) == 1:
        return exact[0], []
    if len(exact) > 1:
        return None, by_frequency(exact)
    if len(partial) == 1:
        return partial[0], []
    return None, by_frequency(partial)


def direct_connections(rules: pd.DataFrame, skill: str) -> pd.DataFrame:
    """One-to-one rules that include this skill, one row per partner.

    Both directions share a lift. The row kept is the higher-confidence direction.
    """
    if rules.empty:
        return pd.DataFrame()
    mask = series_has_token(rules["antecedents_str"], skill) | series_has_token(rules["consequents_str"], skill)
    subset = rules.loc[mask]
    if "rule_size" in subset.columns:
        subset = subset.loc[subset["rule_size"] == 2]
    kept = prefer_higher_confidence(subset)
    rows = []
    for row in kept.itertuples(index=False):
        antecedents = split_skills(row.antecedents_str)
        consequents = split_skills(row.consequents_str)
        if len(antecedents) != 1 or len(consequents) != 1:
            continue
        if antecedents[0] == skill:
            partner = consequents[0]
        elif consequents[0] == skill:
            partner = antecedents[0]
        else:
            continue
        rows.append({
            "partner": partner,
            "rule_label": row.rule_label,
            "lift": float(row.lift),
            "confidence": float(row.confidence),
            "support": float(row.support),
        })
    if not rows:
        return pd.DataFrame()
    return (
        pd.DataFrame(rows)
        .sort_values(["lift", "confidence"], ascending=False)
        .reset_index(drop=True)
    )


def explain_rules(rules: pd.DataFrame, n_postings: int, scope: str, limit: int = 8) -> list[str]:
    """One sentence per undirected rule, strongest lift first.

    A→B and B→A share a sentence. The direction with higher lift is stated,
    and the reverse confidence is added when it differs.
    """
    if rules.empty:
        return []
    ordered = rules.sort_values(["lift", "confidence", "support"], ascending=False)
    by_direction = {}
    for row in ordered.itertuples(index=False):
        by_direction.setdefault((row.antecedents_str, row.consequents_str), row)

    lines = []
    seen = set()
    for row in ordered.itertuples(index=False):
        key = tuple(sorted((row.antecedents_str, row.consequents_str)))
        if key in seen:
            continue
        seen.add(key)
        reverse = by_direction.get((row.consequents_str, row.antecedents_str))
        lines.append(_rule_sentence(row, reverse, n_postings, scope))
        if len(lines) >= limit:
            break
    return lines


def _rule_sentence(row, reverse, n_postings: int, scope: str) -> str:
    left = pretty_skill_list(row.antecedents_str)
    right = pretty_skill_list(row.consequents_str)
    approx_n = int(round(float(row.support) * n_postings))
    sentence = (
        f"{scope}, a request for {left} also includes {right} "
        f"{float(row.confidence):.0%} of the time "
        f"(about {approx_n:,} of {n_postings:,} postings, support {float(row.support):.1%}). "
        f"Those skills appear together {float(row.lift):.1f}× as often as they would "
        f"if they were unrelated."
    )
    if reverse is not None and abs(float(reverse.confidence) - float(row.confidence)) >= 0.03:
        sentence += (
            f" The other direction is {float(reverse.confidence):.0%}: "
            f"a request for {pretty_skill_list(reverse.antecedents_str)} also includes "
            f"{pretty_skill_list(reverse.consequents_str)}."
        )
    return sentence


def related_skills(rules: pd.DataFrame, query: list[str], limit: int = 10) -> pd.DataFrame:
    """Skills that share a rule with every selected skill.

    Prefer rules whose left-hand side contains the selection, so confidence
    reads as "postings that ask for the selection also ask for this skill".
    """
    if rules.empty or not query:
        return pd.DataFrame()
    query_set = set(query)
    blob = rules["antecedents_str"].fillna("") + ", " + rules["consequents_str"].fillna("")
    mask = pd.Series(True, index=rules.index)
    for skill in query:
        mask &= series_has_token(blob, skill)
    subset = rules.loc[mask]
    # Exact left-hand side only. Confidence is then "postings with this
    # selection also contain the right-hand side", not a larger itemset.
    directed: dict[str, dict] = {}
    either: dict[str, dict] = {}
    for row in subset.itertuples(index=False):
        antecedents = split_skills(row.antecedents_str)
        consequents = split_skills(row.consequents_str)
        others = [skill for skill in antecedents + consequents if skill not in query_set]
        record_lift = float(row.lift)
        for skill in others:
            record = {
                "skill": skill,
                "lift": record_lift,
                "confidence": float(row.confidence),
                "support": float(row.support),
                "rule": row.rule_label,
            }
            current = either.get(skill)
            if current is None or record["lift"] > current["lift"]:
                either[skill] = record
        if set(antecedents) == query_set:
            for skill in consequents:
                if skill in query_set:
                    continue
                record = {
                    "skill": skill,
                    "lift": record_lift,
                    "confidence": float(row.confidence),
                    "support": float(row.support),
                    "rule": row.rule_label,
                }
                current = directed.get(skill)
                if current is None or record["lift"] > current["lift"]:
                    directed[skill] = record
    chosen = directed if directed else either
    if not chosen:
        return pd.DataFrame()
    frame = pd.DataFrame(chosen.values()).sort_values(
        ["lift", "confidence"], ascending=False
    )
    frame["directed"] = bool(directed)
    return frame.head(limit).reset_index(drop=True)


def prepare_rules(frame: pd.DataFrame, family: str | None = None) -> pd.DataFrame:
    keep = [col for col in RULE_COLS if col in frame.columns]
    out = frame[keep].copy()
    if family is not None:
        out["job_family"] = family
    elif "job_family" in frame.columns:
        out["job_family"] = frame["job_family"].values
    out["rule_label"] = [
        pretty_skill_list(left) + " → " + pretty_skill_list(right)
        for left, right in zip(out["antecedents_str"], out["consequents_str"])
    ]
    return out


def build_bundle() -> dict:
    """Load every file the pages need. Cached by Streamlit in load_bundle()."""
    required = [
        MATRIX_PATH,
        METADATA_PATH,
        SHORTLIST_PATH,
        RULES_OVERALL_PATH,
        RULES_FAMILY_PATH,
    ]
    missing = [str(path.relative_to(ROOT)) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing data files:\n" + "\n".join(missing))

    matrix = pd.read_csv(MATRIX_PATH)
    skill_cols = [col for col in matrix.columns if col not in META_COLS]
    counts = matrix[skill_cols].sum(axis=1)
    metadata = pd.read_csv(METADATA_PATH)
    shortlist = pd.read_csv(SHORTLIST_PATH)
    categories = dict(zip(shortlist["canonical_skill"], shortlist["category"]))

    rules_overall = prepare_rules(
        pd.read_csv(RULES_OVERALL_PATH, usecols=RULE_COLS),
        family="all",
    )
    family_cols = RULE_COLS + ["job_family"]
    rules_family = prepare_rules(pd.read_csv(RULES_FAMILY_PATH, usecols=family_cols))

    return {
        "matrix": matrix,
        "skill_cols": skill_cols,
        "skill_freq": matrix[skill_cols].sum().astype(int).sort_values(ascending=False),
        "family_counts": matrix.groupby("job_family")[skill_cols].sum().astype(int),
        "family_sizes": matrix.groupby("job_family").size().astype(int),
        "median_skills": float(counts.median()),
        "metadata": metadata,
        "n_listings": int(len(metadata)),
        "n_companies": int(metadata["company"].nunique()),
        "categories": categories,
        "patterns": compile_skill_patterns(skill_cols),
        "rules_overall": rules_overall,
        "rules_family": rules_family,
    }


@st.cache_data(show_spinner=False)
def load_bundle() -> dict:
    return build_bundle()


def style_figure(fig: go.Figure, height: int) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=8, r=72, t=8, b=8),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Segoe UI, sans-serif", size=13, color="#1c2830"),
        showlegend=False,
    )
    fig.update_xaxes(gridcolor="#e6eaee", zeroline=False, automargin=True)
    # "total ascending" puts the longest bar at the top of a horizontal chart.
    fig.update_yaxes(
        gridcolor="#e6eaee",
        zeroline=False,
        categoryorder="total ascending",
        automargin=True,
    )
    return fig


def horizontal_bars(
    labels: list[str],
    values: list[float],
    texts: list[str],
    x_title: str,
    height: int,
    bar_colors: list[str] | None = None,
) -> go.Figure:
    fig = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker_color=BAR_COLOR if bar_colors is None else bar_colors,
            text=texts,
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{y}<br>%{x:,}<extra></extra>",
        )
    )
    fig.update_xaxes(title=x_title)
    return style_figure(fig, height)


def show_table(frame: pd.DataFrame, config: dict | None = None, height: int = 460) -> None:
    st.dataframe(
        frame,
        column_config=config,
        hide_index=True,
        height=height,
        width="stretch",
    )


def inject_css() -> None:
    st.markdown(
        """
        <style>
        .block-container { padding-top: 1.4rem; padding-bottom: 3rem; max-width: 1180px; }
        h1, h2, h3 { letter-spacing: -0.02em; }
        div[data-testid="stMetric"] {
            background: #f4f7f8;
            border: 1px solid #e1e7eb;
            border-radius: 10px;
            padding: 0.55rem 0.8rem;
        }
        div[data-testid="stCaptionContainer"] { color: #4d5b66; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def page_overview(bundle: dict) -> None:
    n_postings = len(bundle["matrix"])
    n_skills = len(bundle["skill_cols"])
    n_families = bundle["family_sizes"].shape[0]
    st.title("IT job market: skills behind the titles")
    st.markdown(
        "US IT job postings, reduced to technical skills. "
        "Association rules show which skills employers ask for together. "
        f"The figures use the description-level matrix: **{n_postings:,} unique postings** "
        "after reposts were collapsed, the “other” family was removed, and postings with "
        f"fewer than three skills were dropped. The collection behind it has "
        f"**{bundle['n_listings']:,} listings** from **{bundle['n_companies']:,} companies**. "
        f"A typical posting lists **{bundle['median_skills']:.0f} skills** (median)."
    )

    c1, c2, c3 = st.columns(3)
    c1.metric("Unique postings", f"{n_postings:,}")
    c2.metric("Skills", f"{n_skills:,}")
    c3.metric("Job families", f"{n_families:,}")

    freq = bundle["skill_freq"]
    top_skill = pretty_skill(freq.index[0])
    top_share = freq.iloc[0] / n_postings
    strongest = bundle["rules_overall"].sort_values("lift", ascending=False).iloc[0]
    st.info(
        f"The most requested skill is **{top_skill}**, in {top_share:.0%} of unique postings. "
        f"The strongest overall association is **{strongest.rule_label}** "
        f"(lift {float(strongest.lift):.1f}, support {float(strongest.support):.1%}). "
        "Lift that high means the two skills rarely appear apart. It does not mean they are common."
    )

    st.subheader("Postings by job family")
    st.caption(
        "Software · AI & ML · Cloud & DevOps · Database · Data & BI · "
        "Cyber & Network · QA & Testing · Enterprise IT. "
        "Counts are unique descriptions in the mining matrix, not raw search hits."
    )
    sizes = bundle["family_sizes"].sort_values(ascending=False)
    family_labels = [family_label(code) for code in sizes.index]
    family_values = [int(value) for value in sizes.values]
    st.plotly_chart(
        horizontal_bars(
            family_labels,
            family_values,
            [f"{value:,}" for value in family_values],
            "Unique postings",
            height=380,
        ),
        width="stretch",
    )

    st.subheader("Top 20 skills")
    top = freq.head(20)
    skill_labels = [pretty_skill(name) for name in top.index]
    skill_values = [int(value) for value in top.values]
    skill_text = [f"{value:,}  ({value / n_postings:.0%})" for value in skill_values]
    st.plotly_chart(
        horizontal_bars(skill_labels, skill_values, skill_text, "Unique postings", height=640),
        width="stretch",
    )


def _family_options(bundle: dict) -> list[str]:
    sizes = bundle["family_sizes"].sort_values(ascending=False)
    return [code for code in sizes.index if code in FAMILY_LABELS]


def _rules_for(bundle: dict, family: str) -> pd.DataFrame:
    if family == "all":
        return bundle["rules_overall"]
    return bundle["rules_family"].loc[bundle["rules_family"]["job_family"] == family].copy()


def _population(bundle: dict, family: str) -> int:
    if family == "all":
        return len(bundle["matrix"])
    return int(bundle["family_sizes"].get(family, 0))


def page_rq1(bundle: dict) -> None:
    st.title("RQ1 · Skills frequently requested together")
    st.markdown(
        "Each posting is a basket of skills. FP-Growth finds combinations that clear a support "
        "floor, and the rules below are the ones that also clear confidence and lift floors."
    )
    st.info(
        "**How to read this.** Support is the share of postings that contain every skill in the rule. "
        "Confidence is how often the skills on the right appear when the skills on the left do. "
        "Lift compares that pairing with chance: 1 means no extra association, and higher means "
        "the skills travel together. Overall rules use a 2% support floor. Rules inside one family "
        "use a 5% floor, because a smaller basket needs a higher bar to avoid chance patterns. "
        "Both sets keep confidence of at least 0.40 and lift of at least 1.2. "
        "A rule is an association, not a cause. Click a column header to sort the table."
    )

    options = ["all"] + _family_options(bundle)
    family = st.sidebar.selectbox(
        "Job family",
        options,
        format_func=lambda code: "All families" if code == "all" else family_label(code),
        key="rq1_family",
    )
    min_lift = st.sidebar.slider("Minimum lift", 1.2, 20.0, 2.0, 0.1, key="rq1_lift")
    min_conf = st.sidebar.slider("Minimum confidence (%)", 40, 100, 50, 5, key="rq1_conf") / 100
    min_support = st.sidebar.slider("Minimum support (%)", 2, 20, 2, 1, key="rq1_support") / 100
    rank_by = st.sidebar.selectbox("Rank rules by", ["Lift", "Confidence", "Support"], key="rq1_rank")
    row_cap = st.sidebar.selectbox("Rows to show", [25, 50, 100, 250], index=2, key="rq1_rows")

    rules = _rules_for(bundle, family)
    filtered = rules[
        (rules["lift"] >= min_lift)
        & (rules["confidence"] >= min_conf)
        & (rules["support"] >= min_support)
    ].copy()
    sort_col = {"Lift": "lift", "Confidence": "confidence", "Support": "support"}[rank_by]
    filtered = filtered.sort_values([sort_col, "lift", "confidence"], ascending=False)

    scope = "Across all families" if family == "all" else f"In {family_label(family)} postings"
    n_postings = _population(bundle, family)
    m1, m2, m3 = st.columns(3)
    m1.metric("Rules matching filters", f"{len(filtered):,}")
    m2.metric("Postings in this set", f"{n_postings:,}")
    if family != "all":
        m3.metric("Support floor in the file", "5%")
    else:
        m3.metric("Support floor in the file", "2%")

    if family != "all" and min_support < FAMILY_MIN_SUPPORT:
        st.caption(
            "Family rule files start at 5% support. A support setting below 5% does not "
            "add rules. It only matches what was mined."
        )
    if family == "all" and min_support < OVERALL_MIN_SUPPORT:
        st.caption("Overall rules start at 2% support.")

    if filtered.empty:
        st.warning("No rules match these thresholds. Lower lift, confidence, or support.")
    else:
        _rq1_rule_browser(filtered, bundle, n_postings, scope)

    _rq1_keyword_connections(rules, bundle)
    if not filtered.empty:
        _rq1_rules_table(filtered, rank_by, row_cap)


def _rq1_rule_browser(filtered, bundle, n_postings, scope) -> None:
    chart_col, text_col = st.columns([1.15, 1])
    with chart_col:
        st.subheader("Strongest rules by lift")
        top = (
            prefer_higher_confidence(filtered)
            .sort_values(["lift", "confidence"], ascending=False)
            .head(12)
        )
        fig = go.Figure(
            go.Bar(
                x=top["lift"],
                y=top["rule_label"],
                orientation="h",
                marker=dict(
                    color=top["confidence"],
                    colorscale=[[0, "#d5e4ec"], [1, BAR_COLOR]],
                    cmin=0.4,
                    cmax=1,
                    showscale=False,
                ),
                customdata=list(zip(
                    (top["support"] * 100).round(1),
                    (top["confidence"] * 100).round(0),
                )),
                hovertemplate=(
                    "%{y}<br>Lift %{x:.2f}"
                    "<br>Support %{customdata[0]:.1f}%"
                    "<br>Confidence %{customdata[1]:.0f}%<extra></extra>"
                ),
            )
        )
        fig.update_xaxes(title="Lift")
        style_figure(fig, height=520)
        st.plotly_chart(fig, width="stretch")
        st.caption(
            "Bar color deepens as confidence rises. "
            "Each bar is one skill pairing: when both directions have the same lift, "
            "the chart keeps the direction with higher confidence."
        )

    with text_col:
        st.subheader("In plain language")
        st.caption("Each item pairs A → B with B → A when both rules exist, so the list is not doubled.")
        lines = explain_rules(filtered, n_postings, scope, limit=8)
        st.markdown("\n\n".join(f"{i}. {line}" for i, line in enumerate(lines, 1)))

    with st.expander("Skill link map for the strongest rules", expanded=False):
        fig = rule_network(filtered, bundle["categories"])
        if fig is None:
            st.caption("Not enough skill pairs to draw a map at these thresholds.")
        else:
            st.plotly_chart(fig, width="stretch")
            st.caption(
                "Each line is a rule among the strongest matches. Node color is the skill category. "
                "Hover a node or the midpoint of a line for the lift."
            )


def _rq1_rules_table(filtered: pd.DataFrame, rank_by: str, row_cap: int) -> None:
    st.subheader("Association rules")
    shown = filtered.head(int(row_cap))
    st.caption(
        f"Showing {len(shown):,} of {len(filtered):,} matching rules, ranked by {rank_by.lower()}."
    )
    view = pd.DataFrame(
        {
            "Rule": shown["rule_label"].tolist(),
            "Support (%)": (shown["support"] * 100).round(2).tolist(),
            "Confidence (%)": (shown["confidence"] * 100).round(1).tolist(),
            "Lift": shown["lift"].round(2).tolist(),
        }
    )
    show_table(
        view,
        config={
            "Support (%)": st.column_config.NumberColumn(format="%.2f", help="Percent of postings in this set that contain the full rule."),
            "Confidence (%)": st.column_config.NumberColumn(format="%.1f", help="Percent of postings with the left-hand skills that also have the right-hand skills."),
            "Lift": st.column_config.NumberColumn(format="%.2f", help="How many times more often the skills co-occur than chance. Above 1 is a positive association."),
        },
    )


def _rq1_keyword_connections(rules: pd.DataFrame, bundle: dict) -> None:
    """Look up the skills that share a direct rule with a typed keyword."""
    st.subheader("Connected skills")
    st.markdown(
        "Type a skill. The list shows skills that share a one-to-one rule with it "
        "in the mined results for the family selected in the sidebar. "
        "When both directions have the same lift, the higher-confidence direction is kept."
    )
    keyword = st.text_input(
        "Skill keyword",
        placeholder="e.g. css",
        key="rq1_keyword",
    )
    chosen, options = resolve_skill_keyword(keyword, bundle["skill_cols"], bundle["skill_freq"])
    if not keyword.strip():
        st.caption("Try css. The strongest direct connection in the full market is HTML.")
        return
    if chosen is None and options:
        pick_key = "rq1_keyword_pick"
        if pick_key in st.session_state and st.session_state[pick_key] not in options:
            st.session_state[pick_key] = options[0]
        chosen = st.selectbox(
            "Matching skills",
            options,
            format_func=pretty_skill,
            key=pick_key,
        )
    elif chosen is None:
        st.warning("No dictionary skill matches that keyword. Try the skill name, such as css, python, or kubernetes.")
        return

    links = direct_connections(rules, chosen)
    if links.empty:
        st.info(
            f"No one-to-one rule for {pretty_skill(chosen)} in this family "
            "cleared the mining thresholds."
        )
        return

    best = links.iloc[0]
    st.markdown(
        f"**{best.rule_label}** is the strongest direct link "
        f"(lift {best.lift:.1f}, confidence {best.confidence:.0%})."
    )
    chart = links.head(12)
    fig = go.Figure(
        go.Bar(
            x=chart["lift"],
            y=[pretty_skill(skill) for skill in chart["partner"]],
            orientation="h",
            marker=dict(
                color=chart["confidence"],
                colorscale=[[0, "#d5e4ec"], [1, BAR_COLOR]],
                cmin=0.4,
                cmax=1,
                showscale=False,
            ),
            customdata=list(zip(
                chart["rule_label"],
                (chart["confidence"] * 100).round(0),
                (chart["support"] * 100).round(1),
            )),
            hovertemplate=(
                "%{customdata[0]}<br>Lift %{x:.2f}"
                "<br>Confidence %{customdata[1]:.0f}%"
                "<br>Support %{customdata[2]:.1f}%<extra></extra>"
            ),
        )
    )
    fig.update_xaxes(title="Lift")
    style_figure(fig, height=max(280, 48 * len(chart) + 80))
    st.plotly_chart(fig, width="stretch")
    view = pd.DataFrame({
        "Connected skill": [pretty_skill(skill) for skill in links["partner"]],
        "Rule": links["rule_label"],
        "Lift": links["lift"].round(2),
        "Confidence (%)": (links["confidence"] * 100).round(1),
        "Support (%)": (links["support"] * 100).round(2),
    })
    show_table(view, height=min(80 + 36 * len(view), 480))


def rule_network(rules: pd.DataFrame, categories: dict) -> go.Figure | None:
    """Circular map of the strongest filtered rules, capped so labels stay readable."""
    edges: dict[tuple[str, str], float] = {}
    nodes: set[str] = set()
    for row in rules.sort_values("lift", ascending=False).itertuples(index=False):
        antecedents = split_skills(row.antecedents_str)
        consequents = split_skills(row.consequents_str)
        incoming = set(antecedents) | set(consequents)
        if len(nodes | incoming) > 16 and nodes:
            continue
        nodes |= incoming
        for left in antecedents:
            for right in consequents:
                if left == right:
                    continue
                key = tuple(sorted((left, right)))
                edges[key] = max(float(row.lift), edges.get(key, 0.0))
        if len(edges) >= 20:
            break
    if len(nodes) < 2 or not edges:
        return None

    degree = {node: 0 for node in nodes}
    for left, right in edges:
        degree[left] += 1
        degree[right] += 1
    ordered = sorted(nodes, key=lambda node: (-degree[node], pretty_skill(node)))
    pos = {}
    count = len(ordered)
    for i, node in enumerate(ordered):
        angle = -math.pi / 2 + 2 * math.pi * i / count
        pos[node] = (math.cos(angle), math.sin(angle))

    line_x: list[float | None] = []
    line_y: list[float | None] = []
    mid_x, mid_y, mid_text = [], [], []
    for (left, right), lift in edges.items():
        x0, y0 = pos[left]
        x1, y1 = pos[right]
        line_x += [x0, x1, None]
        line_y += [y0, y1, None]
        mid_x.append((x0 + x1) / 2)
        mid_y.append((y0 + y1) / 2)
        mid_text.append(f"{pretty_skill(left)} — {pretty_skill(right)}<br>Lift {lift:.1f}")

    def text_position(x: float, y: float) -> str:
        if abs(x) > abs(y):
            return "middle right" if x > 0 else "middle left"
        return "top center" if y >= 0 else "bottom center"

    present_categories = []
    for node in ordered:
        category = categories.get(node, "Other")
        if category not in present_categories:
            present_categories.append(category)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=line_x, y=line_y, mode="lines",
        line=dict(color="#c3ced6", width=1.6),
        hoverinfo="skip", showlegend=False,
    ))
    fig.add_trace(go.Scatter(
        x=mid_x, y=mid_y, mode="markers",
        marker=dict(size=10, color=BAR_COLOR, opacity=0),
        text=mid_text, hoverinfo="text", showlegend=False,
    ))
    for category in present_categories:
        members = [node for node in ordered if categories.get(node, "Other") == category]
        fig.add_trace(go.Scatter(
            x=[pos[node][0] for node in members],
            y=[pos[node][1] for node in members],
            mode="markers+text",
            name=category,
            text=[pretty_skill(node) for node in members],
            textposition=[text_position(*pos[node]) for node in members],
            textfont=dict(size=11),
            marker=dict(
                size=14,
                color=CATEGORY_COLORS.get(category, DEFAULT_NODE),
                line=dict(width=1, color="white"),
            ),
            hovertext=[f"{pretty_skill(node)}<br>{category}" for node in members],
            hoverinfo="text",
        ))
    fig.update_layout(
        height=560,
        margin=dict(l=8, r=8, t=8, b=8),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Segoe UI, sans-serif", size=12, color="#1c2830"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        xaxis=dict(visible=False, range=[-1.85, 1.85]),
        yaxis=dict(visible=False, range=[-1.55, 1.55], scaleanchor="x"),
    )
    return fig


def _titles_for(bundle: dict, skills: list[str], family: str) -> pd.DataFrame:
    matrix = bundle["matrix"]
    mask = matrix[skills].eq(1).all(axis=1)
    if family != "all":
        mask &= matrix["job_family"] == family
    groups = set(matrix.loc[mask, "description_group_id"])
    meta = bundle["metadata"]
    hits = meta.loc[meta["description_group_id"].isin(groups)]
    if family != "all":
        hits = hits.loc[hits["job_family"] == family]
    if hits.empty:
        return hits
    summary = (
        hits.groupby(["title", "job_family"], as_index=False)
        .agg(listings=("job_id", "size"), example_company=("company", "first"), example_location=("location", "first"))
        .sort_values("listings", ascending=False)
        .head(12)
    )
    summary["job_family"] = summary["job_family"].map(family_label)
    summary = summary.rename(columns={
        "title": "Title",
        "job_family": "Family",
        "listings": "Listings",
        "example_company": "Example company",
        "example_location": "Example location",
    })
    return summary


def page_explorer(bundle: dict) -> None:
    st.title("Skill explorer")
    st.markdown(
        "Pick one or more skills. The page shows how often they are requested, "
        "which skills share an association rule with them, and example titles."
    )

    options = sorted(bundle["skill_cols"], key=lambda name: pretty_skill(name).lower())
    default = [name for name in ("Docker", "Kubernetes") if name in options]
    selected = st.sidebar.multiselect(
        "Skills",
        options,
        default=default,
        format_func=pretty_skill,
        key="explore_skills",
        placeholder="Search skills",
    )
    family_options = ["all"] + _family_options(bundle)
    family = st.sidebar.selectbox(
        "Count within",
        family_options,
        format_func=lambda code: "All families" if code == "all" else family_label(code),
        key="explore_family",
    )

    if not selected:
        st.info("Choose at least one skill in the sidebar.")
        return

    n_postings = _population(bundle, family)
    if family == "all":
        counts = bundle["skill_freq"]
    else:
        counts = bundle["family_counts"].loc[family]

    if len(selected) == 1:
        count = int(counts[selected[0]])
        c1, c2 = st.columns(2)
        c1.metric("Postings requesting it", f"{count:,}")
        c2.metric("Share of this set", f"{count / n_postings:.1%}" if n_postings else "—")
    else:
        matrix = bundle["matrix"]
        mask = matrix[selected].eq(1).all(axis=1)
        if family != "all":
            mask &= matrix["job_family"] == family
        together = int(mask.sum())
        c1, c2 = st.columns(2)
        c1.metric("Postings requesting all of them", f"{together:,}")
        c2.metric("Share of this set", f"{together / n_postings:.1%}" if n_postings else "—")
        freq_view = pd.DataFrame({
            "Skill": [pretty_skill(skill) for skill in selected],
            "Postings": [int(counts[skill]) for skill in selected],
            "Share (%)": [round(100 * int(counts[skill]) / n_postings, 1) if n_postings else 0 for skill in selected],
        }).sort_values("Postings", ascending=False)
        show_table(freq_view, height=min(80 + 36 * len(freq_view), 320))

    scope = "all families" if family == "all" else family_label(family)
    st.caption(f"Frequencies are unique postings in {scope} ({n_postings:,} postings).")

    rules = _rules_for(bundle, family)
    related = related_skills(rules, selected, limit=10)
    st.subheader("Top co-occurring skills")
    if related.empty:
        st.caption(
            "No mined rule contains every selected skill. "
            "The skill may be rarer than the support floor (2% overall, 5% inside a family)."
        )
    else:
        directed = bool(related["directed"].iloc[0])
        if directed:
            st.caption(
                "The left-hand side of each example rule is exactly the selected skills. "
                "Confidence is how often that rule’s full right-hand side appears with them. "
                "When the right-hand side lists several skills, the confidence belongs to the set."
            )
        else:
            st.caption(
                "No mined rule has exactly these skills on the left-hand side. "
                "The list is other skills that share some rule with the selection. "
                "Confidence belongs to the example rule, not automatically to "
                "“selection → related skill”."
            )
        chart = related
        fig = go.Figure(
            go.Bar(
                x=chart["lift"],
                y=[pretty_skill(skill) for skill in chart["skill"]],
                orientation="h",
                marker_color=BAR_COLOR,
                customdata=list(zip(
                    (chart["confidence"] * 100).round(0),
                    (chart["support"] * 100).round(1),
                )),
                hovertemplate=(
                    "%{y}<br>Lift %{x:.2f}"
                    "<br>Confidence %{customdata[0]:.0f}%"
                    "<br>Support %{customdata[1]:.1f}%<extra></extra>"
                ),
            )
        )
        fig.update_xaxes(title="Lift of the strongest rule")
        style_figure(fig, height=80 + 36 * len(chart))
        st.plotly_chart(fig, width="stretch")
        view = pd.DataFrame({
            "Related skill": [pretty_skill(skill) for skill in related["skill"]],
            "Lift": related["lift"].round(2),
            "Confidence (%)": (related["confidence"] * 100).round(1),
            "Support (%)": (related["support"] * 100).round(2),
            "Example rule": related["rule"],
        })
        show_table(view, height=min(80 + 36 * len(view), 420))

    st.subheader("Example job titles")
    titles = _titles_for(bundle, selected, family)
    if titles.empty:
        st.caption("No posting in this set requests every selected skill.")
    else:
        ask = "this skill" if len(selected) == 1 else "all of the selected skills"
        st.caption(f"Titles whose description asks for {ask}. Listings are rows in the metadata file, so reposts count here.")
        show_table(titles, height=420)


def page_gap(bundle: dict) -> None:
    st.title("Skill gap demo")
    st.markdown(
        "Paste a skill list or a short CV snippet. The matcher looks for the "
        f"{len(bundle['skill_cols']):,} skill columns in the current matrix, "
        "then compares them with the skills that family actually requests."
    )
    st.caption(
        "This ranks missing skills by how often the family mentions them. "
        "It is not a hiring score, and a phrase outside the dictionary is ignored."
    )

    families = _family_options(bundle)
    family = st.sidebar.selectbox(
        "Target job family",
        families,
        format_func=family_label,
        key="gap_family",
    )
    text = st.text_area(
        "Skills or CV snippet",
        height=160,
        placeholder="Python, SQL, Excel, Tableau, Power BI\n\nOr paste a short experience paragraph.",
        key="gap_text",
    )
    show_n = st.sidebar.slider("Missing skills to show", 5, 25, 15, 1, key="gap_n")

    matched = extract_skills(text, bundle["patterns"])
    n_family = int(bundle["family_sizes"][family])
    counts = bundle["family_counts"].loc[family]
    categories = bundle["categories"]

    if not str(text).strip():
        st.info(f"No skills pasted yet. The chart shows what {family_label(family)} postings ask for most often.")
    elif not matched:
        st.warning(
            "No dictionary skills were recognized. Try a comma-separated list such as "
            "Python, SQL, Docker, Kubernetes."
        )
    else:
        st.markdown(
            f"**{len(matched)} dictionary skills recognized:** "
            + ", ".join(pretty_skill(skill) for skill in sorted(matched, key=lambda s: pretty_skill(s).lower()))
        )

    matched_set = set(matched)
    ranking = counts.sort_values(ascending=False)
    top_common = list(ranking.head(15).index)
    covered = [skill for skill in top_common if skill in matched_set]
    if str(text).strip() and matched:
        st.caption(
            f"{len(covered)} of the 15 most common {family_label(family)} skills "
            f"are in the text ({n_family:,} postings in this family)."
        )

    if matched:
        have = counts.loc[list(matched)].sort_values(ascending=False)
        have_view = pd.DataFrame({
            "Skill you listed": [pretty_skill(skill) for skill in have.index],
            "Category": [categories.get(skill, "") for skill in have.index],
            "Postings in family": [int(value) for value in have.values],
            "Share of family (%)": [round(100 * int(value) / n_family, 1) for value in have.values],
        })
        st.subheader("Skills from your text that this family requests")
        show_table(have_view, height=min(80 + 36 * len(have_view), 360))

    missing = [(skill, int(count)) for skill, count in ranking.items() if skill not in matched_set and count > 0]
    missing = missing[: int(show_n)]
    st.subheader(f"Common {family_label(family)} skills not in the text")
    if not missing:
        st.success("Every skill this family requests is already in the text.")
        return
    labels = [pretty_skill(skill) for skill, _ in missing]
    values = [count for _, count in missing]
    texts = [f"{count:,}  ({count / n_family:.0%})" for count in values]
    st.plotly_chart(
        horizontal_bars(labels, values, texts, f"Postings in {family_label(family)}", height=80 + 32 * len(labels)),
        width="stretch",
    )
    gap_view = pd.DataFrame({
        "Missing skill": [pretty_skill(skill) for skill, _ in missing],
        "Category": [categories.get(skill, "") for skill, _ in missing],
        "Postings in family": [count for _, count in missing],
        "Share of family (%)": [round(100 * count / n_family, 1) for _, count in missing],
    })
    show_table(gap_view, height=min(80 + 36 * len(gap_view), 520))


# Semicolons separate skills and also sit inside each K-means skill stat,
# so this finds whole "name (cluster …; overall …; lift …)" records.
_DISTINCTIVE_FIND = re.compile(
    r"(?P<name>[^;]+?) \((?:cluster )?(?P<in_cluster>[\d.]+)%"
    r"(?:; overall (?P<overall>[\d.]+)%)?; lift (?P<lift>[\d.]+)\)"
)
_COMMON_RE = re.compile(r"^(?P<name>.+?) \((?P<share>[\d.]+)%\)$")
_EXAMPLE_RE = re.compile(r"^(?P<job_id>\d+): (?P<title>.+) \[(?P<family>[^\]]+)\]$")
RQ3_VIEWS = ["six_categories", "four_categories"]
RQ3_VIEW_TITLES = {
    "six_categories": "Six categories",
    "four_categories": "Four categories",
}
# The pilot draws silhouette on this many rows and restarts K-means this many times.
RQ3_SILHOUETTE_SAMPLE = 600
RQ3_KMEANS_RUNS = 3
RQ3_HIER_PER_FAMILY = 40


def _blank(value) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    text = str(value).strip()
    return text == "" or text.lower() == "nan"


def _semi_parts(value) -> list[str]:
    if _blank(value):
        return []
    return [part.strip() for part in str(value).split(";") if part.strip()]


def _view_title(code: str, metrics: pd.DataFrame) -> str:
    sub = metrics.loc[metrics["category_view"] == code]
    skills = int(sub["skill_columns"].iloc[0]) if len(sub) else 0
    return f"{RQ3_VIEW_TITLES.get(code, code)} ({skills} skills)"


def _best_k(metrics: pd.DataFrame, view: str, column: str) -> tuple[int, float]:
    sub = metrics.loc[metrics["category_view"] == view]
    row = sub.loc[sub[column].idxmax()]
    return int(row["k"]), float(row[column])


def _metric_row(metrics: pd.DataFrame, view: str, k: int) -> pd.Series:
    match = metrics.loc[(metrics["category_view"] == view) & (metrics["k"] == k)]
    return match.iloc[0]


def parse_distinctive_skills(value) -> list[dict]:
    """Parse profile skill text written by the clustering pilot."""
    if _blank(value):
        return []
    found = list(_DISTINCTIVE_FIND.finditer(str(value)))
    if not found:
        return [
            {"name": part, "in_cluster": None, "overall": None, "lift": None}
            for part in _semi_parts(value)
        ]
    parsed = []
    for match in found:
        overall = match.group("overall")
        parsed.append({
            "name": match.group("name").strip(),
            "in_cluster": float(match.group("in_cluster")),
            "overall": None if overall is None else float(overall),
            "lift": float(match.group("lift")),
        })
    return parsed


def parse_common_skills(value) -> list[tuple[str, float]]:
    parsed = []
    for part in _semi_parts(value):
        match = _COMMON_RE.match(part)
        if match:
            parsed.append((match.group("name"), float(match.group("share"))))
        else:
            parsed.append((part, float("nan")))
    return parsed


def parse_family_counts(value) -> list[tuple[str, int]]:
    rows = []
    for part in _semi_parts(value):
        if ": " not in part:
            continue
        code, count = part.rsplit(": ", 1)
        rows.append((code.strip(), int(float(count))))
    return rows


def parse_examples(value) -> list[dict]:
    if _blank(value):
        return []
    rows = []
    for part in str(value).split("|"):
        match = _EXAMPLE_RE.match(part.strip())
        if match:
            rows.append(match.groupdict())
    return rows


def _skill_phrase(items: list[dict], limit: int = 3) -> str:
    names = [pretty_skill(item["name"]) for item in items[:limit]]
    if not names:
        return "no listed distinctive skill"
    if len(names) == 1:
        return names[0]
    return ", ".join(names[:-1]) + " and " + names[-1]


RQ3_CLUSTER_NAMES_K12_SIX = {
    0: "Database administration",
    1: "Salesforce & enterprise platforms",
    2: "Data science & machine learning",
    3: "Data analysis & BI",
    4: "Data engineering & modelling",
    5: "Cloud / DevOps platform",
    6: "ML / AI engineering",
    7: "Network infrastructure & automation",
    8: "Test automation",
    9: "Security operations",
    10: "Front-end web",
    11: "Backend / SRE & distributed systems",
}


def _cluster_profile_name(
    cluster_id: int,
    category_view: str,
    profile_k: int,
    distinctive_skills: list[dict],
) -> str:
    if category_view == "six_categories" and profile_k == 12:
        name = RQ3_CLUSTER_NAMES_K12_SIX.get(cluster_id)
        if name is not None:
            return name
    return _skill_phrase(distinctive_skills, 2)


def _four_six_agreement(path: Path) -> dict | None:
    """ARI between the four- and six-category k=12 labels on the same groups."""
    try:
        from sklearn.metrics import adjusted_rand_score
    except ImportError:
        return None
    frame = pd.read_csv(
        path,
        usecols=["category_view", "description_group_id", "cluster_k12"],
    )
    frame = frame.drop_duplicates(["category_view", "description_group_id"])
    wide = frame.pivot(
        index="description_group_id",
        columns="category_view",
        values="cluster_k12",
    )
    needed = {"four_categories", "six_categories"}
    if not needed.issubset(set(wide.columns)):
        return None
    aligned = wide.loc[:, ["four_categories", "six_categories"]].dropna()
    if aligned.empty:
        return None
    score = float(adjusted_rand_score(aligned["four_categories"], aligned["six_categories"]))
    return {"ari": score, "groups": int(len(aligned))}


def _grouped_k_bars(frame: pd.DataFrame, value_col: str, y_title: str) -> go.Figure:
    fig = go.Figure()
    colors = {"six_categories": BAR_COLOR, "four_categories": "#C46B2C"}
    for view in RQ3_VIEWS:
        sub = frame.loc[frame["category_view"] == view].sort_values("k")
        if sub.empty:
            continue
        fig.add_trace(go.Bar(
            x=sub["k"].astype(int).astype(str),
            y=sub[value_col],
            name=RQ3_VIEW_TITLES.get(view, view),
            marker_color=colors.get(view, DEFAULT_NODE),
            text=[f"{value:.3f}" for value in sub[value_col]],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="k=%{x}<br>%{y:.3f}<extra>" + RQ3_VIEW_TITLES.get(view, view) + "</extra>",
        ))
    fig.update_layout(
        barmode="group",
        height=380,
        margin=dict(l=8, r=8, t=28, b=8),
        legend=dict(orientation="h", y=1.14, x=0),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Segoe UI, sans-serif", size=13, color="#1c2830"),
        yaxis_title=y_title,
        xaxis_title="k",
    )
    fig.update_xaxes(type="category", gridcolor="#e6eaee")
    fig.update_yaxes(gridcolor="#e6eaee", zeroline=False, rangemode="tozero")
    return fig


def _review_skill_count(value) -> int:
    return len(_semi_parts(value))


def _metrics_display(metrics: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "View": metrics["category_view"].map(lambda code: RQ3_VIEW_TITLES.get(code, code)),
        "k": metrics["k"].astype(int),
        "Description groups": metrics["description_groups"].astype(int),
        "Skills": metrics["skill_columns"].astype(int),
        "SVD dimensions": metrics["svd_dimensions"].astype(int),
        "SVD variance kept": metrics["approx_explained_variance"],
        "Best-run inertia": metrics["best_run_inertia"].round(1),
        "Sampled silhouette": metrics["sampled_silhouette_euclidean_svd"],
        "Stability (ARI)": metrics["mean_pairwise_run_ARI_stability"],
        "Family purity": metrics["family_purity_after_clustering"],
        "Family NMI": metrics["family_NMI_after_clustering"],
        "Cluster sizes": metrics["cluster_sizes"],
    })


def build_rq3() -> dict:
    required = [
        RQ3_METRICS_PATH,
        RQ3_PROFILES_K8_PATH,
        RQ3_PROFILES_K12_PATH,
        RQ3_ASSIGNMENTS_K12_PATH,
        RQ3_BOUNDARY_PATH,
        RQ3_LOW_FIT_PATH,
        RQ3_CROSSTAB_PATH,
        RQ3_HIER_METRICS_PATH,
        RQ3_HIER_PROFILES_PATH,
    ]
    missing = [str(path.relative_to(ROOT)) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing clustering files:\n" + "\n".join(missing))
    return {
        "metrics": pd.read_csv(RQ3_METRICS_PATH),
        "profiles": {
            8: pd.read_csv(RQ3_PROFILES_K8_PATH),
            12: pd.read_csv(RQ3_PROFILES_K12_PATH),
        },
        "boundary": pd.read_csv(RQ3_BOUNDARY_PATH),
        "low_fit": pd.read_csv(RQ3_LOW_FIT_PATH),
        "crosstab": pd.read_csv(RQ3_CROSSTAB_PATH),
        "hier_metrics": pd.read_csv(RQ3_HIER_METRICS_PATH),
        "hier_profiles": pd.read_csv(RQ3_HIER_PROFILES_PATH),
        "agreement": _four_six_agreement(RQ3_ASSIGNMENTS_K12_PATH),
    }


@st.cache_data(show_spinner="Loading cluster results...")
def load_rq3() -> dict:
    return build_rq3()


def _cluster_card(
    row: pd.Series,
    boundary_n: int | None,
    low_fit_n: int | None,
    max_share: float,
) -> None:
    distinctive = parse_distinctive_skills(row["most_distinctive_skills"])
    common = parse_common_skills(row["most_common_skills"]) if "most_common_skills" in row.index else []
    size = int(row["description_groups"])
    share = float(row["share_of_dataset"])
    top_lift = next((item["lift"] for item in distinctive if item["lift"] is not None), None)
    label = _cluster_profile_name(
        int(row["cluster"]),
        str(row["category_view"]),
        int(row["k"]),
        distinctive,
    )
    with st.container(border=True):
        st.markdown(f"**Cluster {int(row['cluster'])} · {label}**")
        bar = share / max_share if max_share else 0.0
        st.progress(min(max(bar, 0.0), 1.0))
        st.caption(f"{size:,} description groups · {share:.1%} of this view")
        if top_lift is None:
            st.caption("No skill in the profile file reaches the pilot's 10% listing cutoff.")
        else:
            chips = []
            for item in distinctive[:6]:
                overall = ""
                if item["overall"] is not None:
                    overall = f", {item['overall']:.0f}% overall"
                chips.append(
                    f"**{pretty_skill(item['name'])}** ×{item['lift']:.1f} "
                    f"({item['in_cluster']:.0f}% of cluster{overall})"
                )
            st.markdown("Distinctive skills: " + "; ".join(chips))
        if common:
            common_text = ", ".join(
                pretty_skill(name) if math.isnan(pct) else f"{pretty_skill(name)} ({pct:.0f}%)"
                for name, pct in common[:6]
            )
            st.caption("Most common: " + common_text)
        family = family_label(row["largest_job_family_after_clustering"])
        family_share = float(row["largest_family_share"])
        extra = []
        if boundary_n is not None and size:
            extra.append(f"boundary review {boundary_n / size:.0%}")
        if low_fit_n is not None and size:
            extra.append(f"low-fit review {low_fit_n / size:.0%}")
        tail = (" · " + " · ".join(extra)) if extra else ""
        st.caption(f"Largest family afterward: {family} ({family_share:.0%}){tail}")
        examples = parse_examples(row["representative_postings"])
        counts = parse_family_counts(row["family_counts_after_clustering"])
        if examples or counts:
            with st.expander("Family mix and example titles"):
                
                if examples:
                    example_frame = pd.DataFrame({
                        "Job id": [item["job_id"] for item in examples],
                        "Title": [item["title"] for item in examples],
                        "Job family": [family_label(item["family"]) for item in examples],
                    })
                    show_table(example_frame, height=min(48 + 36 * len(example_frame), 280))


def _review_summary(frame: pd.DataFrame, view: str, population: int) -> dict:
    sub = frame.loc[frame["category_view"] == view].copy()
    if not sub.empty:
        sub["assigned_cluster"] = sub["assigned_cluster"].astype(int)
    counts = sub["matched_skills"].map(_review_skill_count)
    return {
        "rows": int(len(sub)),
        "share": (len(sub) / population) if population else 0,
        "median_skills": float(counts.median()) if len(counts) else float("nan"),
        "mean_skills": float(counts.mean()) if len(counts) else float("nan"),
        "at_most_two": float((counts <= 2).mean()) if len(counts) else float("nan"),
        "by_cluster": sub.groupby("assigned_cluster").size(),
    }


def _pair_table(boundary: pd.DataFrame, view: str) -> pd.DataFrame:
    sub = boundary.loc[boundary["category_view"] == view]
    if sub.empty:
        return pd.DataFrame()
    grouped = (
        sub.groupby(
            ["assigned_cluster", "closest_alternative_cluster"],
            as_index=False,
        )
        .agg(
            description_groups=("description_group_id", "size"),
            assigned_family=("assigned_cluster_main_family", "first"),
            alternative_family=("alternative_cluster_main_family", "first"),
        )
        .sort_values("description_groups", ascending=False)
    )
    return pd.DataFrame({
        "Assigned cluster": grouped["assigned_cluster"].astype(int),
        "Assigned majority family": grouped["assigned_family"].map(family_label),
        "Nearest other cluster": grouped["closest_alternative_cluster"].astype(int),
        "Other majority family": grouped["alternative_family"].map(family_label),
        "Description groups": grouped["description_groups"].astype(int),
    })


def _pretty_matched(value, limit: int = 8) -> str:
    names = [pretty_skill(part) for part in _semi_parts(value)]
    if len(names) <= limit:
        return ", ".join(names)
    return ", ".join(names[:limit]) + f" (+{len(names) - limit})"


def _review_examples(frame: pd.DataFrame, view: str, limit: int) -> pd.DataFrame:
    sub = frame.loc[frame["category_view"] == view].head(limit)
    return pd.DataFrame({
        "Title": sub["title"],
        "Job family": sub["job_family_for_interpretation"].map(family_label),
        "Assigned cluster": sub["assigned_cluster"].astype(int),
        "Nearest other cluster": sub["closest_alternative_cluster"].astype(int),
        "Distance gap": sub["relative_distance_gap"],
        "Distance to center": sub["distance_to_assigned_cluster"],
        "Matched skills": sub["matched_skills"].map(_pretty_matched),
    })


def _keyword_family_tables(crosstab: pd.DataFrame, view: str, cluster: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    sub = crosstab.loc[
        (crosstab["category_view"] == view) & (crosstab["cluster"] == cluster)
    ]
    keywords = sub.loc[sub["keyword"].fillna("").astype(str).str.strip().ne(""), [
        "keyword",
        "keyword_description_groups",
        "keyword_share_of_cluster",
    ]].drop_duplicates(subset=["keyword"])
    keywords = keywords.copy()
    keywords["keyword_description_groups"] = pd.to_numeric(
        keywords["keyword_description_groups"], errors="coerce"
    )
    keywords["keyword_share_of_cluster"] = pd.to_numeric(
        keywords["keyword_share_of_cluster"], errors="coerce"
    )
    keywords = keywords.sort_values("keyword_description_groups", ascending=False)
    families = sub.loc[sub["job_family"].fillna("").astype(str).str.strip().ne(""), [
        "job_family",
        "family_description_groups",
        "family_share_of_cluster",
    ]].drop_duplicates(subset=["job_family"])
    families = families.copy()
    families["family_description_groups"] = pd.to_numeric(
        families["family_description_groups"], errors="coerce"
    )
    families["family_share_of_cluster"] = pd.to_numeric(
        families["family_share_of_cluster"], errors="coerce"
    )
    families = families.sort_values("family_description_groups", ascending=False)
    keyword_view = pd.DataFrame({
        "Search keyword": keywords["keyword"],
        "Description groups": keywords["keyword_description_groups"],
        "Share of cluster": keywords["keyword_share_of_cluster"],
    })
    family_view = pd.DataFrame({
        "Job family": families["job_family"].map(family_label),
        "Description groups": families["family_description_groups"],
        "Share of cluster": families["family_share_of_cluster"],
    })
    return keyword_view, family_view


def _hier_skill_text(value) -> str:
    items = parse_distinctive_skills(value)
    if not items:
        return "None listed"
    parts = []
    for item in items[:6]:
        if item["lift"] is None:
            parts.append(pretty_skill(item["name"]))
        else:
            parts.append(f"{pretty_skill(item['name'])} ×{item['lift']:.1f}")
    return ", ".join(parts)


def page_rq3(rq3: dict) -> None:
    metrics = rq3["metrics"]
    six = _metric_row(metrics, "six_categories", 12)
    four = _metric_row(metrics, "four_categories", 12)
    population = int(six["description_groups"])
    algorithm = str(six["algorithm"])
    highest_silhouette = float(metrics["sampled_silhouette_euclidean_svd"].max())

    st.title("RQ2: what profiles do skills alone reveal?")
    st.markdown(
        "Question: when each posting is represented only by its skills, do recurring "
        f"skill profiles appear? The pilot answers with **{algorithm}** on "
        f"**{population:,} description groups**. "
        "Titles, job families, and the original search keywords are attached after the "
        "clusters are formed, so they can be read against the skill groups."
    )
    st.caption(
        "Four categories keep programming languages, frameworks, platforms, and tools "
        f"({int(four['skill_columns'])} columns). Six categories add technical concepts "
        f"and technical practices ({int(six['skill_columns'])} columns). "
        f"Both views reduce the skill matrix to {int(six['svd_dimensions'])} SVD dimensions "
        f"and try k = {', '.join(str(int(k)) for k in sorted(metrics['k'].unique()))}."
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Six-category silhouette at k=12", f"{float(six['sampled_silhouette_euclidean_svd']):.3f}")
    c2.metric("Four-category silhouette at k=12", f"{float(four['sampled_silhouette_euclidean_svd']):.3f}")
    c3.metric("Six-category stability at k=12", f"{float(six['mean_pairwise_run_ARI_stability']):.3f}")
    c4.metric("Four-category stability at k=12", f"{float(four['mean_pairwise_run_ARI_stability']):.3f}")
    agreement = rq3["agreement"]
    agreement_text = ""
    if agreement is not None:
        agreement_text = (
            f" The adjusted Rand index between the two k=12 partitions is "
            f"**{agreement['ari']:.3f}** on {agreement['groups']:,} shared description groups "
            "(from kmeans_assignments_k12.csv)."
        )
    st.info(
        f"The highest sampled silhouette in kmeans_k_selection_metrics.csv is "
        f"**{highest_silhouette:.3f}**. Clusters in this pilot are soft neighbourhoods. "
        f"At k=12 the six-category SVD keeps {float(six['approx_explained_variance']):.1%} "
        f"of the skill variation, and the four-category SVD keeps "
        f"{float(four['approx_explained_variance']):.1%}. "
        f"Family purity, measured after the fit, is {float(six['family_purity_after_clustering']):.1%} "
        f"for six categories and {float(four['family_purity_after_clustering']):.1%} "
        f"for four categories."
        + agreement_text
    )

    st.subheader("Which k the pilot measured")
    st.caption(
        f"Silhouette uses Euclidean distance in SVD space on a sample of "
        f"{RQ3_SILHOUETTE_SAMPLE:,} description groups. Stability is the mean pairwise "
        f"adjusted Rand index across {RQ3_KMEANS_RUNS} K-means starts. "
        "k=12 is the setting with full profiles and review files. "
        "Read it next to the other k values in the same file."
    )
    left, right = st.columns(2)
    with left:
        st.plotly_chart(
            _grouped_k_bars(metrics, "sampled_silhouette_euclidean_svd", "Sampled silhouette"),
            width="stretch",
        )
    with right:
        st.plotly_chart(
            _grouped_k_bars(metrics, "mean_pairwise_run_ARI_stability", "Stability (mean pairwise ARI)"),
            width="stretch",
        )
    peak_bits = []
    for view in RQ3_VIEWS:
        sil_k, sil_v = _best_k(metrics, view, "sampled_silhouette_euclidean_svd")
        stab_k, stab_v = _best_k(metrics, view, "mean_pairwise_run_ARI_stability")
        peak_bits.append(
            f"In the {RQ3_VIEW_TITLES[view].lower()} view, sampled silhouette is highest at "
            f"**k={sil_k}** ({sil_v:.3f}) and stability is highest at **k={stab_k}** ({stab_v:.3f})."
        )
    st.markdown(" ".join(peak_bits))
    with st.expander("Full k-selection table"):
        show_table(
            _metrics_display(metrics),
            config={
                "SVD variance kept": st.column_config.NumberColumn(format="%.2%"),
                "Sampled silhouette": st.column_config.NumberColumn(format="%.4f"),
                "Stability (ARI)": st.column_config.NumberColumn(format="%.4f"),
                "Family purity": st.column_config.NumberColumn(format="%.1%"),
                "Family NMI": st.column_config.NumberColumn(format="%.4f"),
            },
            height=420,
        )
        st.caption(
            "Family purity and family NMI compare the finished clusters with job family. "
            "They are alignment checks. Source: kmeans_k_selection_metrics.csv."
        )

    st.subheader("Cluster profiles")
    control_view, control_k = st.columns(2)
    with control_view:
        if "rq3_view" in st.session_state and st.session_state["rq3_view"] not in RQ3_VIEWS:
            st.session_state["rq3_view"] = RQ3_VIEWS[0]
        view = st.radio(
            "Skill columns",
            RQ3_VIEWS,
            horizontal=True,
            format_func=lambda code: _view_title(code, metrics),
            key="rq3_view",
        )
    with control_k:
        profile_k = st.radio(
            "Profile set",
            [12, 8],
            horizontal=True,
            format_func=lambda k: "k = 12 · review files" if k == 12 else "k = 8 · comparison",
            key="rq3_profile_k",
        )
    profiles = rq3["profiles"][int(profile_k)]
    profiles = profiles.loc[profiles["category_view"] == view].copy()
    profiles["cluster"] = profiles["cluster"].astype(int)
    if profiles.empty:
        st.warning("No profiles for this view.")
        return

    boundary_counts = None
    low_fit_counts = None
    if int(profile_k) == 12:
        boundary_counts = _review_summary(rq3["boundary"], view, population)["by_cluster"]
        low_fit_counts = _review_summary(rq3["low_fit"], view, population)["by_cluster"]

    ordered = profiles.sort_values("description_groups", ascending=False)
    labels = []
    for record in ordered.to_dict("records"):
        phrase = _cluster_profile_name(
            int(record["cluster"]),
            view,
            int(profile_k),
            parse_distinctive_skills(record["most_distinctive_skills"]),
        )
        labels.append(f"Cluster {int(record['cluster'])} · {phrase}")
    st.plotly_chart(
        horizontal_bars(
            labels,
            [int(value) for value in ordered["description_groups"]],
            [f"{int(n):,} ({float(share):.1%})" for n, share in zip(
                ordered["description_groups"], ordered["share_of_dataset"]
            )],
            "Description groups",
            height=max(320, 46 * len(ordered) + 80),
            bar_colors=[
                RQ3_CLUSTER_COLORS[int(cluster) % len(RQ3_CLUSTER_COLORS)]
                for cluster in ordered["cluster"]
            ],
        ),
        width="stretch",
    )
    largest = ordered.iloc[0]
    largest_skills = parse_distinctive_skills(largest["most_distinctive_skills"])
    largest_name = _cluster_profile_name(
        int(largest["cluster"]),
        view,
        int(profile_k),
        largest_skills,
    )
    lift_text = ""
    if largest_skills and largest_skills[0]["lift"] is not None:
        lift_text = f" Its highest listed lift is ×{largest_skills[0]['lift']:.1f}."
    st.markdown(
        f"The largest cluster in this view is **Cluster {int(largest['cluster'])} · {largest_name}** "
        f"({int(largest['description_groups']):,} groups, {float(largest['share_of_dataset']):.1%}). "
        f"The skills that most separate it are {_skill_phrase(largest_skills, 3)}."
        + lift_text
    )
    st.caption(
        "A listed distinctive skill appears in at least 10% of its cluster. "
        "Lift is that share divided by the skill's share in the whole view. "
        f"Source: kmeans_profiles_k{int(profile_k)}.csv. "
        "Family names and example titles below were joined on afterward."
    )
    card_left, card_right = st.columns(2)
    for index, record in enumerate(ordered.to_dict("records")):
        column = card_left if index % 2 == 0 else card_right
        cluster_id = int(record["cluster"])
        boundary_n = None if boundary_counts is None else int(boundary_counts.get(cluster_id, 0))
        low_fit_n = None if low_fit_counts is None else int(low_fit_counts.get(cluster_id, 0))
        with column:
            _cluster_card(pd.Series(record), boundary_n, low_fit_n, float(largest["share_of_dataset"]))

    st.subheader("Boundary and low-fit review at k=12")
    st.caption(
        "The boundary file keeps the 10% of description groups whose SVD point is almost "
        "as close to a second center as to its own. The low-fit file keeps the 5% farthest "
        "from their own center. Both shares are fixed, so the row counts follow from "
        f"{population:,} groups. Source: kmeans_boundary_review_k12.csv and "
        "kmeans_low_fit_review_k12.csv. This section follows the skill-column choice above."
    )
    boundary_summary = _review_summary(rq3["boundary"], view, population)
    low_summary = _review_summary(rq3["low_fit"], view, population)
    b1, b2, b3, b4 = st.columns(4)
    b1.metric("Boundary rows", f"{boundary_summary['rows']:,}")
    b2.metric("Boundary share", f"{boundary_summary['share']:.1%}")
    b3.metric("Low-fit rows", f"{low_summary['rows']:,}")
    b4.metric("Low-fit share", f"{low_summary['share']:.1%}")
    st.markdown(
        f"In this view, boundary postings have a median of "
        f"**{boundary_summary['median_skills']:.0f}** matched skills "
        f"(mean {boundary_summary['mean_skills']:.1f}). "
        f"Low-fit postings have a median of **{low_summary['median_skills']:.0f}** "
        f"(mean {low_summary['mean_skills']:.1f}). "
        f"{low_summary['at_most_two']:.0%} of the low-fit rows list two skills or fewer. "
        "Counts use the matched skills stored for this category view."
    )
    st.markdown("**Most common boundary pairs**")
    pairs = _pair_table(rq3["boundary"], view)
    show_table(pairs.head(8), height=340)
    st.caption(
        "Each row counts description groups whose nearest center and second-nearest center "
        "are that pair. Majority family is the family most common in that cluster after clustering."
    )
    pair_left, pair_right = st.columns(2)
    with pair_left:
        st.markdown("**Closest boundary examples**")
        st.caption("Smallest relative distance gap in this view.")
        show_table(
            _review_examples(rq3["boundary"], view, 8),
            config={"Distance gap": st.column_config.NumberColumn(format="%.5f"),
                    "Distance to center": st.column_config.NumberColumn(format="%.3f")},
            height=360,
        )
    with pair_right:
        st.markdown("**Farthest low-fit examples**")
        st.caption("Largest distance to the assigned center in this view.")
        low_examples = _review_examples(rq3["low_fit"], view, 8).drop(columns=["Distance gap"])
        show_table(
            low_examples,
            config={"Distance to center": st.column_config.NumberColumn(format="%.3f")},
            height=360,
        )

    st.subheader("Search keywords and job families afterward")
    st.caption(
        "Search keywords come from outputs/00_source_profile/job_search_terms.csv, "
        "linked through listing job ids. They record how the posting was collected. "
        "Keyword ranks and family ranks are stored in separate columns of "
        "cluster_keyword_family_crosstab_k12.csv. The file places the nth keyword beside "
        "the nth family; those two cells are independent. Keyword shares can add up to "
        "more than 100% because one description group can carry several keywords."
    )
    cluster_options = [int(cluster) for cluster in ordered["cluster"]] if int(profile_k) == 12 else sorted(
        int(cluster) for cluster in rq3["profiles"][12].loc[
            rq3["profiles"][12]["category_view"] == view, "cluster"
        ].unique()
    )
    if "rq3_cluster" in st.session_state and st.session_state["rq3_cluster"] not in cluster_options:
        st.session_state["rq3_cluster"] = cluster_options[0]
    k12_profiles = rq3["profiles"][12]
    k12_profiles = k12_profiles.loc[k12_profiles["category_view"] == view]

    def _cluster_option_label(cluster_id: int) -> str:
        match = k12_profiles.loc[k12_profiles["cluster"] == cluster_id]
        if match.empty:
            return f"Cluster {cluster_id}"
        phrase = _cluster_profile_name(
            cluster_id,
            view,
            12,
            parse_distinctive_skills(match.iloc[0]["most_distinctive_skills"]),
        )
        size = int(match.iloc[0]["description_groups"])
        return f"Cluster {cluster_id} · {phrase} · {size:,}"

    chosen = st.selectbox(
        "k=12 cluster",
        cluster_options,
        format_func=_cluster_option_label,
        key="rq3_cluster",
    )
    keyword_view, family_view = _keyword_family_tables(rq3["crosstab"], view, int(chosen))
    key_col, fam_col = st.columns(2)
    share_config = {
        "Share of cluster": st.column_config.NumberColumn(format="%.1%"),
        "Description groups": st.column_config.NumberColumn(format="%d"),
    }
    with key_col:
        st.markdown("**Search keywords**")
        show_table(keyword_view.head(8), config=share_config, height=340)
    with fam_col:
        st.markdown("**Job families**")
        show_table(family_view, config=share_config, height=340)

    st.subheader("Hierarchical cross-check")
    hier_metrics = rq3["hier_metrics"]
    sampled = int(hier_metrics["sampled_groups"].iloc[0])
    hier_algorithm = str(hier_metrics["algorithm"].iloc[0])
    hier_best = float(hier_metrics["jaccard_silhouette"].max())
    st.markdown(
        f"A second method, **{hier_algorithm}**, runs on **{sampled:,}** of the "
        f"{population:,} description groups ({RQ3_HIER_PER_FAMILY} from each job family). "
        "The highest Jaccard silhouette in "
        f"hierarchical_jaccard_sample_metrics.csv is **{hier_best:.3f}**."
    )
    st.plotly_chart(
        _grouped_k_bars(hier_metrics, "jaccard_silhouette", "Jaccard silhouette (sample)"),
        width="stretch",
    )
    hier_k_options = [int(k) for k in sorted(hier_metrics["k"].unique())]
    if "rq3_hier_k" in st.session_state and st.session_state["rq3_hier_k"] not in hier_k_options:
        st.session_state["rq3_hier_k"] = hier_k_options[0]
    hier_k = st.radio(
        "Sample profile k",
        hier_k_options,
        index=hier_k_options.index(8) if 8 in hier_k_options else 0,
        horizontal=True,
        format_func=lambda k: f"k = {k}",
        key="rq3_hier_k",
    )
    hier_rows = rq3["hier_profiles"]
    hier_rows = hier_rows.loc[
        (hier_rows["category_view"] == view) & (hier_rows["k"] == int(hier_k))
    ].sort_values("cluster_size", ascending=False)
    if not hier_rows.empty:
        sample_n = int(hier_rows["sampled_groups"].iloc[0])
        top_size = int(hier_rows["cluster_size"].iloc[0])
        st.caption(
            f"Largest sample cluster: {top_size:,} of {sample_n:,} groups "
            f"({top_size / sample_n:.0%}). Source: hierarchical_jaccard_sample_profiles.csv."
        )
        hier_table = pd.DataFrame({
            "Cluster": hier_rows["cluster"].astype(int),
            "Sample groups": hier_rows["cluster_size"].astype(int),
            "Largest family afterward": hier_rows["largest_job_family_after_clustering"].map(family_label),
            "Family share": hier_rows["largest_family_share"],
            "Distinctive skills": hier_rows["most_distinctive_skills"].map(_hier_skill_text),
        })
        show_table(
            hier_table,
            config={"Family share": st.column_config.NumberColumn(format="%.1%")},
            height=min(80 + 36 * len(hier_table), 520),
        )

    st.subheader("What this pilot can support")
    st.markdown(
        f"- The figures describe one snapshot of {population:,} description groups.\n"
        f"- SVD keeps {int(six['svd_dimensions'])} dimensions "
        f"({float(six['approx_explained_variance']):.1%} of six-category variation, "
        f"{float(four['approx_explained_variance']):.1%} of four-category variation).\n"
        f"- K-means is restarted {RQ3_KMEANS_RUNS} times, and k is limited to the values in the metrics file.\n"
        "- Boundary and low-fit sizes are the closest 10% and the farthest 5%. "
        "Those percentages were chosen in advance.\n"
        "- Cluster numbers are algorithm labels. A readable name would be a later interpretation "
        "of the skill list on the card.\n"
        "- The outputs are an exploratory pass. Stability and the example titles need a look "
        "before anyone treats a cluster as a job type."
    )


PCA_K15_NAMES = {
    "four_categories": [
        "Mixed cloud platforms", "C++ and multi-language development", "Power BI data modeling",
        "BI reporting and analytics", "Windows and security infrastructure",
        "Software test automation", "Mixed software and infrastructure",
        "Machine-learning frameworks", "Mobile application development",
        "Oracle database development", "Cloud infrastructure and DevOps",
        "Salesforce development", "Front-end web development", "Analytics data engineering",
        "SQL Server and database systems",
    ],
    "six_categories": [
        "Computer vision and machine learning", "Generative AI and LLMs",
        "Database administration and SQL", "Cybersecurity operations",
        "Distributed systems and observability", "Cloud infrastructure and DevOps",
        "BI reporting and analytics", "Mobile application development",
        "Front-end web development", "Software test automation", "Statistics and data science",
        "Salesforce development", "Data engineering and modeling",
        "Mixed software development", "Network infrastructure and security",
    ],
}
PCA_K15_ASSIGNMENT_HASHES = {
    "four_categories": "0d300ca2671cbfe1ea5022e146ad8c328461f777a9fa41f164e62199d781b84d",
    "six_categories": "4807d08da7489ba1d703c9aa7367c2adb5984dd100dbc5a03f3b5fc801eee101",
}


def _pca_assignment_hash(frame: pd.DataFrame) -> str:
    ordered = frame.sort_values("description_group_id")
    text = "\n".join(
        f"{group}:{cluster}" for group, cluster in
        zip(ordered["description_group_id"], ordered["cluster"])
    )
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def build_new_rq3() -> dict:
    paths = [
        NEW_RQ3_METRICS_PATH, NEW_RQ3_PROFILES_PATH, NEW_RQ3_ASSIGNMENTS_PATH,
        NEW_RQ3_HIER_METRICS_PATH, NEW_RQ3_HIER_ASSIGNMENTS_PATH,
        NEW_RQ3_BOUNDARY_PATH, NEW_RQ3_LOW_FIT_PATH,
    ]
    missing = [str(path.relative_to(ROOT)) for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing new clustering results:\n" + "\n".join(missing)
            + "\nRun python scripts\\13_rq3_clustering_pilot_method2.py."
        )
    metrics = pd.read_csv(NEW_RQ3_METRICS_PATH)
    metrics = metrics.loc[metrics.data_level.eq("description") & metrics.method.eq("PCA")].copy()
    profiles = pd.read_csv(NEW_RQ3_PROFILES_PATH)
    profiles = profiles.loc[
        profiles.data_level.eq("description") & profiles.method.eq("PCA") & profiles.k.eq(15)
    ].copy()
    assignments = pd.read_csv(
        NEW_RQ3_ASSIGNMENTS_PATH, dtype={"job_id": str, "description_group_id": str}
    )
    assignments = assignments.loc[
        assignments.data_level.eq("description") & assignments.method.eq("PCA")
        & assignments.k.eq(15)
    ].copy()
    hier_metrics = pd.read_csv(NEW_RQ3_HIER_METRICS_PATH)
    hier_metrics = hier_metrics.loc[hier_metrics.data_level.eq("description")].copy()
    hier_assignments = pd.read_csv(
        NEW_RQ3_HIER_ASSIGNMENTS_PATH, dtype={"job_id": str, "description_group_id": str}
    )
    hier_assignments = hier_assignments.loc[hier_assignments.data_level.eq("description")].copy()
    boundary = pd.read_csv(NEW_RQ3_BOUNDARY_PATH, dtype={"job_id": str, "description_group_id": str})
    low_fit = pd.read_csv(NEW_RQ3_LOW_FIT_PATH, dtype={"job_id": str, "description_group_id": str})

    names_valid = {}
    for view in RQ3_VIEWS:
        metric = metrics.loc[metrics.category_view.eq(view) & metrics.k.eq(15)]
        assigned = assignments.loc[assignments.category_view.eq(view)]
        selected = profiles.loc[profiles.category_view.eq(view)]
        if len(metric) != 1 or len(selected) != 15 or len(assigned) != int(metric.iloc[0]["rows"]):
            raise ValueError(f"{view}: expected one PCA k=15 run and 15 complete profiles.")
        if assigned.description_group_id.duplicated().any() or assigned.description_group_id.isna().any():
            raise ValueError(f"{view}: PCA assignments must have unique description groups.")
        actual = assigned.groupby("cluster").size().sort_index()
        reported = selected.set_index("cluster")["rows"].sort_index()
        if not actual.equals(reported):
            raise ValueError(f"{view}: PCA profiles do not match saved assignments.")
        for review, fraction in ((boundary, 0.10), (low_fit, 0.05)):
            part = review.loc[review.category_view.eq(view)]
            if len(part) != math.ceil(len(assigned) * fraction) or part.job_id.duplicated().any():
                raise ValueError(f"{view}: invalid PCA review row count or duplicate jobs.")
            checked = part.merge(
                assigned[["job_id", "cluster"]], on="job_id", how="left", validate="one_to_one"
            )
            if checked.cluster.isna().any() or not checked.assigned_cluster.eq(checked.cluster).all():
                raise ValueError(f"{view}: PCA reviews do not match saved assignments.")
        names_valid[view] = _pca_assignment_hash(assigned) == PCA_K15_ASSIGNMENT_HASHES[view]

    from sklearn.metrics import adjusted_rand_score
    wide = assignments.pivot(index="description_group_id", columns="category_view", values="cluster")
    if wide[RQ3_VIEWS].isna().any().any():
        raise ValueError("The four- and six-category PCA runs must cover the same description groups.")
    agreement = float(adjusted_rand_score(wide["four_categories"], wide["six_categories"]))
    return {
        "metrics": metrics, "profiles": profiles, "agreement": agreement,
        "agreement_groups": len(wide), "names_valid": names_valid,
        "hier_metrics": hier_metrics, "hier_assignments": hier_assignments,
        "boundary": boundary, "low_fit": low_fit,
    }


@st.cache_data(show_spinner="Loading new PCA cluster results...")
def load_new_rq3(file_versions: tuple) -> dict:
    return build_new_rq3()


def _pca_cluster_name(row: pd.Series, names_valid: bool) -> str:
    view, cluster = str(row["category_view"]), int(row["cluster"])
    if names_valid and view in PCA_K15_NAMES and 0 <= cluster < len(PCA_K15_NAMES[view]):
        return PCA_K15_NAMES[view][cluster]
    return str(row["suggested_name"]).replace("_", " ")


def page_new_rq3(rq3: dict) -> None:
    metrics = rq3["metrics"]
    six = _metric_row(metrics, "six_categories", 15)
    four = _metric_row(metrics, "four_categories", 15)
    population = int(six["rows"])
    st.title("RQ2: what profiles do skills alone reveal?")
    st.markdown(
        f"The new description-level data contains **{population:,} groups**. "
        "The saved analysis applies TF-IDF, PCA and K-means with **k=15**. "
        "Job families are used afterward for interpretation, not as clustering features."
    )
    st.caption(
        f"Four categories: {int(four['skill_columns'])} skills; six categories: "
        f"{int(six['skill_columns'])} skills. Each uses {int(six['components'])} PCA components."
    )
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Six-category silhouette", f"{float(six['silhouette_tfidf']):.3f}")
    c2.metric("Four-category silhouette", f"{float(four['silhouette_tfidf']):.3f}")
    c3.metric("Six-category stability (ARI)", f"{float(six['mean_pairwise_ari_stability']):.3f}")
    c4.metric("Four-category stability (ARI)", f"{float(four['mean_pairwise_ari_stability']):.3f}")
    st.info(
        f"The four- and six-category k=15 assignments have an ARI of "
        f"**{rq3['agreement']:.3f}** across {rq3['agreement_groups']:,} shared groups. "
        "The low silhouettes indicate limited separation; cluster names are interpretations."
    )
    st.subheader("Four- and six-category comparison")
    st.caption(
        f"Silhouette is measured in each view's original TF-IDF space on "
        f"{int(six['silhouette_sample_size']):,} sampled groups. Stability is mean "
        "pairwise ARI across three K-means starts, not agreement with job-family labels. "
        "Different views use different feature spaces."
    )
    left, right = st.columns(2)
    with left:
        st.plotly_chart(
            _grouped_k_bars(metrics, "silhouette_tfidf", "Sampled silhouette (TF-IDF)"),
            width="stretch",
        )
    with right:
        st.plotly_chart(
            _grouped_k_bars(metrics, "mean_pairwise_ari_stability", "Stability (mean pairwise ARI)"),
            width="stretch",
        )
    with st.expander("Full PCA k-selection table"):
        display = metrics[[
            "category_view", "k", "rows", "skill_columns", "components", "variance_captured",
            "best_seed", "silhouette_tfidf", "silhouette_reduced_space",
            "mean_pairwise_ari_stability",
        ]].copy()
        display["category_view"] = display["category_view"].map(RQ3_VIEW_TITLES)
        show_table(display, height=420)
        st.caption("Reduced-space silhouettes use PCA distances, unlike the TF-IDF scores above.")

    st.subheader("Cluster profiles at k=15")
    view = st.radio(
        "Skill columns", RQ3_VIEWS, horizontal=True,
        format_func=lambda code: _view_title(code, metrics), key="new_rq3_view",
    )
    valid_names = rq3["names_valid"][view]
    if not valid_names:
        st.warning(
            "The saved cluster assignments changed since the human-readable names were reviewed. "
            "Showing automatically suggested skill names instead; review names before reuse."
        )
    profiles = rq3["profiles"].loc[rq3["profiles"].category_view.eq(view)].copy()
    profiles["display_name"] = profiles.apply(lambda row: _pca_cluster_name(row, valid_names), axis=1)
    ordered = profiles.sort_values("rows", ascending=False)
    st.plotly_chart(
        horizontal_bars(
            [f"Cluster {int(row.cluster)} · {row.display_name}" for row in ordered.itertuples()],
            ordered["rows"].astype(int).tolist(),
            [f"{int(n):,} ({int(n) / population:.1%})" for n in ordered["rows"]],
            "Description groups", height=max(320, 46 * len(ordered) + 80),
            bar_colors=[RQ3_CLUSTER_COLORS[int(c) % len(RQ3_CLUSTER_COLORS)] for c in ordered["cluster"]],
        ), width="stretch",
    )
    st.caption(
        "The suggested names are interpretations for this run, not job titles. "
        "Distinctive skills are more prevalent in the cluster than overall and appear "
        "in at least 15% of its groups."
    )
    card_columns = st.columns(2)
    for i, row in enumerate(ordered.itertuples(index=False)):
        with card_columns[i % 2]:
            with st.container(border=True):
                st.markdown(f"**Cluster {int(row.cluster)} · {row.display_name}**")
                st.caption(f"{int(row.rows):,} description groups · {int(row.rows) / population:.1%}")
                common = parse_common_skills(row.common_skills)
                st.markdown("**Common skills:** " + ", ".join(
                    f"{pretty_skill(name)} ({share:.1f}%)" for name, share in common[:6]
                ))
                if not _blank(row.distinctive_skills):
                    st.caption("Distinctive: " + str(row.distinctive_skills).replace("_", " "))
                st.caption(
                    f"Largest family afterward: {family_label(row.largest_job_family)} "
                    f"({float(row.largest_family_share):.0%})"
                )
                with st.expander("Job-family mix"):
                    counts = parse_family_counts(row.family_counts)
                    show_table(pd.DataFrame({
                        "Job family": [family_label(name) for name, _ in counts],
                        "Description groups": [count for _, count in counts],
                    }), height=min(80 + 36 * len(counts), 400))

    st.subheader("Boundary and low-fit review at k=15")
    st.caption(
        "Boundary cases are the 10% with the smallest relative gap between their "
        "assigned and alternative PCA cluster centers. Low-fit cases are the 5% "
        "farthest from their assigned center. Centers are reconstructed from the saved labels."
    )
    boundary = rq3["boundary"].loc[rq3["boundary"].category_view.eq(view)]
    low_fit = rq3["low_fit"].loc[rq3["low_fit"].category_view.eq(view)]
    b1, b2, b3, b4 = st.columns(4)
    b1.metric("Boundary rows", f"{len(boundary):,}")
    b2.metric("Boundary share", f"{len(boundary) / population:.1%}")
    b3.metric("Low-fit rows", f"{len(low_fit):,}")
    b4.metric("Low-fit share", f"{len(low_fit) / population:.1%}")
    pairs = (
        boundary.groupby(["assigned_cluster", "closest_alternative_cluster"]).size()
        .rename("Description groups").reset_index()
        .sort_values("Description groups", ascending=False)
        .rename(columns={"assigned_cluster": "Assigned cluster",
                         "closest_alternative_cluster": "Nearest other cluster"})
    )
    st.markdown("**Most common boundary pairs**")
    show_table(pairs.head(8), height=340)
    review_columns = st.columns(2)
    for column, heading, frame in (
        (review_columns[0], "Closest boundary examples", boundary),
        (review_columns[1], "Farthest low-fit examples", low_fit),
    ):
        with column:
            st.markdown(f"**{heading}**")
            examples = frame.head(8)[[
                "job_id", "job_family", "assigned_cluster", "closest_alternative_cluster",
                "relative_distance_gap", "distance_to_assigned_cluster", "matched_skills",
            ]].copy()
            examples["job_family"] = examples["job_family"].map(family_label)
            examples["matched_skills"] = examples["matched_skills"].map(_pretty_matched)
            examples.columns = ["Job ID", "Job family", "Assigned cluster", "Nearest other cluster",
                                "Distance gap", "Distance to center", "Matched skills"]
            show_table(examples, height=360)

    st.subheader("Hierarchical cross-check")
    hier = rq3["hier_metrics"]
    st.caption(
        "Average-linkage clustering uses Jaccard distances on a family-stratified sample. "
        "Its silhouette uses a different metric and sample than the PCA scores above."
    )
    st.plotly_chart(
        _grouped_k_bars(hier, "jaccard_silhouette", "Jaccard silhouette (sample)"),
        width="stretch",
    )
    hier_k_values = sorted(hier.loc[hier.category_view.eq(view), "k"].astype(int).unique())
    hier_k = st.selectbox("Sample profile k", hier_k_values,
                          index=hier_k_values.index(8) if 8 in hier_k_values else 0,
                          key="new_rq3_hier_k")
    sample = rq3["hier_assignments"]
    sample = sample.loc[sample.category_view.eq(view) & sample.k.eq(hier_k)]
    family_mix = (
        sample.groupby(["cluster", "job_family"]).size()
        .rename("Description groups").reset_index()
        .sort_values(["cluster", "Description groups"], ascending=[True, False])
    )
    family_mix["job_family"] = family_mix["job_family"].map(family_label)
    show_table(family_mix.rename(columns={"cluster": "Cluster", "job_family": "Job family"}), height=420)
    st.caption(
        "Search keywords and example titles are not available in the new clustering outputs; "
        "old-data results are not mixed into this page."
    )


def main() -> None:
    st.set_page_config(
        page_title="IT Job Market Skills",
        page_icon=":bar_chart:",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_css()
    st.sidebar.title("Skill analysis")
    st.sidebar.caption("US IT postings · description-level matrix")
    # Drop a saved choice if that page was removed.
    if "page" in st.session_state and st.session_state["page"] not in PAGES:
        st.session_state["page"] = PAGES[0]
    page = st.sidebar.radio("Page", PAGES, key="page")
    st.sidebar.divider()
    st.sidebar.caption(
        "RQ2 clusters: outputs/13_rq3_clustering (new data). "
        "Other pages: outputs/09_job_skill_matrix and outputs/11_association_rules."
    )
    if page == "RQ2 · Skill clusters":
        paths = [
            NEW_RQ3_METRICS_PATH, NEW_RQ3_PROFILES_PATH, NEW_RQ3_ASSIGNMENTS_PATH,
            NEW_RQ3_HIER_METRICS_PATH, NEW_RQ3_HIER_ASSIGNMENTS_PATH,
            NEW_RQ3_BOUNDARY_PATH, NEW_RQ3_LOW_FIT_PATH,
        ]
        versions = tuple((str(path), path.stat().st_mtime_ns, path.stat().st_size)
                         for path in paths if path.exists())
        try:
            page_new_rq3(load_new_rq3(versions))
        except (FileNotFoundError, ValueError) as exc:
            st.error(str(exc))
        return

    try:
        bundle = load_bundle()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()

    if page == "Overview":
        page_overview(bundle)
    elif page == "RQ1 · Skills together":
        page_rq1(bundle)
    elif page == "Skill explorer":
        page_explorer(bundle)
    else:
        page_gap(bundle)

if __name__ == "__main__":
    main()
