"""Feature engineering for the Hour Detective challenge.

Everything here is a pure function of one row's columns, so the same code is
used at train time and at predict time (no fitted state, no leakage).
Missing cells ("couldn't be measured") are kept as NaN: a dead link or a missing
README is itself informative.
"""
import numpy as np
import pandas as pd

CATEGORICAL = [
    "commit_cadence", "primary_language", "framework",
    "hosting_type", "project_category",
]
ORDINAL = {
    "author_prior_projects": {"0": 0, "1-2": 1, "3-5": 2, "6+": 3},
    "author_account_age_years": {"<1": 0, "1-2": 1, "3-5": 2, "6+": 3},
}
LABELS = ["hours_spent", "log_hours", "hours_bucket"]
ID = "project_id"


def _to_num(s: pd.Series) -> pd.Series:
    """bool / object-bool (with NaN) -> float 0/1/NaN."""
    if s.dtype == bool:
        return s.astype(float)
    m = {True: 1.0, False: 0.0, "True": 1.0, "False": 0.0, "true": 1.0, "false": 0.0}
    return s.map(m).astype(float)


def _ratio(a, b):
    return a / (b.replace(0, np.nan))


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    X = df.drop(columns=[c for c in LABELS + [ID] if c in df.columns]).copy()

    for col, mapping in ORDINAL.items():
        X[col] = X[col].astype(str).map(mapping).astype(float)

    for col in X.columns:
        if col in CATEGORICAL or col in ORDINAL:
            continue
        if X[col].dtype == bool or X[col].dtype == object:
            X[col] = _to_num(X[col])

    f = {}
    c, d = X["num_commits"], X["active_commit_days"]
    span = X["project_span_days"] + 1
    added, deleted = X["lines_added_total"], X["lines_deleted_total"]
    loc, files = X["lines_of_code"], X["num_source_files"]

    f["non_merge_commits"] = c - X["num_merge_commits"]
    f["commits_per_active_day"] = _ratio(c, d)
    f["commits_per_project_day"] = c / span
    f["active_days_per_span"] = d / span
    f["active_days_x_cadence_gap"] = span - d            # idle days inside the span
    f["total_code_churn"] = added + deleted
    f["code_growth_ratio"] = _ratio(loc, added)
    f["added_per_commit"] = _ratio(added, c)
    f["added_per_active_day"] = _ratio(added, d)
    f["deleted_per_commit"] = _ratio(deleted, c)
    f["loc_per_file"] = _ratio(loc, files)
    f["files_per_dir"] = _ratio(files, X["num_directories"])
    f["deps_per_file"] = _ratio(X["num_dependencies"], files)
    f["test_files_per_file"] = _ratio(X["num_test_files"], files)
    f["max_commit_share"] = _ratio(X["max_lines_in_one_commit"], added)
    f["first_commit_lines"] = X["pct_code_in_first_commit"] * added
    f["code_after_first_commit"] = (1 - X["pct_code_in_first_commit"]) * added
    f["asset_mb_per_image"] = _ratio(X["asset_size_mb"], X["num_image_files"])
    f["assets_total"] = (X["num_image_files"] + X["num_audio_files"]
                         + X["num_3d_model_files"] + X["num_font_files"])
    f["readme_imgs_per_word"] = _ratio(X["readme_num_images"], X["readme_word_count"])
    f["readme_words_per_heading"] = _ratio(X["readme_word_count"], X["readme_num_headings"])
    f["desc_to_readme_words"] = _ratio(X["description_word_count"], X["readme_word_count"])
    f["msg_len_x_commits"] = X["avg_commit_msg_length"] * c
    f["generic_msgs_count"] = X["pct_generic_commit_msgs"] * c
    f["weekend_commits"] = X["pct_commits_weekend"] * c
    f["late_night_commits"] = X["pct_commits_late_night"] * c
    f["engagement"] = X["stars"] + X["forks"] + X["num_issues"] + X["num_pull_requests"]

    # Log-scale a few heavy-tailed counts (helps the linear / neighbour models;
    # harmless for trees).
    for col in ["num_commits", "active_commit_days", "project_span_days",
                "lines_added_total", "lines_deleted_total", "lines_of_code",
                "num_source_files", "max_lines_in_one_commit", "readme_word_count",
                "asset_size_mb", "page_weight_kb"]:
        f[f"log1p_{col}"] = np.log1p(X[col])

    X = pd.concat([X, pd.DataFrame(f, index=X.index)], axis=1)
    X = X.replace([np.inf, -np.inf], np.nan)
    return X


def split_columns(X: pd.DataFrame):
    cat = [c for c in CATEGORICAL if c in X.columns]
    num = [c for c in X.columns if c not in cat]
    return num, cat
