"""ETL pipeline: clean field-app Forms & Tasks CSVs, load DuckDB, and export KPIs.

Run from the ``construction-qa-analytics`` directory via ``python -m src.etl``.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from src.config import (
    CAUSE_TYPO_MAP,
    DUCKDB_PATH,
    EXCEL_ORIGIN,
    FAILURE_MODE_MAP,
    FIGURES_DIR,
    FORMS_CSV,
    KPI_SQL_PATH,
    NON_PRODUCTION_LOCATIONS,
    PRIORITY_LEVEL_MAP,
    PROCESSED_DIR,
    PROJECT_LABELS,
    RANDOM_STATE,
    REPORTS_DIR,
    TASK_TYPE_MAP,
    TASKS_CSV,
    TRADE_SYNONYM_MAP,
)

LOGGER = logging.getLogger(__name__)

EXPECTED_FORMS_COLUMNS = [
    "Ref",
    "Status",
    "Location",
    "Name",
    "Created",
    "Type",
    "Status Changed",
    "Open Actions",
    "Total Actions",
    "Association",
    "OverDue",
    "Images",
    "Comments",
    "Documents",
    "Project",
    "Report Forms Status",
    "Report Forms Group",
]

EXPECTED_TASKS_COLUMNS = [
    "Ref",
    "Status",
    "Location",
    "Description",
    "Created",
    "Target",
    "Type",
    "To Package",
    "Status Changed",
    "Association",
    "OverDue",
    "Images",
    "Comments",
    "Documents",
    "Priority",
    "Cause",
    "project",
    "Report Status",
    "Task Group",
]


def _parse_bool(series: pd.Series) -> pd.Series:
    """Convert mixed boolean/string/null flags safely to bool without NaN leaks."""
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False).astype(bool)
    normalized = series.astype("string").str.strip().str.upper()
    return normalized.isin({"TRUE", "1", "YES"}).fillna(False).astype(bool)


def _parse_ddmmyyyy(series: pd.Series, column_name: str) -> pd.Series:
    """Parse DD/MM/YYYY date strings strictly; raise on any unparseable row."""
    parsed = pd.to_datetime(series, format="%d/%m/%Y", errors="coerce")
    if parsed.isna().any():
        bad = int(parsed.isna().sum())
        raise ValueError(f"Column {column_name!r} has {bad} unparseable DD/MM/YYYY values.")
    return parsed


def _extract_ref_stem(series: pd.Series, prefix: str) -> pd.Series:
    """Extract numeric stem before '.' from Ref values like F84104.860 or T1.2396."""
    return series.astype("string").str.lstrip(prefix).str.split(".").str[0]


def _normalize_trade(series: pd.Series) -> pd.Series:
    """Standardize whitespace, typos, and synonym variants in To Package."""
    cleaned = (
        series.astype("string")
        .str.strip()
        .str.replace(r"\s+", " ", regex=True)
    )
    mapped = cleaned.map(lambda value: TRADE_SYNONYM_MAP.get(value, value) if pd.notna(value) else "Unassigned")
    return mapped.astype("string")


def _normalize_cause(series: pd.Series) -> pd.Series:
    """Fix spelling variants and strip redundant 'JPC - ' prefix in Cause."""
    def _clean_one(value: object) -> str:
        if pd.isna(value):
            return "Unspecified"
        text = re.sub(r"\s+", " ", str(value).strip())
        if text in CAUSE_TYPO_MAP:
            return CAUSE_TYPO_MAP[text]
        return text.removeprefix("JPC - ").strip()

    return series.map(_clean_one).astype("string")


def _normalize_priority(series: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Separate overloaded Priority values into urgency level and EHS failure mode."""
    cleaned = series.astype("string").str.strip()
    priority_level = cleaned.map(
        lambda val: PRIORITY_LEVEL_MAP.get(val, "Unspecified") if pd.notna(val) else "Unspecified"
    ).astype("string")
    failure_mode = cleaned.map(
        lambda val: FAILURE_MODE_MAP.get(val, "Unspecified") if pd.notna(val) else "Unspecified"
    ).astype("string")
    return priority_level, failure_mode


def _classify_tasks(type_series: pd.Series) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Map raw task Type into record nature, engineering category, and canonical defect."""
    unknown = sorted(set(type_series.dropna().unique()) - set(TASK_TYPE_MAP))
    if unknown:
        raise ValueError(f"Unmapped task types encountered: {unknown}")
    mapped = type_series.map(TASK_TYPE_MAP)
    nature = pd.Series([item[0] for item in mapped], index=type_series.index, dtype="string")
    category = pd.Series([item[1] for item in mapped], index=type_series.index, dtype="string")
    defect = pd.Series([item[2] for item in mapped], index=type_series.index, dtype="string")
    return nature, category, defect


def _validate_raw_columns(frame: pd.DataFrame, expected: list[str], name: str) -> None:
    if list(frame.columns) != expected:
        raise ValueError(f"Unexpected columns in {name}: {list(frame.columns)}")


def _is_non_production_location(series: pd.Series) -> pd.Series:
    pattern = "|".join(re.escape(token) for token in NON_PRODUCTION_LOCATIONS)
    return series.astype("string").str.contains(pattern, case=False, na=False).astype(bool)


def clean_forms(raw_forms: pd.DataFrame, snapshot_date: pd.Timestamp) -> pd.DataFrame:
    """Standardize Forms timestamps, missing status/group edge cases, and evidence flags."""
    _validate_raw_columns(raw_forms, EXPECTED_FORMS_COLUMNS, "Forms CSV")
    df = pd.DataFrame()
    df["project_id"] = pd.to_numeric(raw_forms["Project"], errors="raise").astype("int64")
    df["ref"] = raw_forms["Ref"].astype("string").str.strip()
    df["ref_stem"] = _extract_ref_stem(df["ref"], "F")
    df["is_ref_shared_across_projects"] = df["ref"].duplicated(keep=False).astype(bool)
    df["status_raw"] = raw_forms["Status"].astype("string").str.strip()

    status_clean = raw_forms["Report Forms Status"].astype("string").str.strip()
    permit_closed = status_clean.isna() & (df["status_raw"] == "Permit to Load Signed Off")
    status_clean = status_clean.where(~permit_closed, "Closed")
    if status_clean.isna().any():
        raise ValueError("Forms contains unmapped null Report Forms Status values.")
    df["form_status_clean"] = status_clean
    df["is_closed"] = (df["form_status_clean"] == "Closed").astype(bool)

    group_clean = raw_forms["Report Forms Group"].astype("string").str.strip()
    pm_group = group_clean.isna() & (raw_forms["Type"].astype("string").str.strip() == "00 Project Management")
    group_clean = group_clean.where(~pm_group, "Site Management")
    if group_clean.isna().any():
        raise ValueError("Forms contains unmapped null Report Forms Group values.")
    df["form_group_clean"] = group_clean

    df["form_type"] = raw_forms["Type"].astype("string").str.strip()
    df["form_name"] = raw_forms["Name"].astype("string").str.strip()
    df["location"] = raw_forms["Location"].astype("string").str.strip()
    df["location_top"] = df["location"].str.split(">").str[0].str.strip()
    df["is_non_production_area"] = _is_non_production_location(df["location"])

    created = _parse_ddmmyyyy(raw_forms["Created"], "Forms.Created")
    changed = _parse_ddmmyyyy(raw_forms["Status Changed"], "Forms.Status Changed")
    raw_diff = (changed - created).dt.days
    if (raw_diff < 0).any():
        raise ValueError("Forms has Status Changed earlier than Created.")

    df["created_date"] = created.dt.date
    df["status_changed_date"] = changed.dt.date
    df["cycle_days"] = np.where(df["is_closed"], raw_diff.astype(float), np.nan)
    df["open_age_days"] = np.where(~df["is_closed"], (snapshot_date - created).dt.days.astype(float), np.nan)

    df["open_actions"] = pd.to_numeric(raw_forms["Open Actions"], errors="raise").astype("int64")
    df["total_actions"] = pd.to_numeric(raw_forms["Total Actions"], errors="raise").astype("int64")
    df["association"] = raw_forms["Association"].astype("string").str.strip()
    df["is_overdue"] = _parse_bool(raw_forms["OverDue"])
    df["has_images"] = _parse_bool(raw_forms["Images"])
    df["has_comments"] = _parse_bool(raw_forms["Comments"])
    df["has_documents"] = _parse_bool(raw_forms["Documents"])
    df["has_evidence"] = (df["has_images"] | df["has_comments"] | df["has_documents"]).astype(bool)

    if df[["project_id", "ref"]].duplicated().any():
        raise ValueError("Forms composite key (project_id, ref) is not unique.")
    if (df["open_age_days"].dropna() < 0).any():
        raise ValueError("Forms open_age_days contains negative values.")
    return df


def clean_tasks(raw_tasks: pd.DataFrame, snapshot_date: pd.Timestamp) -> pd.DataFrame:
    """Standardize Tasks timestamps, Excel serial targets, and engineering categories."""
    _validate_raw_columns(raw_tasks, EXPECTED_TASKS_COLUMNS, "Tasks CSV")
    df = pd.DataFrame()
    df["project_id"] = pd.to_numeric(raw_tasks["project"], errors="raise").astype("int64")
    df["ref"] = raw_tasks["Ref"].astype("string").str.strip()
    df["ref_stem"] = _extract_ref_stem(df["ref"], "T")
    df["is_ref_shared_across_projects"] = df["ref"].duplicated(keep=False).astype(bool)
    df["status_raw"] = raw_tasks["Status"].astype("string").str.strip()
    df["report_status"] = raw_tasks["Report Status"].astype("string").str.strip()
    if not set(df["report_status"].unique()).issubset({"Open", "Closed"}):
        raise ValueError(f"Unexpected Report Status values: {df['report_status'].unique().tolist()}")
    df["is_closed"] = (df["report_status"] == "Closed").astype(bool)

    df["type_raw"] = raw_tasks["Type"].astype("string").str.strip()
    nature, category, defect = _classify_tasks(raw_tasks["Type"])
    df["record_nature"] = nature
    df["is_actionable_issue"] = (df["record_nature"] == "Actionable Issue").astype(bool)
    df["issue_category"] = category
    df["defect_type_clean"] = defect

    df["task_group_raw"] = raw_tasks["Task Group"].astype("string").str.strip().fillna("Subcontractor Record")
    df["to_package_raw"] = raw_tasks["To Package"].astype("string").str.strip()
    df["trade_clean"] = _normalize_trade(raw_tasks["To Package"])
    df["priority_raw"] = raw_tasks["Priority"].astype("string").str.strip()
    priority_level, failure_mode = _normalize_priority(raw_tasks["Priority"])
    df["priority_level"] = priority_level
    df["failure_mode"] = failure_mode
    df["cause_raw"] = raw_tasks["Cause"].astype("string").str.strip()
    df["cause_clean"] = _normalize_cause(raw_tasks["Cause"])

    df["location"] = raw_tasks["Location"].astype("string").str.strip()
    df["location_top"] = df["location"].str.split(">").str[0].str.strip()
    df["is_non_production_area"] = _is_non_production_location(df["location"])
    df["description"] = raw_tasks["Description"].astype("string")

    created = _parse_ddmmyyyy(raw_tasks["Created"], "Tasks.Created")
    changed = _parse_ddmmyyyy(raw_tasks["Status Changed"], "Tasks.Status Changed")
    raw_diff = (changed - created).dt.days
    if (raw_diff < 0).any():
        raise ValueError("Tasks has Status Changed earlier than Created.")

    target_num = pd.to_numeric(raw_tasks["Target"], errors="raise")
    target_dt = pd.to_datetime(target_num, unit="D", origin=EXCEL_ORIGIN, errors="coerce")
    if int(target_dt.notna().sum()) != int(target_num.notna().sum()):
        raise ValueError("Excel serial conversion failed on non-null Target values.")

    df["created_date"] = created.dt.date
    df["status_changed_date"] = changed.dt.date
    df["target_date"] = target_dt.dt.date
    df["has_target_date"] = target_dt.notna().astype(bool)
    df["is_target_before_created"] = (target_dt < created).fillna(False).astype(bool)

    # Critical anti-leakage guard: closure duration applies strictly to closed tickets.
    df["closure_days"] = np.where(df["is_closed"], raw_diff.astype(float), np.nan)
    df["open_age_days"] = np.where(~df["is_closed"], (snapshot_date - created).dt.days.astype(float), np.nan)

    end_ref = changed.where(df["is_closed"], snapshot_date)
    df["target_variance_days"] = np.where(
        target_dt.notna(),
        (end_ref - target_dt).dt.days.astype(float),
        np.nan,
    )

    df["association"] = raw_tasks["Association"].astype("string").str.strip()
    df["is_overdue"] = _parse_bool(raw_tasks["OverDue"])
    df["has_images"] = _parse_bool(raw_tasks["Images"])
    df["has_comments"] = _parse_bool(raw_tasks["Comments"])
    df["has_documents"] = _parse_bool(raw_tasks["Documents"])

    if df[["project_id", "ref"]].duplicated().any():
        raise ValueError("Tasks composite key (project_id, ref) is not unique.")
    if (df["closure_days"].dropna() < 0).any() or (df["open_age_days"].dropna() < 0).any():
        raise ValueError("Tasks duration metrics contain negative values.")
    return df


def compute_snapshot_date(raw_forms: pd.DataFrame, raw_tasks: pd.DataFrame) -> pd.Timestamp:
    """Infer dataset snapshot date from the latest observed form/task timestamp."""
    candidates = [
        _parse_ddmmyyyy(raw_forms["Created"], "Forms.Created").max(),
        _parse_ddmmyyyy(raw_forms["Status Changed"], "Forms.Status Changed").max(),
        _parse_ddmmyyyy(raw_tasks["Created"], "Tasks.Created").max(),
        _parse_ddmmyyyy(raw_tasks["Status Changed"], "Tasks.Status Changed").max(),
    ]
    return max(candidates)


def build_projects_dim(forms: pd.DataFrame, tasks: pd.DataFrame) -> pd.DataFrame:
    """Create a project dimension table reconciling all project IDs across both sources."""
    project_ids = sorted(set(forms["project_id"].unique()) | set(tasks["project_id"].unique()))
    rows = []
    for project_id in project_ids:
        rows.append({
            "project_id": int(project_id),
            "project_name": PROJECT_LABELS.get(int(project_id), f"{project_id} - Unnamed Project"),
            "is_cloned_forms_project": int(project_id) == 1343,
            "has_cross_project_shared_refs": bool(
                forms.loc[forms["project_id"] == project_id, "is_ref_shared_across_projects"].any()
                or tasks.loc[tasks["project_id"] == project_id, "is_ref_shared_across_projects"].any()
            ),
        })
    return pd.DataFrame(rows)


def parse_named_sql(sql_path: Path) -> dict[str, str]:
    """Parse `-- name: <query>` blocks from a SQL file into ordered executable queries."""
    content = sql_path.read_text(encoding="utf-8")
    pattern = re.compile(r"^--\s*name:\s*([a-zA-Z0-9_]+)\s*$", re.MULTILINE)
    matches = list(pattern.finditer(content))
    if not matches:
        raise ValueError(f"No named SQL queries found in {sql_path}.")
    queries: dict[str, str] = {}
    for index, match in enumerate(matches):
        name = match.group(1)
        start = match.end()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(content)
        sql = content[start:end].strip().rstrip(";")
        if not sql:
            raise ValueError(f"Empty SQL block for query {name!r}.")
        queries[name] = sql
    return queries


def _save_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")


def build_audit_summary(
    raw_forms: pd.DataFrame,
    raw_tasks: pd.DataFrame,
    forms: pd.DataFrame,
    tasks: pd.DataFrame,
    snapshot_date: pd.Timestamp,
) -> dict[str, Any]:
    """Build a verifiable audit dictionary summarizing raw schemas and cleaning effects."""
    actionable = tasks[tasks["is_actionable_issue"]]
    closed_actionable = actionable[actionable["is_closed"]]
    open_actionable = actionable[~actionable["is_closed"]]
    return {
        "random_state": RANDOM_STATE,
        "snapshot_date": snapshot_date.strftime("%Y-%m-%d"),
        "raw_rows": {"forms": len(raw_forms), "tasks": len(raw_tasks)},
        "cleaned_rows": {"forms": len(forms), "tasks": len(tasks)},
        "unique_composite_keys": {
            "forms_project_ref": len(forms.drop_duplicates(["project_id", "ref"])),
            "tasks_project_ref": len(tasks.drop_duplicates(["project_id", "ref"])),
        },
        "shared_ref_rows": {
            "forms": int(forms["is_ref_shared_across_projects"].sum()),
            "tasks": int(tasks["is_ref_shared_across_projects"].sum()),
        },
        "non_production_area_rows": {
            "forms": int(forms["is_non_production_area"].sum()),
            "tasks": int(tasks["is_non_production_area"].sum()),
        },
        "forms_summary": {
            "closed": int(forms["is_closed"].sum()),
            "open": int((~forms["is_closed"]).sum()),
            "completion_rate_pct": round(float(forms["is_closed"].mean() * 100), 2),
            "evidence_compliance_pct": round(float(forms["has_evidence"].mean() * 100), 2),
            "total_actions_sum": int(forms["total_actions"].sum()),
            "open_actions_sum": int(forms["open_actions"].sum()),
        },
        "tasks_summary": {
            "all_closed": int(tasks["is_closed"].sum()),
            "all_open": int((~tasks["is_closed"]).sum()),
            "actionable_issues": len(actionable),
            "non_actionable_records": len(tasks) - len(actionable),
            "actionable_closed": len(closed_actionable),
            "actionable_open_backlog": len(open_actionable),
            "actionable_overdue_open_backlog": int(open_actionable["is_overdue"].sum()),
            "actionable_overdue_backlog_pct": round(
                float(open_actionable["is_overdue"].mean() * 100), 2
            ),
            "actionable_median_closure_days": round(float(closed_actionable["closure_days"].median()), 2),
            "actionable_mean_closure_days": round(float(closed_actionable["closure_days"].mean()), 2),
            "actionable_median_open_age_days": round(float(open_actionable["open_age_days"].median()), 2),
            "target_populated_rows": int(tasks["has_target_date"].sum()),
            "target_before_created_rows": int(tasks["is_target_before_created"].sum()),
        },
    }


def run_etl(
    forms_csv: Path = FORMS_CSV,
    tasks_csv: Path = TASKS_CSV,
    db_path: Path = DUCKDB_PATH,
    sql_path: Path = KPI_SQL_PATH,
    processed_dir: Path = PROCESSED_DIR,
    reports_dir: Path = REPORTS_DIR,
    figures_dir: Path = FIGURES_DIR,
    make_plots: bool = True,
) -> dict[str, Any]:
    """Execute full ETL: clean CSVs, build DuckDB database, export Power BI CSVs & plots."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    LOGGER.info("Reading raw Forms (%s) and Tasks (%s)", forms_csv.name, tasks_csv.name)
    raw_forms = pd.read_csv(forms_csv, low_memory=False)
    raw_tasks = pd.read_csv(tasks_csv, low_memory=False)
    snapshot_date = compute_snapshot_date(raw_forms, raw_tasks)

    forms = clean_forms(raw_forms, snapshot_date)
    tasks = clean_tasks(raw_tasks, snapshot_date)
    dim_projects = build_projects_dim(forms, tasks)

    forms.to_csv(processed_dir / "fact_forms.csv", index=False)
    tasks.to_csv(processed_dir / "fact_tasks.csv", index=False)
    dim_projects.to_csv(processed_dir / "dim_projects.csv", index=False)

    if db_path.exists():
        db_path.unlink()

    queries = parse_named_sql(sql_path)
    kpi_frames: dict[str, pd.DataFrame] = {}
    with duckdb.connect(str(db_path)) as conn:
        conn.register("forms_df", forms)
        conn.register("tasks_df", tasks)
        conn.register("dim_projects_df", dim_projects)
        conn.execute("CREATE TABLE dim_projects AS SELECT * FROM dim_projects_df")
        conn.execute("CREATE TABLE forms AS SELECT * FROM forms_df")
        conn.execute("CREATE TABLE tasks AS SELECT * FROM tasks_df")

        for name, sql in queries.items():
            conn.execute(f"CREATE OR REPLACE VIEW {name} AS {sql}")
            frame = conn.execute(f"SELECT * FROM {name}").df()
            frame.to_csv(processed_dir / f"{name}.csv", index=False)
            kpi_frames[name] = frame
            LOGGER.info("Exported SQL view %s (%s rows)", name, len(frame))

    audit = build_audit_summary(raw_forms, raw_tasks, forms, tasks, snapshot_date)
    _save_json(reports_dir / "data_audit.json", audit)
    _save_json(processed_dir / "data_audit.json", audit)

    if make_plots:
        from src.plots import generate_all_plots

        generate_all_plots(
            forms=forms,
            tasks=tasks,
            kpi_frames=kpi_frames,
            output_dir=figures_dir,
        )

    LOGGER.info(
        "ETL complete: %s forms, %s tasks (%s actionable issues, %s open backlog)",
        len(forms),
        len(tasks),
        audit["tasks_summary"]["actionable_issues"],
        audit["tasks_summary"]["actionable_open_backlog"],
    )
    return {
        "snapshot_date": snapshot_date,
        "forms": forms,
        "tasks": tasks,
        "dim_projects": dim_projects,
        "kpis": kpi_frames,
        "audit": audit,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run construction site QA/QC ETL and KPI exports.")
    parser.add_argument("--no-plots", action="store_true", help="Skip generating PNG figures.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    run_etl(make_plots=not args.no_plots)


if __name__ == "__main__":
    main()
