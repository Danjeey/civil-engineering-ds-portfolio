"""Data-integrity, SQL reconciliation, and dashboard smoke tests."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import duckdb
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from app.streamlit_app import (
    build_monthly_series,
    build_pareto_table,
    filter_tasks,
    summarize_kpis,
)
from src.config import DUCKDB_PATH, FIGURES_DIR, FORMS_CSV, PROCESSED_DIR, TASKS_CSV
from src.etl import clean_tasks, compute_snapshot_date, run_etl


@pytest.fixture(scope="module")
def etl_outputs() -> dict:
    """Verify against materialized DuckDB & CSVs (or build if absent)."""
    if not DUCKDB_PATH.exists():
        run_etl(make_plots=True)
    with duckdb.connect(str(DUCKDB_PATH), read_only=True) as conn:
        forms = conn.execute("SELECT * FROM forms").df()
        tasks = conn.execute("SELECT * FROM tasks").df()
        dim_projects = conn.execute("SELECT * FROM dim_projects").df()
    return {"forms": forms, "tasks": tasks, "dim_projects": dim_projects}


def test_composite_keys_and_raw_reconciliation(etl_outputs: dict) -> None:
    raw_forms = pd.read_csv(FORMS_CSV, low_memory=False)
    raw_tasks = pd.read_csv(TASKS_CSV, low_memory=False)
    forms = etl_outputs["forms"]
    tasks = etl_outputs["tasks"]
    dim_projects = etl_outputs["dim_projects"]

    assert len(forms) == len(raw_forms) == 10254
    assert len(tasks) == len(raw_tasks) == 12424
    assert forms[["project_id", "ref"]].duplicated().sum() == 0
    assert tasks[["project_id", "ref"]].duplicated().sum() == 0
    assert len(dim_projects) == 8
    assert set(dim_projects["project_id"]) == set(forms["project_id"]) == set(tasks["project_id"])


def test_no_negative_durations_and_open_backlog_retained(etl_outputs: dict) -> None:
    forms = etl_outputs["forms"]
    tasks = etl_outputs["tasks"]

    assert (tasks["closure_days"].dropna() >= 0).all()
    assert (tasks["open_age_days"].dropna() >= 0).all()
    assert (forms["cycle_days"].dropna() >= 0).all()
    assert (forms["open_age_days"].dropna() >= 0).all()

    # Open tickets must remain in the table without leaking into closed duration stats.
    assert tasks.loc[~tasks["is_closed"], "closure_days"].isna().all()
    assert tasks.loc[tasks["is_closed"], "open_age_days"].isna().all()
    assert (~tasks["is_closed"]).sum() == 1487
    assert (tasks["is_actionable_issue"] & (~tasks["is_closed"])).sum() == 1369

    assert forms.loc[~forms["is_closed"], "cycle_days"].isna().all()
    assert forms.loc[forms["is_closed"], "open_age_days"].isna().all()


def test_excel_target_date_parsing_and_rejection_guards(etl_outputs: dict) -> None:
    tasks = etl_outputs["tasks"]
    populated = tasks[tasks["has_target_date"]]
    assert len(populated) == 2568
    targets = pd.to_datetime(populated["target_date"])
    assert targets.min() >= pd.Timestamp("2019-01-01")
    assert targets.max() <= pd.Timestamp("2021-01-01")

    raw_forms = pd.read_csv(FORMS_CSV, nrows=10, low_memory=False)
    raw_tasks = pd.read_csv(TASKS_CSV, nrows=10, low_memory=False)
    snapshot = compute_snapshot_date(raw_forms, raw_tasks)

    bad_dates = raw_tasks.copy()
    bad_dates.loc[0, "Created"] = "15/09/2020"
    bad_dates.loc[0, "Status Changed"] = "10/09/2020"
    with pytest.raises(ValueError, match="earlier than Created"):
        clean_tasks(bad_dates, snapshot)

    bad_type = raw_tasks.copy()
    bad_type.loc[0, "Type"] = "Unknown Experimental Type"
    with pytest.raises(ValueError, match="Unmapped task types"):
        clean_tasks(bad_type, snapshot)


def test_sql_kpi_exports_reconcile_totals() -> None:
    cat = pd.read_csv(PROCESSED_DIR / "kpi_closure_by_category.csv")
    prio = pd.read_csv(PROCESSED_DIR / "kpi_closure_by_priority.csv")
    trade = pd.read_csv(PROCESSED_DIR / "kpi_closure_by_trade.csv")
    monthly = pd.read_csv(PROCESSED_DIR / "kpi_monthly_backlog.csv")
    pareto = pd.read_csv(PROCESSED_DIR / "kpi_pareto_defects.csv")
    compliance = pd.read_csv(PROCESSED_DIR / "kpi_form_compliance.csv")
    reconcile = pd.read_csv(PROCESSED_DIR / "kpi_project_monthly_reconciliation.csv")

    for frame in (cat, prio, trade):
        assert int(frame["total_issues"].sum()) == 8174
        assert int(frame["closed_issues"].sum()) == 6805
        assert int(frame["open_backlog"].sum()) == 1369
        assert int(frame["overdue_open_backlog"].sum()) == 680

    assert (monthly["active_open_backlog_eom"] == monthly["cumulative_opened"] - monthly["cumulative_closed"]).all()
    assert int(monthly["opened_issues"].sum()) == 8174
    assert int(monthly["closed_issues"].sum()) == 6805
    assert int(monthly["active_open_backlog_eom"].iloc[-1]) == 1369

    assert int(pareto["issue_count"].sum()) == 8174
    assert pareto["defect_type_clean"].is_unique
    assert pareto["cumulative_pct"].is_monotonic_increasing
    assert pareto["cumulative_pct"].iloc[-1] == pytest.approx(100.0)

    assert int(compliance["total_forms"].sum()) == 10254
    assert int(compliance["closed_forms"].sum()) == 7537
    assert int(compliance["open_forms"].sum()) == 2717

    assert int(reconcile["forms_created"].sum()) == 10254
    assert int(reconcile["tasks_created_all"].sum()) == 12424
    assert int(reconcile["actionable_issues_created"].sum()) == 8174


def test_four_report_figures_exist_and_nonempty() -> None:
    expected = [
        "pareto_defects.png",
        "closure_time_by_category.png",
        "monthly_backlog_burnup.png",
        "form_compliance_summary.png",
    ]
    for filename in expected:
        path = FIGURES_DIR / filename
        assert path.exists(), f"Missing report chart {path}"
        assert path.stat().st_size > 20_000


def test_etl_isolated_run_smoke(tmp_path: Path) -> None:
    result = run_etl(
        db_path=tmp_path / "test.duckdb",
        processed_dir=tmp_path / "processed",
        reports_dir=tmp_path / "reports",
        figures_dir=tmp_path / "figures",
        make_plots=False,
    )
    assert (tmp_path / "test.duckdb").exists()
    assert (tmp_path / "processed" / "fact_tasks.csv").exists()
    assert result["audit"]["tasks_summary"]["actionable_issues"] == 8174


def test_streamlit_helpers_and_app_smoke(etl_outputs: dict) -> None:
    tasks = etl_outputs["tasks"].copy()
    forms = etl_outputs["forms"].copy()
    tasks["created_date"] = pd.to_datetime(tasks["created_date"]).dt.date
    tasks["status_changed_date"] = pd.to_datetime(tasks["status_changed_date"]).dt.date
    forms["created_date"] = pd.to_datetime(forms["created_date"]).dt.date
    forms["status_changed_date"] = pd.to_datetime(forms["status_changed_date"]).dt.date

    filtered = filter_tasks(
        tasks=tasks,
        projects=sorted(tasks["project_id"].unique().tolist()),
        date_range=(date(2019, 1, 1), date(2020, 12, 31)),
        categories=sorted(tasks["issue_category"].unique().tolist()),
        trades=sorted(tasks["trade_clean"].unique().tolist()),
        priorities=sorted(tasks["priority_level"].unique().tolist()),
        status_scope="All Tasks",
        actionable_only=True,
        exclude_non_prod=False,
    )
    kpis = summarize_kpis(filtered, forms)
    assert kpis["total_tasks"] == 8174
    assert kpis["open_count"] == 1369

    pareto = build_pareto_table(filtered, "defect_type_clean")
    assert pareto["issue_count"].sum() == 8174
    monthly = build_monthly_series(filtered)
    assert int(monthly["active_open_backlog"].iloc[-1]) == 1369

    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"), default_timeout=20)
    app.run()
    assert not app.exception
