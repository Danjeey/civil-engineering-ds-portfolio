"""Interactive Construction Site Controls & QA/QC Weekly Progress Dashboard.

Run from ``construction-qa-analytics`` via ``streamlit run app/streamlit_app.py``.
Requires ``python -m src.etl`` to have materialized ``data/processed/site_qaqc.duckdb``.
"""

from __future__ import annotations

import logging
import sys
from datetime import date
from pathlib import Path
from typing import Any

import duckdb
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import DUCKDB_PATH, PROCESSED_DIR

LOGGER = logging.getLogger(__name__)

NAVY = "#1b4965"
TEAL = "#2a9d8f"
AMBER = "#d97706"
BRICK = "#b83a4b"
SLATE = "#64748b"
LIGHT_GRAY = "#e2e8f0"


def file_signature(path: Path) -> tuple[str, int, int]:
    """Return a hashable file identity for Streamlit cache invalidation."""
    stat = path.stat()
    return str(path), stat.st_mtime_ns, stat.st_size


@st.cache_data(show_spinner=False)
def load_duckdb_tables(
    db_path: str, modified_ns: int, size: int
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load cleaned forms, tasks, and project dimension tables from DuckDB."""
    del modified_ns, size
    with duckdb.connect(db_path, read_only=True) as conn:
        forms = conn.execute("SELECT * FROM forms").df()
        tasks = conn.execute("SELECT * FROM tasks").df()
        dim_projects = conn.execute("SELECT * FROM dim_projects").df()
    for frame in (forms, tasks):
        frame["created_date"] = pd.to_datetime(frame["created_date"]).dt.date
        frame["status_changed_date"] = pd.to_datetime(frame["status_changed_date"]).dt.date
    tasks["target_date"] = pd.to_datetime(tasks["target_date"]).dt.date
    project_map = dict(zip(dim_projects["project_id"], dim_projects["project_name"], strict=True))
    forms["project_name"] = forms["project_id"].map(project_map)
    tasks["project_name"] = tasks["project_id"].map(project_map)
    return forms, tasks, dim_projects


def filter_tasks(
    tasks: pd.DataFrame,
    projects: list[int],
    date_range: tuple[date, date],
    categories: list[str],
    trades: list[str],
    priorities: list[str],
    status_scope: str,
    actionable_only: bool,
    exclude_non_prod: bool,
) -> pd.DataFrame:
    """Apply weekly meeting sidebar filters to the task register."""
    start_dt, end_dt = date_range
    mask = (
        tasks["project_id"].isin(projects)
        & (tasks["created_date"] >= start_dt)
        & (tasks["created_date"] <= end_dt)
        & tasks["issue_category"].isin(categories)
        & tasks["trade_clean"].isin(trades)
        & tasks["priority_level"].isin(priorities)
    )
    if actionable_only:
        mask &= tasks["is_actionable_issue"]
    if exclude_non_prod:
        mask &= ~tasks["is_non_production_area"]
    if status_scope == "Open Backlog Only":
        mask &= ~tasks["is_closed"]
    elif status_scope == "Overdue Open Only":
        mask &= (~tasks["is_closed"]) & tasks["is_overdue"]
    elif status_scope == "Closed Only":
        mask &= tasks["is_closed"]
    return tasks.loc[mask].copy()


def filter_forms(
    forms: pd.DataFrame,
    projects: list[int],
    date_range: tuple[date, date],
    exclude_non_prod: bool,
    exclude_cloned_1343: bool,
) -> pd.DataFrame:
    """Apply project, date, and scope filters to inspection forms."""
    start_dt, end_dt = date_range
    mask = (
        forms["project_id"].isin(projects)
        & (forms["created_date"] >= start_dt)
        & (forms["created_date"] <= end_dt)
    )
    if exclude_non_prod:
        mask &= ~forms["is_non_production_area"]
    if exclude_cloned_1343:
        mask &= forms["project_id"] != 1343
    return forms.loc[mask].copy()


def summarize_kpis(tasks_df: pd.DataFrame, forms_df: pd.DataFrame) -> dict[str, Any]:
    """Compute top-line metrics for the filtered site progress view."""
    total_tasks = len(tasks_df)
    open_tasks = tasks_df[~tasks_df["is_closed"]]
    closed_tasks = tasks_df[tasks_df["is_closed"]]
    overdue_open = int(open_tasks["is_overdue"].sum()) if len(open_tasks) else 0
    open_count = len(open_tasks)
    total_forms = len(forms_df)
    return {
        "total_tasks": total_tasks,
        "open_count": open_count,
        "closed_count": len(closed_tasks),
        "open_pct": round(100.0 * open_count / total_tasks, 1) if total_tasks else 0.0,
        "overdue_open": overdue_open,
        "overdue_open_pct": round(100.0 * overdue_open / open_count, 1) if open_count else 0.0,
        "median_closure": float(closed_tasks["closure_days"].median()) if len(closed_tasks) else np.nan,
        "mean_closure": float(closed_tasks["closure_days"].mean()) if len(closed_tasks) else np.nan,
        "p90_closure": float(closed_tasks["closure_days"].quantile(0.90)) if len(closed_tasks) else np.nan,
        "median_open_age": float(open_tasks["open_age_days"].median()) if len(open_tasks) else np.nan,
        "total_forms": total_forms,
        "form_completion_pct": round(float(forms_df["is_closed"].mean() * 100), 1) if total_forms else 0.0,
        "form_evidence_pct": round(float(forms_df["has_evidence"].mean() * 100), 1) if total_forms else 0.0,
    }


def build_pareto_table(tasks_df: pd.DataFrame, column: str = "defect_type_clean") -> pd.DataFrame:
    """Compute 80/20 Pareto table over any categorical dimension."""
    subset = tasks_df[tasks_df[column].notna() & (tasks_df[column] != "Unspecified")] if column == "cause_clean" else tasks_df
    if subset.empty:
        return pd.DataFrame(columns=[column, "issue_count", "open_backlog", "median_closure_days", "share_pct", "cumulative_pct"])
    grouped = (
        subset.groupby(column, dropna=False)
        .agg(
            issue_count=("ref", "count"),
            open_backlog=("is_closed", lambda s: int((~s).sum())),
            median_closure_days=("closure_days", "median"),
        )
        .reset_index()
        .sort_values(["issue_count", column], ascending=[False, True])
        .reset_index(drop=True)
    )
    total = int(grouped["issue_count"].sum())
    grouped["share_pct"] = (100.0 * grouped["issue_count"] / total).round(2)
    grouped["cumulative_pct"] = (100.0 * grouped["issue_count"].cumsum() / total).round(2)
    return grouped


def build_monthly_series(tasks_df: pd.DataFrame) -> pd.DataFrame:
    """Build monthly opened, closed, and cumulative open backlog series."""
    if tasks_df.empty:
        return pd.DataFrame()
    created_m = pd.to_datetime(tasks_df["created_date"]).dt.to_period("M")
    changed_m = pd.to_datetime(tasks_df["status_changed_date"]).dt.to_period("M")
    min_m = created_m.min()
    max_m = max(created_m.max(), changed_m.max())
    periods = pd.period_range(min_m, max_m, freq="M")

    opened = created_m.value_counts().reindex(periods, fill_value=0)
    closed = changed_m[tasks_df["is_closed"]].value_counts().reindex(periods, fill_value=0)
    df = pd.DataFrame({
        "year_month": [str(p) for p in periods],
        "opened_issues": opened.to_numpy(dtype=int),
        "closed_issues": closed.to_numpy(dtype=int),
    })
    df["cumulative_opened"] = df["opened_issues"].cumsum()
    df["cumulative_closed"] = df["closed_issues"].cumsum()
    df["active_open_backlog"] = df["cumulative_opened"] - df["cumulative_closed"]
    return df


def _render_burnup_chart(monthly_df: pd.DataFrame) -> plt.Figure:
    x = np.arange(len(monthly_df))
    fig, ax = plt.subplots(figsize=(10.5, 4.2), layout="constrained")
    fig.patch.set_facecolor("white")
    ax.plot(x, monthly_df["cumulative_opened"], color=NAVY, linewidth=2.2, marker="o", markersize=4, label="Cumulative opened")
    ax.plot(x, monthly_df["cumulative_closed"], color=TEAL, linewidth=2.2, marker="s", markersize=4, label="Cumulative closed")
    ax.fill_between(
        x,
        monthly_df["cumulative_closed"],
        monthly_df["cumulative_opened"],
        color=AMBER,
        alpha=0.20,
        label="Active open backlog",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(monthly_df["year_month"], rotation=35, ha="right", fontsize=8.5)
    ax.set_ylabel("Cumulative issues (tickets)")
    ax.grid(axis="y", color=LIGHT_GRAY, linewidth=0.7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=LIGHT_GRAY, fontsize=8.5)
    ax.set_title("Filtered Backlog Burn-Up Trajectory", loc="left", fontsize=11, fontweight="bold")
    return fig


def _render_pareto_chart(pareto_df: pd.DataFrame, label_col: str, title: str) -> plt.Figure:
    top = pareto_df.head(10).copy()
    x = np.arange(len(top))
    fig, ax1 = plt.subplots(figsize=(10.5, 4.3), layout="constrained")
    fig.patch.set_facecolor("white")
    colors = [AMBER if pct <= 80.0 else NAVY for pct in top["cumulative_pct"]]
    ax1.bar(x, top["issue_count"], color=colors, width=0.65, zorder=3)
    ax1.set_xticks(x)
    ax1.set_xticklabels(top[label_col], rotation=25, ha="right", fontsize=8.5)
    ax1.set_ylabel("Issue count", color=NAVY)
    ax1.grid(axis="y", color=LIGHT_GRAY, linewidth=0.7, zorder=0)
    ax1.spines["top"].set_visible(False)

    ax2 = ax1.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(x, top["cumulative_pct"], color=BRICK, marker="o", linewidth=2.0, markersize=4.5, label="Cumulative %")
    ax2.axhline(80.0, color=SLATE, linestyle="--", linewidth=1.1, label="80% threshold")
    ax2.set_ylim(0, 108)
    ax2.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    ax2.set_ylabel("Cumulative share (%)", color=BRICK)
    ax1.set_title(title, loc="left", fontsize=11, fontweight="bold")
    return fig


def _sidebar_filters(
    forms: pd.DataFrame, tasks: pd.DataFrame, dim_projects: pd.DataFrame
) -> dict[str, Any]:
    with st.sidebar:
        st.markdown("### Weekly Progress Controls")
        project_options = dim_projects["project_id"].tolist()
        project_names = dict(zip(dim_projects["project_id"], dim_projects["project_name"], strict=True))
        selected_projects = st.multiselect(
            "Project site(s)",
            options=project_options,
            default=project_options,
            format_func=lambda pid: project_names.get(pid, str(pid)),
        )

        min_date = min(forms["created_date"].min(), tasks["created_date"].min())
        max_date = max(forms["created_date"].max(), tasks["created_date"].max())
        date_selection = st.date_input(
            "Created date range",
            value=(min_date, max_date),
            min_value=min_date,
            max_value=max_date,
        )
        if isinstance(date_selection, tuple) and len(date_selection) == 2:
            date_range = date_selection
        else:
            date_range = (min_date, max_date)

        st.markdown("### Snag & Trade Scope")
        actionable_only = st.toggle(
            "Actionable defects & issues only",
            value=True,
            help="Excludes positive good observations and progress/delivery photo records.",
        )
        exclude_non_prod = st.toggle(
            "Exclude Training & Deleted folders",
            value=True,
            help="Excludes 35 tasks and 43 forms tagged in 'Training Area' or 'Items to Be Deleted'.",
        )
        exclude_cloned_1343 = st.toggle(
            "Exclude cloned Project 1343 forms",
            value=False,
            help="In the raw export, Project 1343 (396 forms) is an exact copy of Project 1345.",
        )

        available_categories = sorted(tasks["issue_category"].unique().tolist())
        default_categories = (
            sorted(tasks.loc[tasks["is_actionable_issue"], "issue_category"].unique().tolist())
            if actionable_only
            else available_categories
        )
        selected_categories = st.multiselect(
            "Issue category",
            options=available_categories,
            default=default_categories,
        )

        all_trades = sorted(tasks["trade_clean"].unique().tolist())
        selected_trades = st.multiselect(
            "Responsible trade package",
            options=all_trades,
            default=all_trades,
        )

        all_priorities = ["High", "Medium", "Low", "Lookahead Scheduled", "Unspecified"]
        selected_priorities = st.multiselect(
            "Priority level",
            options=all_priorities,
            default=all_priorities,
        )

        status_scope = st.selectbox(
            "Ticket status scope",
            options=["All Tasks", "Open Backlog Only", "Overdue Open Only", "Closed Only"],
            index=0,
        )

    return {
        "projects": selected_projects,
        "date_range": date_range,
        "actionable_only": actionable_only,
        "exclude_non_prod": exclude_non_prod,
        "exclude_cloned_1343": exclude_cloned_1343,
        "categories": selected_categories,
        "trades": selected_trades,
        "priorities": selected_priorities,
        "status_scope": status_scope,
    }


def main() -> None:
    """Render the Site Controls Streamlit dashboard."""
    st.set_page_config(page_title="Construction Site QA/QC & Snagging Controls", page_icon="🏗️", layout="wide")
    st.markdown(
        """<style>
        .block-container {max-width: 1240px; padding-top: 2.5rem;}
        .eyebrow {font-size: .75rem; font-weight: 700; letter-spacing: .12em;
                  opacity: .72; text-transform: uppercase; margin-bottom: .35rem;}
        </style>""",
        unsafe_allow_html=True,
    )
    st.markdown('<div class="eyebrow">Site QA/QC & Project Controls · Field-App Analytics</div>', unsafe_allow_html=True)
    st.title("Construction Site QA/QC & Snagging Analytics")
    st.caption(
        "Weekly progress meeting controls across 8 anonymized construction projects (Forms & Tasks field-app exports). "
        "Open tickets are tracked separately by snapshot age and never dropped or leaked into closed duration statistics."
    )

    try:
        forms, tasks, dim_projects = load_duckdb_tables(*file_signature(DUCKDB_PATH))
    except FileNotFoundError:
        st.info("DuckDB warehouse not found. Run `python -m src.etl` from `construction-qa-analytics/`, then refresh.")
        st.stop()
    except Exception:
        LOGGER.exception("Failed loading site_qaqc.duckdb")
        st.error("Unable to load `data/processed/site_qaqc.duckdb`. Rerun `python -m src.etl` and refresh.")
        st.stop()

    filters = _sidebar_filters(forms, tasks, dim_projects)
    if not filters["projects"] or not filters["categories"] or not filters["trades"] or not filters["priorities"]:
        st.warning("Select at least one project, category, trade, and priority in the sidebar to view metrics.")
        st.stop()

    filtered_tasks = filter_tasks(
        tasks=tasks,
        projects=filters["projects"],
        date_range=filters["date_range"],
        categories=filters["categories"],
        trades=filters["trades"],
        priorities=filters["priorities"],
        status_scope=filters["status_scope"],
        actionable_only=filters["actionable_only"],
        exclude_non_prod=filters["exclude_non_prod"],
    )
    filtered_tasks["is_overdue_open"] = (~filtered_tasks["is_closed"]) & filtered_tasks["is_overdue"]
    filtered_forms = filter_forms(
        forms=forms,
        projects=filters["projects"],
        date_range=filters["date_range"],
        exclude_non_prod=filters["exclude_non_prod"],
        exclude_cloned_1343=filters["exclude_cloned_1343"],
    )
    kpis = summarize_kpis(filtered_tasks, filtered_forms)

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Filtered Tasks", f"{kpis['total_tasks']:,}", help="Count of task items matching current filters.")
    c2.metric("Open Backlog", f"{kpis['open_count']:,}", delta=f"{kpis['open_pct']:.1f}% open", delta_color="off")
    c3.metric(
        "Overdue Open",
        f"{kpis['overdue_open']:,}",
        delta=f"{kpis['overdue_open_pct']:.1f}% of open",
        delta_color="inverse",
        help="Open tasks flagged OverDue=True (requires a Target date).",
    )
    median_str = f"{kpis['median_closure']:.1f} d" if np.isfinite(kpis["median_closure"]) else "—"
    mean_help = f"Mean: {kpis['mean_closure']:.1f} d · P90: {kpis['p90_closure']:.1f} d" if np.isfinite(kpis["mean_closure"]) else "No closed items in selection."
    c4.metric("Median Closure", median_str, help=mean_help)
    c5.metric(
        "Form Completion",
        f"{kpis['form_completion_pct']:.1f}%",
        delta=f"{kpis['form_evidence_pct']:.1f}% with evidence",
        delta_color="off",
    )

    tab_overview, tab_pareto, tab_backlog, tab_forms = st.tabs([
        "Backlog & Closure SLA",
        "Pareto & Trade Bottlenecks",
        "Open Backlog Register",
        "Form Compliance & Audit",
    ])

    with tab_overview:
        if filtered_tasks.empty:
            st.info("No tasks match the current filter combination.")
        else:
            monthly_df = build_monthly_series(filtered_tasks)
            if not monthly_df.empty:
                fig = _render_burnup_chart(monthly_df)
                st.pyplot(fig)
                plt.close(fig)

            col_left, col_right = st.columns(2)
            with col_left:
                st.markdown("#### Closure SLA by Issue Category")
                cat_summary = (
                    filtered_tasks.groupby("issue_category")
                    .agg(
                        Total=("ref", "count"),
                        Closed=("is_closed", "sum"),
                        Open=("is_closed", lambda s: int((~s).sum())),
                        Overdue_Open=("is_overdue_open", "sum"),
                        Median_Days=("closure_days", "median"),
                        Mean_Days=("closure_days", "mean"),
                        P90_Days=("closure_days", lambda s: float(s.dropna().quantile(0.90)) if s.notna().any() else np.nan),
                    )
                    .reset_index()
                    .sort_values("Total", ascending=False)
                )
                st.dataframe(cat_summary.round(2), hide_index=True, width="stretch")

            with col_right:
                st.markdown("#### Closure SLA by Priority")
                prio_summary = (
                    filtered_tasks.groupby("priority_level")
                    .agg(
                        Total=("ref", "count"),
                        Closed=("is_closed", "sum"),
                        Open=("is_closed", lambda s: int((~s).sum())),
                        Median_Days=("closure_days", "median"),
                        Mean_Days=("closure_days", "mean"),
                    )
                    .reset_index()
                    .sort_values("Total", ascending=False)
                )
                st.dataframe(prio_summary.round(2), hide_index=True, width="stretch")

    with tab_pareto:
        if filtered_tasks.empty:
            st.info("No tasks match the current filter combination.")
        else:
            pareto_mode = st.radio(
                "Pareto dimension",
                options=["Defect / Issue Type", "Attributed Root Cause"],
                horizontal=True,
            )
            col_name = "defect_type_clean" if pareto_mode == "Defect / Issue Type" else "cause_clean"
            pareto_df = build_pareto_table(filtered_tasks, col_name)
            if not pareto_df.empty:
                fig = _render_pareto_chart(pareto_df, col_name, f"Top 10 {pareto_mode} (80/20 Pareto)")
                st.pyplot(fig)
                plt.close(fig)
                st.dataframe(pareto_df.head(20), hide_index=True, width="stretch")

            st.markdown("#### Trade Package Accountability Scorecard")
            trade_df = (
                filtered_tasks.groupby("trade_clean")
                .agg(
                    Total=("ref", "count"),
                    Closed=("is_closed", "sum"),
                    Open_Backlog=("is_closed", lambda s: int((~s).sum())),
                    Overdue_Open=("is_overdue_open", "sum"),
                    Median_Closure_Days=("closure_days", "median"),
                    Mean_Open_Age_Days=("open_age_days", "mean"),
                )
                .reset_index()
                .sort_values(["Open_Backlog", "Total"], ascending=[False, False])
            )
            trade_df["Overdue_Open_Pct"] = np.where(
                trade_df["Open_Backlog"] > 0,
                (100.0 * trade_df["Overdue_Open"] / trade_df["Open_Backlog"]).round(1),
                0.0,
            )
            st.dataframe(trade_df.round(2), hide_index=True, width="stretch")

    with tab_backlog:
        open_register = filtered_tasks[~filtered_tasks["is_closed"]].copy()
        st.markdown(f"#### Active Open Backlog ({len(open_register):,} items)")
        if open_register.empty:
            st.success("No open backlog items in the current filter selection.")
        else:
            open_register = open_register.sort_values(
                ["is_overdue", "open_age_days", "created_date"],
                ascending=[False, False, True],
            )
            cols = [
                "project_name",
                "ref",
                "issue_category",
                "defect_type_clean",
                "trade_clean",
                "priority_level",
                "status_raw",
                "created_date",
                "target_date",
                "open_age_days",
                "is_overdue",
                "location",
                "description",
            ]
            st.dataframe(open_register[cols].head(300), hide_index=True, width="stretch")
            st.download_button(
                "Download filtered open backlog CSV",
                data=open_register[cols].to_csv(index=False).encode("utf-8"),
                file_name="site_open_backlog_register.csv",
                mime="text/csv",
            )

    with tab_forms:
        st.markdown("#### Inspection Form Completion & Evidence Compliance")
        if filtered_forms.empty:
            st.info("No inspection forms match the selected project/date filters.")
        else:
            comp_df = (
                filtered_forms.groupby(["project_name", "form_group_clean"])
                .agg(
                    Total_Forms=("ref", "count"),
                    Closed_Forms=("is_closed", "sum"),
                    Open_Forms=("is_closed", lambda s: int((~s).sum())),
                    Completion_Pct=("is_closed", lambda s: round(float(s.mean() * 100), 1)),
                    Evidence_Pct=("has_evidence", lambda s: round(float(s.mean() * 100), 1)),
                    Total_Actions=("total_actions", "sum"),
                    Open_Actions=("open_actions", "sum"),
                    Median_Cycle_Days=("cycle_days", "median"),
                )
                .reset_index()
                .sort_values(["project_name", "Total_Forms"], ascending=[True, False])
            )
            st.dataframe(comp_df, hide_index=True, width="stretch")

        with st.expander("Data governance & Power BI export schema notes"):
            st.markdown(
                f"""
                - **Composite keys:** Raw `Ref` values overlap across cloned/shared projects (`1343`/`1345` in Forms, `1329`/`1330` in Tasks). Both tables use `(project_id, ref)` as a 100% unique composite key.
                - **Excel Target dates:** Populated on `20.7%` of raw tasks as Excel serial numbers (`origin = 1899-12-30`).
                - **Forms ↔ Tasks link:** Raw `Tasks` has no `form_ref` foreign key column; `FormAnswer` tasks link to Forms at `(project_id, month)` / inspector-stem level without row-level fan-out.
                - **Power BI CSV exports:** All star-schema facts and KPI aggregates are exported to `{PROCESSED_DIR.as_posix()}`.
                """
            )


if __name__ == "__main__":
    main()
