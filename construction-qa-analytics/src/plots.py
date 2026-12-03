"""Export executive 300 DPI QA/QC figures from cleaned DuckDB/ETL tables."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import duckdb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd

from src.config import DUCKDB_PATH, FIGURES_DIR, PROCESSED_DIR

LOGGER = logging.getLogger(__name__)

# Colorblind-safe palette (Okabe-Ito inspired)
NAVY = "#1b4965"
TEAL = "#2a9d8f"
AMBER = "#d97706"
BRICK = "#b83a4b"
SLATE = "#64748b"
LIGHT_GRAY = "#e2e8f0"


def _apply_style() -> None:
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


def _save_figure(fig: Any, path: Path) -> None:
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    LOGGER.info("Saved figure %s", path.name)


def plot_pareto_defects(pareto_df: pd.DataFrame, output_path: Path) -> None:
    """Plot 80/20 Pareto bar + cumulative percentage curve of actionable defect types."""
    top_n = 10
    top = pareto_df.head(top_n).copy()
    if len(pareto_df) > top_n:
        rest = pareto_df.iloc[top_n:]
        rest_count = int(rest["issue_count"].sum())
        total = int(pareto_df["issue_count"].sum())
        other_row = pd.DataFrame([{
            "defect_type_clean": f"Other Types ({len(rest)})",
            "issue_count": rest_count,
            "cumulative_pct": 100.0,
            "pareto_band": "Long Tail (>80%)",
            "share_pct": round(100.0 * rest_count / total, 2),
        }])
        plot_df = pd.concat([top, other_row], ignore_index=True)
    else:
        plot_df = top

    x = np.arange(len(plot_df))
    colors = [AMBER if band.startswith("Vital") else NAVY for band in plot_df["pareto_band"]]

    fig, ax1 = plt.subplots(figsize=(11.5, 5.8), layout="constrained")
    bars = ax1.bar(x, plot_df["issue_count"], color=colors, width=0.66, zorder=3)
    ax1.set_ylabel("Actionable issue count (tickets)", color=NAVY)
    ax1.set_xticks(x)
    ax1.set_xticklabels(plot_df["defect_type_clean"], rotation=28, ha="right", fontsize=9)
    ax1.grid(axis="y", color=LIGHT_GRAY, linewidth=0.7, zorder=0)
    ax1.set_ylim(0, plot_df["issue_count"].max() * 1.15)

    for bar, count, share in zip(bars, plot_df["issue_count"], plot_df["share_pct"], strict=True):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + plot_df["issue_count"].max() * 0.015,
            f"{int(count):,}\n({share:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=8,
            color="#1e293b",
        )

    ax2 = ax1.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(
        x,
        plot_df["cumulative_pct"],
        color=BRICK,
        marker="o",
        linewidth=2.2,
        markersize=5,
        label="Cumulative share (%)",
        zorder=5,
    )
    ax2.axhline(80.0, color=SLATE, linestyle="--", linewidth=1.2, label="80% Pareto threshold")
    ax2.set_ylabel("Cumulative share (%)", color=BRICK)
    ax2.set_ylim(0, 108)
    ax2.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))

    vital_handle = plt.Rectangle((0, 0), 1, 1, color=AMBER, label="Vital Few (<=80% cumulative)")
    tail_handle = plt.Rectangle((0, 0), 1, 1, color=NAVY, label="Long Tail (>80%)")
    line_handles, line_labels = ax2.get_legend_handles_labels()
    ax1.legend(
        handles=[vital_handle, tail_handle, *line_handles],
        labels=["Vital Few (<=80% cumulative)", "Long Tail (>80%)", *line_labels],
        loc="center right",
        frameon=True,
        facecolor="white",
        edgecolor=LIGHT_GRAY,
        fontsize=8.5,
    )

    total_n = int(pareto_df["issue_count"].sum())
    fig.suptitle(
        "Pareto (80/20) Breakdown of Recurring Site Defects & Actionable Issues",
        fontsize=13,
        fontweight="bold",
        x=0.02,
        ha="left",
    )
    ax1.set_title(
        f"Closed & open actionable tasks (n = {total_n:,}); excludes good observations and progress photos",
        fontsize=9.5,
        fontweight="normal",
        color=SLATE,
        loc="left",
        pad=10,
    )
    _save_figure(fig, output_path)


def plot_closure_boxplot(tasks: pd.DataFrame, output_path: Path) -> None:
    """Plot horizontal closure duration boxplot (5th-95th whiskers) with mean & median labels."""
    closed = tasks[tasks["is_actionable_issue"] & tasks["is_closed"] & tasks["closure_days"].notna()].copy()
    stats = (
        closed.groupby("issue_category")["closure_days"]
        .agg(
            count="count",
            median="median",
            mean="mean",
            p90=lambda s: float(np.quantile(s, 0.90)),
            p95=lambda s: float(np.quantile(s, 0.95)),
        )
        .sort_values("median", ascending=True)
    )

    categories = stats.index.tolist()
    series_list = [closed.loc[closed["issue_category"] == cat, "closure_days"].to_numpy() for cat in categories]

    fig, ax = plt.subplots(figsize=(11.2, 5.4), layout="constrained")
    box = ax.boxplot(
        series_list,
        orientation="horizontal",
        whis=(5, 95),
        showfliers=False,
        patch_artist=True,
        widths=0.52,
        medianprops={"color": BRICK, "linewidth": 2.2},
        whiskerprops={"color": SLATE, "linewidth": 1.3},
        capprops={"color": SLATE, "linewidth": 1.3},
        boxprops={"facecolor": "#d8e6f0", "edgecolor": NAVY, "linewidth": 1.3},
    )
    del box

    y_pos = np.arange(1, len(categories) + 1)
    ax.scatter(stats["mean"], y_pos, color=AMBER, marker="D", s=55, zorder=5, label="Mean (days)")
    ax.plot([], [], color=BRICK, linewidth=2.2, label="Median (days)")

    x_max = float(stats["p95"].max()) * 1.36
    ax.set_xlim(-3, x_max)
    for idx, cat in enumerate(categories, start=1):
        row = stats.loc[cat]
        label = (
            f"n={int(row['count']):,} | Med={row['median']:.0f}d | "
            f"Mean={row['mean']:.1f}d | P90={row['p90']:.0f}d"
        )
        ax.text(float(row["p95"]) + x_max * 0.02, idx, label, va="center", ha="left", fontsize=8.8, color="#1e293b")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(categories, fontsize=10)
    ax.set_xlabel("Closure duration from Created to Status Changed (days)")
    ax.grid(axis="x", color=LIGHT_GRAY, linewidth=0.7)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=LIGHT_GRAY)

    fig.suptitle(
        "Snag & Issue Closure Time Distribution by Category",
        fontsize=13,
        fontweight="bold",
        x=0.02,
        ha="left",
    )
    ax.set_title(
        f"Closed actionable issues (n = {len(closed):,}); boxes show IQR, whiskers show 5th–95th percentiles",
        fontsize=9.5,
        fontweight="normal",
        color=SLATE,
        loc="left",
        pad=10,
    )
    _save_figure(fig, output_path)


def plot_monthly_burnup(monthly_df: pd.DataFrame, output_path: Path) -> None:
    """Plot cumulative opened vs. closed burn-up and monthly flow + overdue backlog rate."""
    df = monthly_df.copy()
    x = np.arange(len(df))
    labels = df["year_month"].tolist()

    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1, figsize=(11.5, 7.6), sharex=True, gridspec_kw={"height_ratios": [1.15, 1.0]}, layout="constrained"
    )

    ax_top.plot(x, df["cumulative_opened"], color=NAVY, linewidth=2.3, marker="o", markersize=4, label="Cumulative opened")
    ax_top.plot(x, df["cumulative_closed"], color=TEAL, linewidth=2.3, marker="s", markersize=4, label="Cumulative closed")
    ax_top.fill_between(
        x,
        df["cumulative_closed"],
        df["cumulative_opened"],
        color=AMBER,
        alpha=0.18,
        label="Active open backlog gap",
    )
    ax_top.plot(
        x,
        df["overdue_backlog_eom"],
        color=BRICK,
        linestyle="--",
        linewidth=1.8,
        label="Past-target open backlog (EOM)",
    )

    last_x = x[-1]
    last_row = df.iloc[-1]
    ax_top.annotate(
        f"Open backlog: {int(last_row['active_open_backlog_eom']):,}\n"
        f"Past target: {int(last_row['overdue_backlog_eom']):,} ({last_row['overdue_backlog_rate_pct']:.1f}%)",
        xy=(last_x, last_row["cumulative_opened"]),
        xytext=(max(0, last_x - 5.5), last_row["cumulative_opened"] * 0.90),
        arrowprops={"arrowstyle": "->", "color": SLATE, "lw": 1.0},
        fontsize=8.8,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#fffbeb", "edgecolor": AMBER, "alpha": 0.95},
    )
    ax_top.set_ylabel("Cumulative issues (tickets)")
    ax_top.grid(axis="y", color=LIGHT_GRAY, linewidth=0.7)
    ax_top.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=LIGHT_GRAY, fontsize=8.5)
    ax_top.set_title(
        "Cumulative opened vs. closed burn-up and active backlog",
        fontsize=10,
        fontweight="normal",
        color=SLATE,
        loc="left",
    )

    width = 0.38
    ax_bot.bar(x - width / 2, df["opened_issues"], width=width, color=NAVY, label="Opened in month", zorder=3)
    ax_bot.bar(x + width / 2, df["closed_issues"], width=width, color=TEAL, label="Closed in month", zorder=3)
    ax_bot.set_ylabel("Monthly issues (tickets)")
    ax_bot.set_ylim(0, float(max(df["opened_issues"].max(), df["closed_issues"].max())) * 1.25)
    ax_bot.grid(axis="y", color=LIGHT_GRAY, linewidth=0.7, zorder=0)
    ax_bot.set_xticks(x)
    ax_bot.set_xticklabels(labels, rotation=35, ha="right", fontsize=8.8)

    ax_rate = ax_bot.twinx()
    ax_rate.spines["top"].set_visible(False)
    ax_rate.plot(
        x,
        df["overdue_backlog_rate_pct"],
        color=BRICK,
        marker="D",
        markersize=4,
        linewidth=1.8,
        label="Past-target backlog rate (%)",
        zorder=5,
    )
    ax_rate.set_ylabel("Past-target rate (% of EOM backlog)", color=BRICK)
    ax_rate.set_ylim(0, 135)
    ax_rate.set_yticks([0, 20, 40, 60, 80, 100])
    ax_rate.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))

    h1, l1 = ax_bot.get_legend_handles_labels()
    h2, l2 = ax_rate.get_legend_handles_labels()
    ax_bot.legend(
        handles=[*h1, *h2],
        labels=[*l1, *l2],
        loc="upper left",
        ncol=3,
        frameon=True,
        facecolor="white",
        edgecolor=LIGHT_GRAY,
        fontsize=8.3,
    )
    ax_bot.set_title(
        "Monthly inflow vs. closure throughput and EOM past-target rate",
        fontsize=10,
        fontweight="normal",
        color=SLATE,
        loc="left",
    )

    fig.suptitle(
        "Monthly Snag Backlog Burn-Up & Overdue Rate (Mar 2019 – Sep 2020)",
        fontsize=13,
        fontweight="bold",
        x=0.02,
        ha="left",
    )
    _save_figure(fig, output_path)


def plot_compliance_summary(forms: pd.DataFrame, output_path: Path) -> None:
    """Plot form completion rate and evidence compliance across projects and form groups."""
    by_project = (
        forms.groupby("project_id")
        .agg(
            total=("ref", "count"),
            completion_pct=("is_closed", lambda s: float(s.mean() * 100)),
            evidence_pct=("has_evidence", lambda s: float(s.mean() * 100)),
        )
        .reset_index()
    )
    from src.config import PROJECT_LABELS

    by_project["label"] = by_project["project_id"].map(
        lambda pid: f"{PROJECT_LABELS.get(int(pid), pid)} (n={int(by_project.loc[by_project['project_id'] == pid, 'total'].iloc[0]):,})"
    )
    by_project = by_project.sort_values("completion_pct", ascending=True)

    by_group = (
        forms.groupby("form_group_clean")
        .agg(
            total=("ref", "count"),
            completion_pct=("is_closed", lambda s: float(s.mean() * 100)),
            evidence_pct=("has_evidence", lambda s: float(s.mean() * 100)),
        )
        .reset_index()
        .sort_values("completion_pct", ascending=True)
    )
    by_group["label"] = by_group.apply(
        lambda r: f"{r['form_group_clean']} (n={int(r['total']):,})", axis=1
    )

    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(13.2, 5.4), layout="constrained")
    for ax, df_sub, title in [
        (ax_left, by_project, "By project site"),
        (ax_right, by_group, "By inspection form group"),
    ]:
        y = np.arange(len(df_sub))
        h = 0.36
        bars_comp = ax.barh(y + h / 2, df_sub["completion_pct"], height=h, color=NAVY, label="Form completion (%)")
        bars_evid = ax.barh(y - h / 2, df_sub["evidence_pct"], height=h, color=TEAL, label="Evidence attached (%)")
        ax.set_yticks(y)
        ax.set_yticklabels(df_sub["label"], fontsize=9)
        ax.set_xlim(0, 114)
        ax.xaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
        ax.set_xlabel("Percentage of forms (%)")
        ax.grid(axis="x", color=LIGHT_GRAY, linewidth=0.7)
        ax.set_axisbelow(True)
        ax.set_title(title, fontsize=10.5, fontweight="bold", loc="left", color="#1e293b")
        for bar in bars_comp:
            val = bar.get_width()
            ax.text(val + 1.2, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%", va="center", fontsize=7.8, color=NAVY)
        for bar in bars_evid:
            val = bar.get_width()
            ax.text(val + 1.2, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%", va="center", fontsize=7.8, color=TEAL)

    handles, labels = ax_right.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="outside upper right",
        ncol=2,
        frameon=True,
        facecolor="white",
        edgecolor=LIGHT_GRAY,
        fontsize=8.8,
    )
    fig.suptitle(
        "Inspection Form Completion & Evidence Compliance (n = 10,254 Forms)",
        fontsize=13,
        fontweight="bold",
        x=0.02,
        ha="left",
    )
    _save_figure(fig, output_path)


def generate_all_plots(
    forms: pd.DataFrame,
    tasks: pd.DataFrame,
    kpi_frames: dict[str, pd.DataFrame],
    output_dir: Path = FIGURES_DIR,
) -> list[Path]:
    """Render all 4 executive 300 DPI PNG figures and return their file paths."""
    _apply_style()
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = [
        output_dir / "pareto_defects.png",
        output_dir / "closure_time_by_category.png",
        output_dir / "monthly_backlog_burnup.png",
        output_dir / "form_compliance_summary.png",
    ]
    plot_pareto_defects(kpi_frames["kpi_pareto_defects"], paths[0])
    plot_closure_boxplot(tasks, paths[1])
    plot_monthly_burnup(kpi_frames["kpi_monthly_backlog"], paths[2])
    plot_compliance_summary(forms, paths[3])
    return paths


def main() -> None:
    """Regenerate figures directly from the materialized DuckDB / processed exports."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    with duckdb.connect(str(DUCKDB_PATH), read_only=True) as conn:
        forms = conn.execute("SELECT * FROM forms").df()
        tasks = conn.execute("SELECT * FROM tasks").df()
        kpi_frames = {
            "kpi_pareto_defects": pd.read_csv(PROCESSED_DIR / "kpi_pareto_defects.csv"),
            "kpi_monthly_backlog": pd.read_csv(PROCESSED_DIR / "kpi_monthly_backlog.csv"),
        }
    generate_all_plots(forms=forms, tasks=tasks, kpi_frames=kpi_frames, output_dir=FIGURES_DIR)


if __name__ == "__main__":
    main()
