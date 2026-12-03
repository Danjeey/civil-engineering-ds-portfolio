-- Core Site QA/QC & Snagging KPI Queries (DuckDB SQL)
-- Named blocks (`-- name: <query_name>`) are parsed and executed by `src/etl.py`.

-- name: kpi_closure_by_category
WITH actionable AS (
    SELECT *
    FROM tasks
    WHERE is_actionable_issue
)
SELECT
    issue_category,
    COUNT(*) AS total_issues,
    SUM(CASE WHEN is_closed THEN 1 ELSE 0 END) AS closed_issues,
    SUM(CASE WHEN NOT is_closed THEN 1 ELSE 0 END) AS open_backlog,
    SUM(CASE WHEN NOT is_closed AND is_overdue THEN 1 ELSE 0 END) AS overdue_open_backlog,
    ROUND(100.0 * SUM(CASE WHEN NOT is_closed AND is_overdue THEN 1 ELSE 0 END)
          / NULLIF(SUM(CASE WHEN NOT is_closed THEN 1 ELSE 0 END), 0), 2) AS overdue_backlog_pct,
    ROUND(AVG(closure_days), 2) AS mean_closure_days,
    ROUND(MEDIAN(closure_days), 2) AS median_closure_days,
    ROUND(QUANTILE_CONT(closure_days, 0.90), 2) AS p90_closure_days,
    ROUND(AVG(open_age_days), 2) AS mean_open_age_days,
    ROUND(MEDIAN(open_age_days), 2) AS median_open_age_days
FROM actionable
GROUP BY issue_category
ORDER BY total_issues DESC;

-- name: kpi_closure_by_priority
WITH actionable AS (
    SELECT *
    FROM tasks
    WHERE is_actionable_issue
)
SELECT
    priority_level,
    COUNT(*) AS total_issues,
    SUM(CASE WHEN is_closed THEN 1 ELSE 0 END) AS closed_issues,
    SUM(CASE WHEN NOT is_closed THEN 1 ELSE 0 END) AS open_backlog,
    SUM(CASE WHEN NOT is_closed AND is_overdue THEN 1 ELSE 0 END) AS overdue_open_backlog,
    ROUND(100.0 * SUM(CASE WHEN NOT is_closed AND is_overdue THEN 1 ELSE 0 END)
          / NULLIF(SUM(CASE WHEN NOT is_closed THEN 1 ELSE 0 END), 0), 2) AS overdue_backlog_pct,
    ROUND(AVG(closure_days), 2) AS mean_closure_days,
    ROUND(MEDIAN(closure_days), 2) AS median_closure_days,
    ROUND(QUANTILE_CONT(closure_days, 0.90), 2) AS p90_closure_days
FROM actionable
GROUP BY priority_level
ORDER BY
    CASE priority_level
        WHEN 'High' THEN 1
        WHEN 'Medium' THEN 2
        WHEN 'Low' THEN 3
        WHEN 'Lookahead Scheduled' THEN 4
        ELSE 5
    END;

-- name: kpi_closure_by_trade
WITH actionable AS (
    SELECT *
    FROM tasks
    WHERE is_actionable_issue
)
SELECT
    trade_clean,
    COUNT(*) AS total_issues,
    SUM(CASE WHEN is_closed THEN 1 ELSE 0 END) AS closed_issues,
    SUM(CASE WHEN NOT is_closed THEN 1 ELSE 0 END) AS open_backlog,
    SUM(CASE WHEN NOT is_closed AND is_overdue THEN 1 ELSE 0 END) AS overdue_open_backlog,
    ROUND(100.0 * SUM(CASE WHEN NOT is_closed AND is_overdue THEN 1 ELSE 0 END)
          / NULLIF(SUM(CASE WHEN NOT is_closed THEN 1 ELSE 0 END), 0), 2) AS overdue_backlog_pct,
    ROUND(AVG(closure_days), 2) AS mean_closure_days,
    ROUND(MEDIAN(closure_days), 2) AS median_closure_days,
    ROUND(QUANTILE_CONT(closure_days, 0.90), 2) AS p90_closure_days,
    ROUND(AVG(open_age_days), 2) AS mean_open_age_days
FROM actionable
GROUP BY trade_clean
ORDER BY total_issues DESC, trade_clean ASC;

-- name: kpi_monthly_backlog
WITH actionable AS (
    SELECT *
    FROM tasks
    WHERE is_actionable_issue
),
bounds AS (
    SELECT
        DATE_TRUNC('month', MIN(created_date)) AS min_month,
        DATE_TRUNC('month', MAX(GREATEST(created_date, status_changed_date))) AS max_month,
        GREATEST(
            (SELECT MAX(GREATEST(created_date, status_changed_date)) FROM forms),
            MAX(GREATEST(created_date, status_changed_date))
        ) AS snapshot_date
    FROM tasks
),
months AS (
    SELECT UNNEST(GENERATE_SERIES(min_month, max_month, INTERVAL '1 month'))::DATE AS month_start
    FROM bounds
),
opened_monthly AS (
    SELECT
        DATE_TRUNC('month', created_date)::DATE AS month_start,
        COUNT(*) AS opened_issues,
        SUM(CASE WHEN NOT is_closed AND is_overdue THEN 1 ELSE 0 END) AS cohort_still_open_overdue
    FROM actionable
    GROUP BY 1
),
closed_monthly AS (
    SELECT
        DATE_TRUNC('month', status_changed_date)::DATE AS month_start,
        COUNT(*) AS closed_issues,
        ROUND(MEDIAN(closure_days), 2) AS median_closure_days_closed_in_month
    FROM actionable
    WHERE is_closed
    GROUP BY 1
),
combined AS (
    SELECT
        m.month_start,
        COALESCE(o.opened_issues, 0) AS opened_issues,
        COALESCE(c.closed_issues, 0) AS closed_issues,
        COALESCE(o.opened_issues, 0) - COALESCE(c.closed_issues, 0) AS net_backlog_change,
        c.median_closure_days_closed_in_month,
        SUM(COALESCE(o.opened_issues, 0)) OVER (ORDER BY m.month_start) AS cumulative_opened,
        SUM(COALESCE(c.closed_issues, 0)) OVER (ORDER BY m.month_start) AS cumulative_closed
    FROM months m
    LEFT JOIN opened_monthly o USING (month_start)
    LEFT JOIN closed_monthly c USING (month_start)
),
eom_backlog AS (
    SELECT
        c.month_start,
        c.opened_issues,
        c.closed_issues,
        c.net_backlog_change,
        c.cumulative_opened,
        c.cumulative_closed,
        (c.cumulative_opened - c.cumulative_closed) AS active_open_backlog_eom,
        c.median_closure_days_closed_in_month,
        -- Reconstruct historical monthly past-target backlog from target_date vs month-end
        -- (raw OverDue is only a snapshot export flag and cannot reconstruct past months).
        (
            SELECT COUNT(*)
            FROM actionable a
            CROSS JOIN bounds b
            WHERE DATE_TRUNC('month', a.created_date)::DATE <= c.month_start
              AND (NOT a.is_closed OR DATE_TRUNC('month', a.status_changed_date)::DATE > c.month_start)
              AND a.target_date IS NOT NULL
              AND a.target_date < LEAST((c.month_start + INTERVAL '1 month')::DATE, b.snapshot_date)
        ) AS overdue_backlog_eom
    FROM combined c
)
SELECT
    month_start,
    STRFTIME(month_start, '%Y-%m') AS year_month,
    opened_issues,
    closed_issues,
    net_backlog_change,
    cumulative_opened,
    cumulative_closed,
    active_open_backlog_eom,
    overdue_backlog_eom,
    ROUND(100.0 * overdue_backlog_eom / NULLIF(active_open_backlog_eom, 0), 2) AS overdue_backlog_rate_pct,
    median_closure_days_closed_in_month
FROM eom_backlog
ORDER BY month_start;

-- name: kpi_pareto_defects
WITH defect_counts AS (
    SELECT
        defect_type_clean,
        issue_category,
        COUNT(*) AS issue_count,
        SUM(CASE WHEN NOT is_closed THEN 1 ELSE 0 END) AS open_backlog,
        ROUND(MEDIAN(closure_days), 2) AS median_closure_days
    FROM tasks
    WHERE is_actionable_issue
    GROUP BY defect_type_clean, issue_category
),
ordered AS (
    SELECT
        defect_type_clean,
        issue_category,
        issue_count,
        open_backlog,
        median_closure_days,
        SUM(issue_count) OVER () AS total_issues,
        SUM(issue_count) OVER (
            ORDER BY issue_count DESC, defect_type_clean ASC
            ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
        ) AS cumulative_count
    FROM defect_counts
)
SELECT
    ROW_NUMBER() OVER (ORDER BY issue_count DESC, defect_type_clean ASC) AS rank_order,
    defect_type_clean,
    issue_category,
    issue_count,
    open_backlog,
    median_closure_days,
    ROUND(100.0 * issue_count / NULLIF(total_issues, 0), 2) AS share_pct,
    cumulative_count,
    ROUND(100.0 * cumulative_count / NULLIF(total_issues, 0), 2) AS cumulative_pct,
    CASE
        WHEN 100.0 * (cumulative_count - issue_count) / NULLIF(total_issues, 0) < 80.0
            THEN 'Vital Few (<=80%)'
        ELSE 'Long Tail (>80%)'
    END AS pareto_band
FROM ordered
ORDER BY rank_order;

-- name: kpi_pareto_causes
WITH cause_counts AS (
    SELECT
        cause_clean,
        COUNT(*) AS issue_count,
        SUM(CASE WHEN NOT is_closed THEN 1 ELSE 0 END) AS open_backlog,
        ROUND(MEDIAN(closure_days), 2) AS median_closure_days
    FROM tasks
    WHERE is_actionable_issue
      AND cause_clean <> 'Unspecified'
    GROUP BY cause_clean
),
ordered AS (
    SELECT
        cause_clean,
        issue_count,
        open_backlog,
        median_closure_days,
        SUM(issue_count) OVER () AS total_attributed_issues,
        SUM(issue_count) OVER (
            ORDER BY issue_count DESC, cause_clean ASC
            ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
        ) AS cumulative_count
    FROM cause_counts
)
SELECT
    ROW_NUMBER() OVER (ORDER BY issue_count DESC, cause_clean ASC) AS rank_order,
    cause_clean,
    issue_count,
    open_backlog,
    median_closure_days,
    ROUND(100.0 * issue_count / NULLIF(total_attributed_issues, 0), 2) AS share_pct,
    cumulative_count,
    ROUND(100.0 * cumulative_count / NULLIF(total_attributed_issues, 0), 2) AS cumulative_pct,
    CASE
        WHEN 100.0 * (cumulative_count - issue_count) / NULLIF(total_attributed_issues, 0) < 80.0
            THEN 'Vital Few (<=80%)'
        ELSE 'Long Tail (>80%)'
    END AS pareto_band
FROM ordered
ORDER BY rank_order;

-- name: kpi_form_compliance
SELECT
    f.project_id,
    p.project_name,
    f.form_group_clean,
    COUNT(*) AS total_forms,
    SUM(CASE WHEN f.is_closed THEN 1 ELSE 0 END) AS closed_forms,
    SUM(CASE WHEN NOT f.is_closed THEN 1 ELSE 0 END) AS open_forms,
    ROUND(100.0 * SUM(CASE WHEN f.is_closed THEN 1 ELSE 0 END) / COUNT(*), 2) AS completion_rate_pct,
    ROUND(100.0 * SUM(CASE WHEN f.has_evidence THEN 1 ELSE 0 END) / COUNT(*), 2) AS evidence_compliance_pct,
    ROUND(100.0 * SUM(CASE WHEN f.has_images THEN 1 ELSE 0 END) / COUNT(*), 2) AS photo_attachment_pct,
    SUM(f.total_actions) AS total_actions_logged,
    SUM(f.open_actions) AS open_actions_logged,
    ROUND(100.0 * SUM(CASE WHEN f.total_actions > 0 THEN 1 ELSE 0 END) / COUNT(*), 2) AS forms_with_actions_pct,
    ROUND(MEDIAN(f.cycle_days), 2) AS median_form_cycle_days
FROM forms f
JOIN dim_projects p USING (project_id)
GROUP BY f.project_id, p.project_name, f.form_group_clean
ORDER BY f.project_id, total_forms DESC;

-- name: kpi_project_monthly_reconciliation
WITH form_monthly AS (
    SELECT
        project_id,
        DATE_TRUNC('month', created_date)::DATE AS month_start,
        COUNT(*) AS forms_created,
        SUM(CASE WHEN is_closed THEN 1 ELSE 0 END) AS forms_closed_by_snapshot,
        SUM(CASE WHEN has_evidence THEN 1 ELSE 0 END) AS forms_with_evidence,
        SUM(total_actions) AS form_total_actions
    FROM forms
    GROUP BY 1, 2
),
task_monthly AS (
    SELECT
        project_id,
        DATE_TRUNC('month', created_date)::DATE AS month_start,
        COUNT(*) AS tasks_created_all,
        SUM(CASE WHEN is_actionable_issue THEN 1 ELSE 0 END) AS actionable_issues_created,
        SUM(CASE WHEN is_actionable_issue AND NOT is_closed THEN 1 ELSE 0 END) AS actionable_still_open,
        SUM(CASE WHEN association = 'FormAnswer' THEN 1 ELSE 0 END) AS form_answer_tasks
    FROM tasks
    GROUP BY 1, 2
),
keys AS (
    SELECT project_id, month_start FROM form_monthly
    UNION
    SELECT project_id, month_start FROM task_monthly
)
SELECT
    k.project_id,
    p.project_name,
    k.month_start,
    STRFTIME(k.month_start, '%Y-%m') AS year_month,
    COALESCE(f.forms_created, 0) AS forms_created,
    COALESCE(f.forms_closed_by_snapshot, 0) AS forms_closed_by_snapshot,
    COALESCE(f.forms_with_evidence, 0) AS forms_with_evidence,
    COALESCE(f.form_total_actions, 0) AS form_total_actions,
    COALESCE(t.tasks_created_all, 0) AS tasks_created_all,
    COALESCE(t.actionable_issues_created, 0) AS actionable_issues_created,
    COALESCE(t.actionable_still_open, 0) AS actionable_still_open,
    COALESCE(t.form_answer_tasks, 0) AS form_answer_tasks
FROM keys k
JOIN dim_projects p USING (project_id)
LEFT JOIN form_monthly f USING (project_id, month_start)
LEFT JOIN task_monthly t USING (project_id, month_start)
ORDER BY k.project_id, k.month_start;
