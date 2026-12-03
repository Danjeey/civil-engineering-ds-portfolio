# Construction Site QA/QC & Snagging Analytics

Reproducible site controls, DuckDB SQL KPI modeling, Power BI-ready exports, and a weekly progress-meeting Streamlit dashboard built from real anonymized construction field-app exports across eight projects.

## Executive Summary (For Site & Project Leadership)

Across **10,254 inspection forms** and **12,424 field tasks** spanning March 2019 to September 2020 (snapshot `2020-09-16`), separating **8,174 actionable defects, snags, and safety issues** from **4,250 positive observations and photo/delivery logs** prevents zero-day good observations from masking real site bottlenecks:

- **Fast safety turnaround, slow quality/BC(A)R closeout:** While closed actionable items show an overall **7.0-day median** (**18.48-day mean**), `EHS Safety Notice` items close in **6.0 days** (median), whereas `Quality Snag & Defect` (**26.0 d median**, **104.0 d P90**) and `Design Team & BC(A)R` (**20.0 d median**, **152.0 d P90**) take 3–4× longer.
- **Overdue backlog concentrated in quality & closeout packages:** Of **1,369 open actionable tickets** (median open age **27.0 days**), **680 (49.67%)** are flagged overdue (`OverDue = True`). Overdue rates inside open backlogs reach **91.02%** for `Quality Snag & Defect` and **80.57%** for `Design Team & BC(A)R`.
- **High-risk trade bottlenecks:** Open-backlog overdue rates are highest in finishing/envelope and statutory trades—`Tiling` (67 open, **100.0%** overdue), `Punch Windows` (50 open, **98.0%** overdue, mean open age **72.42 d**), `Fire Stopping & Protection` (32 open, **90.63%** overdue), and `Unassigned` tickets (144 open, **87.5%** overdue, **151.0 d** closed P90).
- **Pareto 80/20 focus:** Four defect types represent **83.63%** of actionable volume (`Safety Notice (Amber) - General Issue` at **67.12%**, `Works To Go` at **6.19%**, `Quality Snag (Aesthetic)` at **5.46%**, and `BC(A)R Structural` at **4.87%**). Among attributed root causes, `Safety - House Keeping` (**24.45%**), `Safety - Access` (**18.82%**), and `Quality - Workmanship` (**8.27%**, 251 open, 29.0 d median) account for **51.54%** of issues.
- **Inspection form compliance gaps:** Overall form closure is **73.5%** (**74.2%** with photo/comment/document evidence), but `Quality` forms sit at **55.2%** completion (`n = 4,481`)—driven down by `1335 - Adare Manor GAB` (**16.49%** Quality closure)—while `Subcontractor` forms (`n = 466`) close at **79.4%** with only **3.0%** attached evidence.

### Actionable Site Management Recommendations
1. **Enforce trade assignment & target dates at ticket creation:** Eliminate the **899 `Unassigned` actionable issues** (`144` open, `87.5%` overdue) and `79.3%` missing `Target` dates in the field-app workflow so accountability starts at logging.
2. **Institute weekly closeout-trade escalation for finishing & fire-stopping packages:** Focus Resident Engineer walkdowns on `Quality Snag & Defect`, `Punch Windows`, `Tiling`, and `Fire Stopping & Protection` before handover milestones rather than letting defects accumulate past target.
3. **Require photographic evidence before Subcontractor form sign-off:** Configure mandatory photo/document validation on Subcontractor checklists (`3.0%` current evidence attachment rate) and audit `1335 - Adare Manor GAB` and `1338 - Kildare Village` open Quality ITP checklists.
4. **Target housekeeping & safe-access blitzes:** Addressing the top two attributed root causes (`Safety - House Keeping` and `Safety - Access`) targets **43.27%** of all cause-attributed field issues.

---

## Core KPIs & Visuals

### 1. Pareto (80/20) Breakdown of Recurring Defects
![Pareto breakdown of site defects](reports/figures/pareto_defects.png)

### 2. Snag Closure Time by Issue Category (Closed Actionable Issues)
![Closure time distribution by category](reports/figures/closure_time_by_category.png)

| Issue Category | Total | Closed | Open Backlog | Overdue Open (%) | Median Closure (d) | Mean Closure (d) | P90 Closure (d) |
|---|---:|---:|---:|---:|---:|---:|---:|
| EHS Safety Notice | 5,541 | 4,954 | 587 | 0.00% | 6.0 | 9.95 | 22.0 |
| Design Team & BC(A)R | 1,090 | 879 | 211 | 80.57% | 20.0 | 50.00 | 152.0 |
| Quality Snag & Defect | 796 | 462 | 334 | 91.02% | 26.0 | 37.15 | 104.0 |
| Site Works & Constraints | 747 | 510 | 237 | 86.92% | 20.0 | 30.06 | 73.2 |

### 3. Monthly Backlog Burn-Up & Overdue Rate
![Monthly snag backlog burn-up](reports/figures/monthly_backlog_burnup.png)

From December 2019 (`356` EOM open backlog) to September 2020 (`1,369` EOM open backlog), monthly issue inflow surged past `1,100` tickets/month in June–August 2020 (`1,137`, `1,142`, and `1,123` opened), outpacing monthly closures and leaving `732` active open items (**53.47%**) past their target date by `2020-09-16`.

### 4. Inspection Form Completion & Evidence Compliance
![Form completion and evidence compliance](reports/figures/form_compliance_summary.png)

| Form Group | Total Forms | Closed Forms | Completion Rate | Evidence Attached |
|---|---:|---:|---:|---:|
| Site Management | 3,019 | 2,742 | 90.8% | 75.3% |
| Safety | 2,143 | 1,865 | 87.0% | 63.6% |
| Subcontractor | 466 | 370 | 79.4% | 3.0% |
| Design Team | 145 | 88 | 60.7% | 82.1% |
| Quality | 4,481 | 2,472 | 55.2% | 85.6% |

---

## Technical Architecture & Data Governance

### Data Source & Cleaning Decisions
- **Dataset:** Kaggle *Construction/Project Management Report Examples* (`claytonmiller/construction-and-project-management-example-data`, CC BY-NC-SA 4.0), stored unmodified in `data/raw/`.
- **Composite primary keys:** Raw `Ref` repeats across cloned/shared projects (`1343`/`1345` share 396 Form refs; `1329`/`1330` share 306 Task refs). Both DuckDB tables enforce `(project_id, ref)` as a 100% unique key and flag `is_ref_shared_across_projects` and `is_non_production_area` (`Training Area`, `Items to Be Deleted`) without silently dropping rows.
- **Timestamp & Excel serial parsing:** `Created` and `Status Changed` parse strictly as `DD/MM/YYYY` (0 parse failures, 0 rows with `Status Changed < Created`). `Tasks.Target` (`79.3%` null, 2,568 populated) stores Excel serial dates (`43590–44106`), converted using `origin="1899-12-30"`.
- **Open vs. closed separation (zero backlog leakage):** `closure_days` is computed **only** for `Report Status == "Closed"` tasks; `open_age_days` measures open backlog age against the dataset snapshot (`2020-09-16`). Historical monthly `overdue_backlog_eom` is reconstructed from `target_date < LEAST(month_end, snapshot_date)` rather than leaking the static export `OverDue` flag backward in time.
- **Overloaded & messy categoricals:** `Tasks.Priority` (`81.0%` null) mixes urgency (`High`/`Medium`/`Low`) with safety failure modes (`Behavioural Failure`/`System Failure`), which `src/etl.py` splits into `priority_level` and `failure_mode`. `To Package` (`105` raw strings) and `Cause` (`47` raw strings) preserve raw columns alongside whitespace/typo/synonym-normalized `trade_clean` and `cause_clean`.
- **Forms ↔ Tasks relationship:** Raw `Tasks` has no `form_ref` foreign key column (`FormAnswer` tasks reconcile to `Forms.Total Actions` at the project/month and inspector-stem grain), so cross-table SQL joins aggregate at `(project_id, month_start)` (`kpi_project_monthly_reconciliation`) to prevent cartesian row inflation.

### Repository Layout & Power BI Exports
```text
construction-qa-analytics/
├── app/streamlit_app.py        # Multi-filter Site Controls dashboard
├── data/
│   ├── raw/                    # Immutable Kaggle Forms & Tasks CSVs
│   └── processed/              # site_qaqc.duckdb + Power BI-ready star/KPI CSVs
├── reports/
│   ├── data_audit.json         # Machine-readable reconciliation & audit metrics
│   └── figures/                # 4 publication-grade 300 DPI PNG charts
├── sql/kpi_queries.sql         # Named DuckDB KPI queries & views
├── src/
│   ├── config.py               # Paths, project labels, and deterministic maps
│   ├── etl.py                  # Cleaning, DuckDB materialization, KPI exports
│   └── plots.py                # 300 DPI chart generator
└── tests/test_etl_and_sql.py   # Data-integrity, SQL reconciliation & AppTest suite
```

All cleaned fact tables (`fact_forms.csv`, `fact_tasks.csv`, `dim_projects.csv`) and SQL KPI tables (`kpi_closure_by_category.csv`, `kpi_closure_by_priority.csv`, `kpi_closure_by_trade.csv`, `kpi_monthly_backlog.csv`, `kpi_pareto_defects.csv`, `kpi_pareto_causes.csv`, `kpi_form_compliance.csv`, `kpi_project_monthly_reconciliation.csv`) export cleanly to `data/processed/` for direct Power BI import.

---

## Run Locally & Verify

Use Python 3.12 from `construction-qa-analytics/`:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m src.etl
ruff check src tests app
pytest -q
streamlit run app/streamlit_app.py
```

## Scope & Limitations
- The anonymized field-app exports represent eight projects without project budget, crew size, or contract-value denominators, so raw ticket counts cannot be normalized by labor hours or square metres.
- `Tasks.Priority` (`81.0%` missing) and `Tasks.Target` (`79.3%` missing) are sparsely populated; priority-sliced closure times and target-based overdue metrics apply only to tagged subsets (`EHS Safety Notice` items rarely carry `Target` dates, yielding `0` `OverDue=True` flags despite a 6-day closure median).
- Because `Tasks` lacks a direct `form_ref` foreign key, form-to-task linkage is analyzed at `(project_id, month_start)` rather than individual checklist-to-snag traceability.
