"""Shared configuration, deterministic mappings, and file paths."""

from pathlib import Path

RANDOM_STATE = 42

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
SQL_DIR = PROJECT_ROOT / "sql"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

FORMS_CSV = RAW_DIR / "Construction_Data_PM_Forms_All_Projects.csv"
TASKS_CSV = RAW_DIR / "Construction_Data_PM_Tasks_All_Projects.csv"
DUCKDB_PATH = PROCESSED_DIR / "site_qaqc.duckdb"
KPI_SQL_PATH = SQL_DIR / "kpi_queries.sql"

EXCEL_ORIGIN = "1899-12-30"
NON_PRODUCTION_LOCATIONS = ("Training Area", "Items to Be Deleted")

PROJECT_LABELS: dict[int, str] = {
    1328: "1328 - Townsend St",
    1329: "1329 - 19-22 Kildare Street",
    1330: "1330 - Regeneron Building 19",
    1335: "1335 - Adare Manor GAB",
    1338: "1338 - Kildare Village",
    1340: "1340 - Project 1340",
    1343: "1343 - Project ABC",
    1345: "1345 - DUB062 Data Centre",
}

# Classify all 37 raw task types into record nature, engineering category, and canonical defect label.
TASK_TYPE_MAP: dict[str, tuple[str, str, str]] = {
    "Safety Notice (Amber) - General Issue": (
        "Actionable Issue",
        "EHS Safety Notice",
        "Safety Notice (Amber) - General Issue",
    ),
    "Safety Notice (Red) - Serious Issue": (
        "Actionable Issue",
        "EHS Safety Notice",
        "Safety Notice (Red) - Serious Issue",
    ),
    "Safety Notice (Green) - Good Observation": (
        "Positive Observation",
        "EHS Good Observation",
        "Safety Good Observation",
    ),
    "JPC - Quality Snag (aesthetic)": (
        "Actionable Issue",
        "Quality Snag & Defect",
        "Quality Snag (Aesthetic)",
    ),
    "Quality - Snag (aesthetic)": (
        "Actionable Issue",
        "Quality Snag & Defect",
        "Quality Snag (Aesthetic)",
    ),
    "JPC - Quality Defect (compliance)": (
        "Actionable Issue",
        "Quality Snag & Defect",
        "Quality Defect (Compliance)",
    ),
    "Quality - Defect (compliance)": (
        "Actionable Issue",
        "Quality Snag & Defect",
        "Quality Defect (Compliance)",
    ),
    "Quality - Works To Complete": (
        "Actionable Issue",
        "Quality Snag & Defect",
        "Quality Works To Complete",
    ),
    "JPC - BCAR Notification": (
        "Actionable Issue",
        "Quality Snag & Defect",
        "BC(A)R Notification (Quality)",
    ),
    "Quality - Good Observation": (
        "Positive Observation",
        "Quality Good Observation",
        "Quality Good Observation",
    ),
    "JPC - Good Quality Observation": (
        "Positive Observation",
        "Quality Good Observation",
        "Quality Good Observation",
    ),
    "Design Team - Good Quality Observation": (
        "Positive Observation",
        "Quality Good Observation",
        "Quality Good Observation",
    ),
    "Design Team - BCAR Structural": (
        "Actionable Issue",
        "Design Team & BC(A)R",
        "BC(A)R Structural",
    ),
    "BCAR - Structural": (
        "Actionable Issue",
        "Design Team & BC(A)R",
        "BC(A)R Structural",
    ),
    "Design Team - BCAR Architectural": (
        "Actionable Issue",
        "Design Team & BC(A)R",
        "BC(A)R Architectural",
    ),
    "BCAR - Architectural": (
        "Actionable Issue",
        "Design Team & BC(A)R",
        "BC(A)R Architectural",
    ),
    "Design Team - BCAR Assign Certifier": (
        "Actionable Issue",
        "Design Team & BC(A)R",
        "BC(A)R Assigned Certifier",
    ),
    "BCAR - Assign certifier": (
        "Actionable Issue",
        "Design Team & BC(A)R",
        "BC(A)R Assigned Certifier",
    ),
    "Design Team - BCAR Mechanical": (
        "Actionable Issue",
        "Design Team & BC(A)R",
        "BC(A)R Mechanical",
    ),
    "Design Team - BCAR Electrical": (
        "Actionable Issue",
        "Design Team & BC(A)R",
        "BC(A)R Electrical",
    ),
    "BCAR - Electrical": (
        "Actionable Issue",
        "Design Team & BC(A)R",
        "BC(A)R Electrical",
    ),
    "Design Team - BCAR Specialist Sub-Contractor ": (
        "Actionable Issue",
        "Design Team & BC(A)R",
        "BC(A)R Specialist Subcontractor",
    ),
    "Design Team - BCAR Specialist Sub-Contractor": (
        "Actionable Issue",
        "Design Team & BC(A)R",
        "BC(A)R Specialist Subcontractor",
    ),
    "BCAR - Specialist Sub-Contractor": (
        "Actionable Issue",
        "Design Team & BC(A)R",
        "BC(A)R Specialist Subcontractor",
    ),
    "BCAR - Fire": (
        "Actionable Issue",
        "Design Team & BC(A)R",
        "BC(A)R Fire",
    ),
    "BCAR - Notification": (
        "Actionable Issue",
        "Design Team & BC(A)R",
        "BC(A)R Notification (Design Team)",
    ),
    "Design Team - Works To Go": (
        "Actionable Issue",
        "Design Team & BC(A)R",
        "Design Team Works To Go",
    ),
    "Design Team - Snag (Non BC(A)R)": (
        "Actionable Issue",
        "Design Team & BC(A)R",
        "Design Team Snag (Non-BC(A)R)",
    ),
    "Design Team Snag": (
        "Actionable Issue",
        "Design Team & BC(A)R",
        "Design Team Snag (Non-BC(A)R)",
    ),
    "Design Team - Defect (Non BC(A)R)": (
        "Actionable Issue",
        "Design Team & BC(A)R",
        "Design Team Defect (Non-BC(A)R)",
    ),
    "JPC - Works To Go": (
        "Actionable Issue",
        "Site Works & Constraints",
        "Works To Go",
    ),
    "Program Constraint Task (Last Planner)": (
        "Actionable Issue",
        "Site Works & Constraints",
        "Last Planner Program Constraint",
    ),
    "JPC - Upcoming Work Planning": (
        "Actionable Issue",
        "Site Works & Constraints",
        "Upcoming Work Planning",
    ),
    "JPC - Progress Photo": (
        "Progress / Photo Record",
        "Site Progress Record",
        "Progress Photo",
    ),
    "SubCon - Photo Record": (
        "Progress / Photo Record",
        "Site Progress Record",
        "Photo Record",
    ),
    "Photo Record": (
        "Progress / Photo Record",
        "Site Progress Record",
        "Photo Record",
    ),
    "SubCon - Fire Stopping Record": (
        "Compliance / Delivery Record",
        "Compliance Record",
        "Fire Stopping Record",
    ),
    "JPC - Material Delivery": (
        "Compliance / Delivery Record",
        "Compliance Record",
        "Material Delivery Record",
    ),
}

PRIORITY_LEVEL_MAP: dict[str, str] = {
    "High": "High",
    "High (resolve within 48 hours)": "High",
    "Medium": "Medium",
    "Medium (resolve within 5 days)": "Medium",
    "Low": "Low",
    "Low (resolve within 2 weeks)": "Low",
    "1 Week Look Ahead": "Lookahead Scheduled",
    "2 Week Look Ahead": "Lookahead Scheduled",
    "1 Month Look Ahead": "Lookahead Scheduled",
}

FAILURE_MODE_MAP: dict[str, str] = {
    "Behavioural Failure": "Behavioural Failure",
    "System Failure": "System Failure",
    "System Failure - Deviation from RAMS / Manufacturer Instructions": "System Failure (RAMS Deviation)",
    "Best Practice": "Best Practice",
}

TRADE_SYNONYM_MAP: dict[str, str] = {
    "Concrete": "Concrete & Formwork",
    "Formwork": "Concrete & Formwork",
    "Concrete - Formwork": "Concrete & Formwork",
    "Concrete & Formwork": "Concrete & Formwork",
    "Concrete Works": "Concrete & Formwork",
    "Precast Concrete": "Precast Concrete",
    "Concrete - Precast": "Precast Concrete",
    "Precast Stairs & Landings": "Precast Concrete",
    "Groundworks": "Groundworks & Drainage",
    "Ground Works": "Groundworks & Drainage",
    "Groundworks & Drainage": "Groundworks & Drainage",
    "Drainage": "Groundworks & Drainage",
    "Process Area Drainage": "Groundworks & Drainage",
    "Internal Partitions & Ceilings": "Partitions & Ceilings",
    "Ceilings & Partitions": "Partitions & Ceilings",
    "Partitions & Ceilings": "Partitions & Ceilings",
    "Scaffolding": "Scaffolding",
    "Scaffolding Package": "Scaffolding",
    "Structural Steel": "Structural Steel",
    "Structural Steelwork": "Structural Steel",
    "Steelwork": "Structural Steel",
    "Main Contractor": "Main Contractor",
    "Main Contractor - EHS": "Main Contractor - EHS",
    "M&E Enginner": "M&E Engineer",
    "M&E Engineer": "M&E Engineer",
    "Fire Stopping": "Fire Stopping & Protection",
    "Fireseal": "Fire Stopping & Protection",
    "Fireproofing": "Fire Stopping & Protection",
    "Fire Protection Painting": "Fire Stopping & Protection",
    "Waterproofing": "Waterproofing & DPM",
    "DPM, Waterproofing": "Waterproofing & DPM",
    "Waterproofing/Radon": "Waterproofing & DPM",
    "Carpentry": "Carpentry & Joinery",
    "General Carpentry Works": "Carpentry & Joinery",
    "Joinery": "Carpentry & Joinery",
    "Labour": "Labour & Logistics",
    "JPC Labour": "Labour & Logistics",
    "BSS Labour": "Labour & Logistics",
    "Labour & Security": "Labour & Logistics",
    "Electrical": "Electrical",
    "Electrical Subcontractor": "Electrical",
    "Mechanical": "Mechanical",
    "Mechanical Engineer": "Mechanical",
}

CAUSE_TYPO_MAP: dict[str, str] = {
    "JPC - Safey - Access": "Safety - Access",
    "JPC - Safety - Environemental": "Safety - Environmental",
}
