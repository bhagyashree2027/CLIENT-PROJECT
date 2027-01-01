"""
TECHVOLT ELECTRONICS - FINAL SUPPLY CHAIN LEAD-TIME ANALYSIS

Input files (place in the same folder as this script):
    p45_shipments.csv
    p45_suppliers.csv
    p45_components.csv

Run:
    pip install pandas numpy matplotlib openpyxl
    python techvolt_final_analysis.py

Outputs are written to ./TechVolt_Final_Output/
The script preserves the raw CSVs and does not invent causal explanations.
Recorded delay fields are treated as reported delay indicators; they may overlap.
"""
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore", category=FutureWarning)
BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "TechVolt_Final_Output"
CHART_DIR = OUT_DIR / "charts"
OUT_DIR.mkdir(exist_ok=True)
CHART_DIR.mkdir(exist_ok=True)

SHIPMENTS_FILE = BASE_DIR / "p45_shipments.csv"
SUPPLIERS_FILE = BASE_DIR / "p45_suppliers.csv"
COMPONENTS_FILE = BASE_DIR / "p45_components.csv"

REQUIRED_SHIPMENT_COLS = [
    "shipment_id", "supplier_id", "component_id", "port", "po_date",
    "promised_lead_days", "supplier_delay_days", "port_congestion_days",
    "customs_delay_days", "actual_lead_days", "received_date", "quantity", "value_inr"
]


def load_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing input file: {path.name}\n"
            "Place all three CSV files in the same folder as this Python script."
        )
    return pd.read_csv(path)


def require_columns(df: pd.DataFrame, required: list, filename: str) -> None:
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{filename} is missing required columns: {missing}\nFound: {list(df.columns)}")


def safe_numeric(df: pd.DataFrame, columns: list) -> None:
    for col in columns:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")


def grouped_summary(df: pd.DataFrame, group_col: str, display_col: str = None) -> pd.DataFrame:
    """Summarise lead time, delivery performance and recorded delay indicators."""
    work = df.copy()
    work[group_col] = work[group_col].fillna("Unknown").astype(str)
    agg = {
        "shipment_id": "count",
        "actual_lead_days": ["mean", "median", "std", "min", "max"],
        "promised_lead_days": "mean",
        "supplier_delay_days": "mean",
        "port_congestion_days": "mean",
        "customs_delay_days": "mean",
        "late_flag": "mean",
        "data_complete_flag": "mean",
    }
    result = work.groupby(group_col, dropna=False).agg(agg)
    result.columns = [
        "shipment_count", "avg_actual_lead_days", "median_actual_lead_days",
        "std_actual_lead_days", "min_actual_lead_days", "max_actual_lead_days",
        "avg_promised_lead_days", "avg_supplier_delay_days",
        "avg_port_congestion_days", "avg_customs_delay_days",
        "late_delivery_rate", "lead_time_data_completeness"
    ]
    result = result.reset_index()
    result["late_delivery_rate_pct"] = result["late_delivery_rate"] * 100
    result["lead_time_data_completeness_pct"] = result["lead_time_data_completeness"] * 100
    result = result.drop(columns=["late_delivery_rate", "lead_time_data_completeness"])
    if display_col and display_col in work.columns:
        labels = work[[group_col, display_col]].dropna().drop_duplicates(group_col)
        result = result.merge(labels, on=group_col, how="left")
    return result.sort_values("avg_actual_lead_days", ascending=False)


def save_bar_chart(data: pd.DataFrame, category_col: str, value_col: str,
                   title: str, filename: str, top_n: int = 15,
                   xlabel: str = "Average actual lead time (days)") -> None:
    plot_data = data[[category_col, value_col]].dropna().sort_values(value_col, ascending=False).head(top_n)
    if plot_data.empty:
        return
    plot_data = plot_data.sort_values(value_col, ascending=True)
    height = max(5, 0.35 * len(plot_data))
    fig, ax = plt.subplots(figsize=(11, height))
    ax.barh(plot_data[category_col].astype(str), plot_data[value_col])
    ax.set_title(title, fontsize=13, weight="bold")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(CHART_DIR / filename, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    print("Loading TechVolt datasets...")
    shipments_raw = load_csv(SHIPMENTS_FILE)
    suppliers_raw = load_csv(SUPPLIERS_FILE)
    components_raw = load_csv(COMPONENTS_FILE)

    require_columns(shipments_raw, REQUIRED_SHIPMENT_COLS, SHIPMENTS_FILE.name)
    require_columns(suppliers_raw, ["supplier_id", "supplier_name", "country"], SUPPLIERS_FILE.name)
    require_columns(components_raw, ["component_id", "component", "component_type", "criticality"], COMPONENTS_FILE.name)

    # Preserve raw row counts and work on copies.
    shipments = shipments_raw.copy()
    suppliers = suppliers_raw.copy()
    components = components_raw.copy()
    initial_rows = len(shipments)

    # Standardise key text fields without changing the source files.
    text_cols = ["shipment_id", "supplier_id", "component_id", "port"]
    for col in text_cols:
        shipments[col] = shipments[col].astype("string").str.strip()
    suppliers["supplier_id"] = suppliers["supplier_id"].astype("string").str.strip()
    components["component_id"] = components["component_id"].astype("string").str.strip()

    # Convert dates and numeric fields.
    for col in ["po_date", "received_date"]:
        shipments[col] = pd.to_datetime(shipments[col], errors="coerce")
    numeric_cols = ["promised_lead_days", "supplier_delay_days", "port_congestion_days",
                    "customs_delay_days", "actual_lead_days", "quantity", "value_inr"]
    safe_numeric(shipments, numeric_cols)

    # Data quality checks: exact duplicate rows and repeated shipment IDs are reported.
    exact_duplicate_rows = int(shipments.duplicated().sum())
    duplicate_shipment_ids = int(shipments["shipment_id"].duplicated(keep=False).sum())
    missing_by_column = shipments.isna().sum().rename("missing_count").reset_index().rename(columns={"index": "column"})

    # Calculate PO-to-receipt elapsed calendar days as a validation cross-check.
    shipments["date_calculated_lead_days"] = (shipments["received_date"] - shipments["po_date"]).dt.days
    shipments["date_lead_vs_recorded_difference"] = (
        shipments["date_calculated_lead_days"] - shipments["actual_lead_days"]
    )
    shipments["date_order_valid"] = (
        shipments["po_date"].notna() & shipments["received_date"].notna() &
        (shipments["received_date"] >= shipments["po_date"])
    )

    # The supplied actual_lead_days field is used for the primary analysis.
    # This avoids silently replacing the provided metric with a derived one.
    shipments["late_flag"] = np.where(
        shipments["actual_lead_days"].notna() & shipments["promised_lead_days"].notna(),
        (shipments["actual_lead_days"] > shipments["promised_lead_days"]).astype(float), np.nan
    )
    shipments["delay_vs_promise_days"] = (
        shipments["actual_lead_days"] - shipments["promised_lead_days"]
    )
    shipments["data_complete_flag"] = shipments["actual_lead_days"].notna().astype(float)

    # Join master data. Validate one-to-one lookup keys before merging.
    duplicate_supplier_keys = int(suppliers["supplier_id"].duplicated().sum())
    duplicate_component_keys = int(components["component_id"].duplicated().sum())
    suppliers_lookup = suppliers.drop_duplicates("supplier_id", keep="first")
    components_lookup = components.drop_duplicates("component_id", keep="first")
    merged = shipments.merge(suppliers_lookup, on="supplier_id", how="left", validate="many_to_one")
    merged = merged.merge(components_lookup, on="component_id", how="left", validate="many_to_one")
    merged["supplier_name"] = merged["supplier_name"].fillna("Unmatched supplier")
    merged["country"] = merged["country"].fillna("Unknown")
    merged["component"] = merged["component"].fillna("Unmatched component")
    merged["component_type"] = merged["component_type"].fillna("Unknown")
    merged["criticality"] = merged["criticality"].fillna("Unknown")
    merged["port"] = merged["port"].fillna("Unknown")

    unmatched_supplier = int((merged["supplier_name"] == "Unmatched supplier").sum())
    unmatched_component = int((merged["component"] == "Unmatched component").sum())

    # Three requested views: supplier, port, and component.
    supplier_summary = grouped_summary(merged, "supplier_id", "supplier_name")
    port_summary = grouped_summary(merged, "port")
    component_summary = grouped_summary(merged, "component_id", "component")
    component_type_summary = grouped_summary(merged, "component_type")

    # Supplier country and component criticality context.
    supplier_country = merged.groupby("country", dropna=False).agg(
        shipment_count=("shipment_id", "count"),
        avg_actual_lead_days=("actual_lead_days", "mean"),
        median_actual_lead_days=("actual_lead_days", "median"),
        avg_supplier_delay_days=("supplier_delay_days", "mean"),
        late_delivery_rate_pct=("late_flag", lambda s: s.mean() * 100)
    ).reset_index().sort_values("avg_actual_lead_days", ascending=False)

    criticality_summary = merged.groupby("criticality", dropna=False).agg(
        shipment_count=("shipment_id", "count"),
        avg_actual_lead_days=("actual_lead_days", "mean"),
        median_actual_lead_days=("actual_lead_days", "median"),
        avg_delay_vs_promise_days=("delay_vs_promise_days", "mean"),
        total_shipment_value_inr=("value_inr", "sum")
    ).reset_index().sort_values("avg_actual_lead_days", ascending=False)

    # Root-cause indicators: descriptive values only, not proof of causation.
    delay_cols = ["supplier_delay_days", "port_congestion_days", "customs_delay_days"]
    delay_labels = {
        "supplier_delay_days": "Supplier delay",
        "port_congestion_days": "Port congestion",
        "customs_delay_days": "Customs delay"
    }
    root_cause_summary = pd.DataFrame([
        {
            "recorded_delay_category": delay_labels[c],
            "average_recorded_delay_days": merged[c].mean(),
            "median_recorded_delay_days": merged[c].median(),
            "shipments_with_positive_recorded_delay": int((merged[c] > 0).sum()),
            "share_of_shipments_with_positive_recorded_delay_pct": float((merged[c] > 0).mean() * 100),
            "total_recorded_delay_days": merged[c].sum()
        } for c in delay_cols
    ])

    root_by_supplier = merged.groupby(["supplier_name"], dropna=False)[delay_cols].mean().reset_index()
    root_by_port = merged.groupby(["port"], dropna=False)[delay_cols].mean().reset_index()
    root_by_component_type = merged.groupby(["component_type"], dropna=False)[delay_cols].mean().reset_index()

    # Overall KPI summary.
    valid_actual = merged["actual_lead_days"].dropna()
    valid_promise = merged["promised_lead_days"].dropna()
    date_valid = merged["date_order_valid"]
    date_diff = merged.loc[merged["date_lead_vs_recorded_difference"].notna(), "date_lead_vs_recorded_difference"]
    kpi_rows = [
        ("Shipment rows in source file", initial_rows),
        ("Rows after analysis preparation", len(merged)),
        ("Exact duplicate rows", exact_duplicate_rows),
        ("Rows with repeated shipment ID", duplicate_shipment_ids),
        ("Average actual lead time (days)", valid_actual.mean()),
        ("Median actual lead time (days)", valid_actual.median()),
        ("Average promised lead time (days)", valid_promise.mean()),
        ("Shipments later than promised (%)", merged["late_flag"].mean() * 100),
        ("Average supplier delay (days)", merged["supplier_delay_days"].mean()),
        ("Average port congestion delay (days)", merged["port_congestion_days"].mean()),
        ("Average customs delay (days)", merged["customs_delay_days"].mean()),
        ("Supplier IDs unmatched to master", unmatched_supplier),
        ("Component IDs unmatched to master", unmatched_component),
        ("Duplicate supplier master keys", duplicate_supplier_keys),
        ("Duplicate component master keys", duplicate_component_keys),
        ("Rows with valid PO-to-receipt date order (%)", date_valid.mean() * 100),
        ("Mean date-derived minus recorded lead time (days)", date_diff.mean()),
        ("First PO date", merged["po_date"].min()),
        ("Last received date", merged["received_date"].max()),
    ]
    kpi_summary = pd.DataFrame(kpi_rows, columns=["metric", "value"])

    # Monthly trend, based on PO date.
    monthly = merged.dropna(subset=["po_date"]).copy()
    monthly["po_month"] = monthly["po_date"].dt.to_period("M").astype(str)
    monthly_summary = monthly.groupby("po_month").agg(
        shipment_count=("shipment_id", "count"),
        avg_actual_lead_days=("actual_lead_days", "mean"),
        median_actual_lead_days=("actual_lead_days", "median"),
        late_delivery_rate_pct=("late_flag", lambda s: s.mean() * 100)
    ).reset_index()

    # Data-quality and validation register.
    quality_rows = [
        ("Missing values by source column", "See Missing_Values worksheet", "Review fields required for each KPI."),
        ("Exact duplicate rows", exact_duplicate_rows, "Reported; no rows automatically deleted."),
        ("Repeated shipment IDs", duplicate_shipment_ids, "Check whether shipment ID is the unique record grain."),
        ("Unmatched supplier IDs", unmatched_supplier, "Supplier master lookup did not find a matching supplier."),
        ("Unmatched component IDs", unmatched_component, "Component master lookup did not find a matching component."),
        ("Duplicate supplier master keys", duplicate_supplier_keys, "First row retained for merge; resolve duplicates with data owner."),
        ("Duplicate component master keys", duplicate_component_keys, "First row retained for merge; resolve duplicates with data owner."),
        ("Invalid / missing PO or received date", int((~merged["date_order_valid"]).sum()), "Inspect date fields; no inferred dates inserted."),
        ("Date-derived vs recorded lead-time mismatches", int((merged["date_lead_vs_recorded_difference"].abs() > 1).sum()), "Compare date-derived duration with actual_lead_days."),
    ]
    quality_register = pd.DataFrame(quality_rows, columns=["check", "result", "action_or_interpretation"])

    # Charts.
    supplier_chart = supplier_summary.copy()
    supplier_chart["supplier_label"] = supplier_chart["supplier_name"].astype(str) + " (" + supplier_chart["supplier_id"].astype(str) + ")"
    save_bar_chart(supplier_chart, "supplier_label", "avg_actual_lead_days",
                   "Average Actual Lead Time by Supplier", "01_supplier_average_lead_time.png", 18)
    save_bar_chart(port_summary, "port", "avg_actual_lead_days",
                   "Average Actual Lead Time by Port", "02_port_average_lead_time.png", 20)
    component_chart = component_summary.copy()
    component_chart["component_label"] = component_chart["component"].astype(str) + " (" + component_chart["component_id"].astype(str) + ")"
    save_bar_chart(component_chart, "component_label", "avg_actual_lead_days",
                   "Average Actual Lead Time by Component", "03_component_average_lead_time.png", 20)
    save_bar_chart(component_type_summary, "component_type", "avg_actual_lead_days",
                   "Average Actual Lead Time by Component Type", "04_component_type_lead_time.png", 20)

    # Recorded delay category chart.
    if not root_cause_summary.empty:
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.bar(root_cause_summary["recorded_delay_category"], root_cause_summary["average_recorded_delay_days"])
        ax.set_title("Average Recorded Delay by Category", weight="bold")
        ax.set_ylabel("Average recorded delay (days)")
        ax.tick_params(axis="x", rotation=15)
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        fig.savefig(CHART_DIR / "05_recorded_delay_categories.png", dpi=180, bbox_inches="tight")
        plt.close(fig)

    # Monthly trend chart.
    if not monthly_summary.empty:
        fig, ax = plt.subplots(figsize=(11, 5))
        ax.plot(monthly_summary["po_month"], monthly_summary["avg_actual_lead_days"], marker="o")
        ax.set_title("Monthly Average Actual Lead Time (by PO Month)", weight="bold")
        ax.set_xlabel("PO month")
        ax.set_ylabel("Average actual lead time (days)")
        ax.tick_params(axis="x", rotation=45)
        ax.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(CHART_DIR / "06_monthly_lead_time_trend.png", dpi=180, bbox_inches="tight")
        plt.close(fig)

    # Recommendations are generated from the measured pattern and labelled as review actions.
    recommendations = []
    if not supplier_summary.empty:
        top = supplier_summary.iloc[0]
        recommendations.append({"priority": "Review", "area": "Supplier performance",
            "observation": f"Highest supplier average lead time in the dataset: {top['supplier_name']} ({top['avg_actual_lead_days']:.1f} days; n={int(top['shipment_count'])}).",
            "recommended_action": "Review shipment-level exceptions, supplier commitments and recovery plans with this supplier before assigning a performance rating."})
    if not port_summary.empty:
        top = port_summary.iloc[0]
        recommendations.append({"priority": "Review", "area": "Port performance",
            "observation": f"Highest port average lead time in the dataset: {top['port']} ({top['avg_actual_lead_days']:.1f} days; n={int(top['shipment_count'])}).",
            "recommended_action": "Compare port congestion delay records, shipment volumes and date patterns; evaluate alternate routing only after operational and cost validation."})
    if not component_summary.empty:
        top = component_summary.iloc[0]
        recommendations.append({"priority": "Review", "area": "Component risk",
            "observation": f"Highest component average lead time in the dataset: {top['component']} ({top['avg_actual_lead_days']:.1f} days; n={int(top['shipment_count'])}).",
            "recommended_action": "Check component criticality, inventory cover and demand exposure; consider safety-stock or alternate-source review for high-criticality items."})
    if not root_cause_summary.empty:
        top = root_cause_summary.sort_values("average_recorded_delay_days", ascending=False).iloc[0]
        recommendations.append({"priority": "Validate", "area": "Recorded delay categories",
            "observation": f"Largest average recorded delay indicator: {top['recorded_delay_category']} ({top['average_recorded_delay_days']:.1f} days).",
            "recommended_action": "Validate how this field is recorded and whether delay categories overlap before using it to attribute root cause or calculate contributions."})
    recommendations.append({"priority": "Data governance", "area": "Lead-time reporting",
        "observation": "The engagement brief cites a 45-to-78-day change, while the initial project note reports a preliminary dataset average near 64.4 days.",
        "recommended_action": "Confirm the reporting period, shipment population and lead-time definition with the client before comparing the dataset result with the brief."})
    recommendations_df = pd.DataFrame(recommendations)

    assumptions = pd.DataFrame([
        ("Primary lead-time measure", "Use the supplied actual_lead_days field for the main comparisons."),
        ("Date cross-check", "PO-to-receipt calendar days are calculated separately for validation; they do not silently replace actual_lead_days."),
        ("Late shipment definition", "A shipment is labelled late when actual_lead_days is greater than promised_lead_days. This is an analytical comparison, not a client-approved SLA unless confirmed."),
        ("Root-cause interpretation", "Supplier, port congestion and customs delay fields are treated as recorded indicators. They may overlap and do not independently prove causation."),
        ("Missing / unmatched values", "Missing values are retained and reported; unmatched supplier/component IDs are labelled for review."),
        ("Data period", "The observed PO and receipt dates determine the dataset coverage. Do not assume the file represents the full two-year brief period."),
        ("Sample size", "Shipment counts are shown beside group metrics; small groups should be interpreted cautiously."),
    ], columns=["assumption", "treatment"])

    # Export all results to a single workbook.
    excel_path = OUT_DIR / "TechVolt_Final_Analysis.xlsx"
    with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
        kpi_summary.to_excel(writer, sheet_name="Overall_KPIs", index=False)
        supplier_summary.to_excel(writer, sheet_name="Supplier_Analysis", index=False)
        port_summary.to_excel(writer, sheet_name="Port_Analysis", index=False)
        component_summary.to_excel(writer, sheet_name="Component_Analysis", index=False)
        component_type_summary.to_excel(writer, sheet_name="Component_Types", index=False)
        supplier_country.to_excel(writer, sheet_name="Country_Analysis", index=False)
        criticality_summary.to_excel(writer, sheet_name="Criticality_Analysis", index=False)
        root_cause_summary.to_excel(writer, sheet_name="Delay_Categories", index=False)
        root_by_supplier.to_excel(writer, sheet_name="Delays_by_Supplier", index=False)
        root_by_port.to_excel(writer, sheet_name="Delays_by_Port", index=False)
        root_by_component_type.to_excel(writer, sheet_name="Delays_by_Component", index=False)
        monthly_summary.to_excel(writer, sheet_name="Monthly_Trend", index=False)
        quality_register.to_excel(writer, sheet_name="Data_Quality", index=False)
        missing_by_column.to_excel(writer, sheet_name="Missing_Values", index=False)
        recommendations_df.to_excel(writer, sheet_name="Recommendations", index=False)
        assumptions.to_excel(writer, sheet_name="Assumptions", index=False)
        merged.to_excel(writer, sheet_name="Prepared_Shipments", index=False)

    # Export reusable data tables as CSV as well.
    exports = {
        "supplier_analysis.csv": supplier_summary,
        "port_analysis.csv": port_summary,
        "component_analysis.csv": component_summary,
        "root_cause_categories.csv": root_cause_summary,
        "prepared_shipments.csv": merged,
        "recommendations.csv": recommendations_df,
    }
    for filename, frame in exports.items():
        frame.to_csv(OUT_DIR / filename, index=False)

    # Create a concise plain-text executive summary using calculated values only.
    summary_lines = [
        "TECHVOLT ELECTRONICS - FINAL ANALYSIS SUMMARY",
        "=" * 52,
        f"Shipment rows analysed: {len(merged):,}",
        f"Average actual lead time: {valid_actual.mean():.2f} days" if len(valid_actual) else "Average actual lead time: unavailable",
        f"Median actual lead time: {valid_actual.median():.2f} days" if len(valid_actual) else "Median actual lead time: unavailable",
        f"Late vs promised rate: {merged['late_flag'].mean() * 100:.1f}%" if merged["late_flag"].notna().any() else "Late vs promised rate: unavailable",
        f"PO date coverage: {merged['po_date'].min()} to {merged['po_date'].max()}",
        "",
        "INTERPRETATION NOTES",
        "- Group comparisons include shipment counts; interpret small groups cautiously.",
        "- Recorded delay fields are indicators and may overlap; do not add them as unique delay totals without confirmation.",
        "- The brief's 78-day figure and 45-day baseline require period/population reconciliation.",
        "- Review the Assumptions and Data_Quality worksheets before presenting results.",
        "",
        "OUTPUTS",
        f"- Excel workbook: {excel_path.name}",
        "- Charts: charts/ folder",
        "- CSV tables: supplier_analysis.csv, port_analysis.csv, component_analysis.csv, root_cause_categories.csv",
    ]
    (OUT_DIR / "Executive_Summary.txt").write_text("\n".join(summary_lines), encoding="utf-8")

    print("\nAnalysis completed successfully.")
    print(f"Output folder: {OUT_DIR}")
    print(f"Excel workbook: {excel_path}")
    print(f"Charts folder: {CHART_DIR}")
    print("Check Data_Quality and Assumptions worksheets before submitting or presenting.")


if __name__ == "__main__":
    main()
