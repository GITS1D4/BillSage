"""BillSage — AI Electricity Bill Auditor (Telangana Domestic Tariff).

Single-app Streamlit interface combining:
1. Audit New Bill (PyMuPDF local digital PDF extraction → Gemini 2.5 Flash Vision fallback / Demo & Manual entry + deterministic TGERC LT-I audit checks)
2. Consumption History (SQLite-backed Pandas table + Streamlit line charts)
3. AI Explanation & Complaint Draft (deterministic-before-LLM explanation, copy-paste grievance email, and structured TGERC/TGSPDCL Evidence Checklist)
"""

from __future__ import annotations

import json
from typing import Any

import pandas as pd
import streamlit as st

from db import delete_bill, get_all_bills, get_prior_bills, init_db, insert_bill
from extractor import (
    GEMINI_MODEL,
    build_llm_audit_payload,
    extract_bill_from_file,
    generate_explanation_and_complaint,
    get_demo_bill,
    has_api_key,
    normalize_bill_data,
)
from tariff_rules import (
    ELECTRICITY_DUTY_RATE_PER_UNIT,
    TELANGANA_DOMESTIC_SLABS,
    TGERC_CUSTOMER_CHARGES,
    audit_bill,
)

st.set_page_config(
    page_title="BillSage — AI Electricity Bill Auditor",
    page_icon="⚡",
    layout="wide",
)

# Initialize SQLite database and auto-seed 3 sample bills if empty.
init_db()


def _init_session_state() -> None:
    st.session_state.setdefault("active_bill", None)
    st.session_state.setdefault("extraction_notice", "")
    st.session_state.setdefault("form_version", 0)
    st.session_state.setdefault("narrative_cache", {})


def _set_active_bill(bill_data: dict[str, Any], notice: str = "") -> None:
    st.session_state["active_bill"] = normalize_bill_data(bill_data)
    st.session_state["extraction_notice"] = notice
    st.session_state["form_version"] += 1


def _render_sidebar() -> None:
    with st.sidebar:
        st.title("⚡ BillSage")
        st.caption("Telangana Domestic Electricity Bill Auditor (TGERC)")
        st.divider()

        if has_api_key():
            st.success(f"Gemini API connected (`{GEMINI_MODEL}`)")
        else:
            st.warning(
                "No `GEMINI_API_KEY` found in `.env`.\n\n"
                "Digital PDFs still parse locally via **PyMuPDF (`fitz`)**, with "
                "**Demo / Manual Entry** and offline explanation fallback."
            )

        st.markdown("### Architecture")
        st.markdown(
            "**Deterministic-Before-LLM:**\n"
            "1. Extract bill fields (PyMuPDF for digital PDFs → Gemini Vision fallback or Manual)\n"
            "2. Verify meter math, TGERC LT-I category slabs, customer charge, ED & spikes in pure Python\n"
            "3. Send *only* verified numbers & flags to Gemini for explanation & grievance drafting"
        )

        with st.expander("TGERC LT-I Domestic Tariff Reference", expanded=False):
            slab_df = pd.DataFrame(
                [
                    {
                        "Category": s["category"],
                        "Slab": s["label"],
                        "Rate (Rs./unit)": f"Rs. {s['rate_per_unit']:.2f}",
                    }
                    for s in TELANGANA_DOMESTIC_SLABS
                ]
            )
            st.dataframe(slab_df, hide_index=True, use_container_width=True)

            st.caption("Monthly Customer Charges (TGERC LT-I)")
            cust_df = pd.DataFrame(
                [
                    {
                        "Consumption": c["label"],
                        "Customer Charge": f"Rs. {c['charge_inr']:.2f}",
                    }
                    for c in TGERC_CUSTOMER_CHARGES
                ]
            )
            st.dataframe(cust_df, hide_index=True, use_container_width=True)
            st.caption(
                f"Electricity Duty: Rs. {ELECTRICITY_DUTY_RATE_PER_UNIT:.2f}/unit · "
                "Tolerance: Rs. 2.00 (TGSPDCL / TGNPDCL)."
            )


def _render_audit_results(
    bill_data: dict[str, Any],
    audit_result: dict[str, Any],
) -> None:
    st.subheader("Extracted Bill Fields")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric(
        "Billing Month",
        bill_data["billing_month"],
        delta=f"TGERC {audit_result['tariff_category']}",
        delta_color="off",
    )
    c2.metric(
        "Meter Readings",
        f"{bill_data['prev_reading']:g} → {bill_data['curr_reading']:g}",
        delta=f"Diff: {audit_result['expected_units']:g} kWh",
        delta_color="off",
    )
    c3.metric("Billed Units", f"{bill_data['units']:g} kWh")
    c4.metric(
        "Energy Charge",
        f"Rs. {bill_data['energy_charge']:,.2f}",
        delta=f"Expected: Rs. {audit_result['expected_energy_charge']:,.2f}",
        delta_color="off",
    )
    c5.metric(
        "Total Payable",
        f"Rs. {bill_data['total_amount']:,.2f}",
        delta=(
            f"Fixed Rs. {bill_data['fixed_charge']:g} · "
            f"Cust Rs. {audit_result['customer_charge']:g} · "
            f"ED Rs. {audit_result['electricity_duty']:.2f}"
        ),
        delta_color="off",
    )

    st.subheader("Deterministic Audit Checks")
    if audit_result["status"] == "PASS":
        st.success(
            "All deterministic checks passed — no tariff or meter discrepancies detected."
        )
    else:
        st.error(
            f"Audit flagged {len(audit_result['flags'])} discrepancy(ies). "
            "Review details below or switch to Tab 3 to generate an explanation & complaint email."
        )

    for check in audit_result["checks"]:
        label = (
            f"**{check['name']}** — {check['message']}  \n"
            f"`Expected:` {check['expected']} | `Actual:` {check['actual']}"
        )
        if check["passed"]:
            st.success(f"PASS · {label}")
        else:
            st.error(f"FLAG · {label}")

    with st.expander(
        f"TGERC {audit_result['tariff_category']} Slab & Statutory Charge Breakdown",
        expanded=False,
    ):
        breakdown_df = pd.DataFrame(audit_result["slab_breakdown"])
        breakdown_df.columns = [
            "TGERC Category",
            "Tariff Slab",
            "Units in Slab (kWh)",
            "Rate (Rs./unit)",
            "Charge (Rs.)",
        ]
        st.dataframe(breakdown_df, hide_index=True, use_container_width=True)
        st.caption(
            f"Expected Energy Charge: Rs. {audit_result['expected_energy_charge']:,.2f} | "
            f"Fixed Charge: Rs. {bill_data['fixed_charge']:,.2f} | "
            f"Customer Charge: Rs. {audit_result['customer_charge']:,.2f} | "
            f"Electricity Duty (Rs. {ELECTRICITY_DUTY_RATE_PER_UNIT:.2f}/unit): "
            f"Rs. {audit_result['electricity_duty']:,.2f}"
        )


def _render_tab_audit() -> None:
    st.header("Audit New Bill")
    st.write(
        "Upload a Telangana domestic electricity bill (digital PDFs are parsed locally "
        "via PyMuPDF first, with Gemini Vision fallback for scanned bills/images), load "
        "the built-in demo bill, or enter values manually to run deterministic TGERC checks."
    )

    upload_col, action_col = st.columns([2, 1])

    with upload_col:
        uploaded_file = st.file_uploader(
            "Upload Electricity Bill (PDF, PNG, JPG)",
            type=["pdf", "png", "jpg", "jpeg"],
            help=(
                "Digital PDFs are parsed locally with PyMuPDF (fitz) first. "
                "Scanned PDFs and images use Gemini 2.5 Flash Vision when GEMINI_API_KEY is set."
            ),
        )

    with action_col:
        st.write("")
        st.write("")
        btn_col1, btn_col2 = st.columns(2)
        with btn_col1:
            if st.button("Load Demo Bill", type="primary", use_container_width=True):
                _set_active_bill(
                    get_demo_bill(),
                    "Loaded realistic Telangana domestic demo bill (April 2026, TGERC LT-I(B)(ii)) "
                    "with intentional meter, slab, and spike discrepancies.",
                )
                st.rerun()
        with btn_col2:
            if st.button("Manual Entry", use_container_width=True):
                _set_active_bill(
                    {
                        "billing_month": "2026-04",
                        "prev_reading": 4650.0,
                        "curr_reading": 4830.0,
                        "units": 180.0,
                        "energy_charge": 724.00,
                        "fixed_charge": 50.00,
                        "total_amount": 874.80,
                    },
                    "Manual entry template ready (TGERC LT-I(B)(i) clean sample) — "
                    "adjust any field below and click 'Apply & Re-Audit'.",
                )
                st.rerun()

    if uploaded_file is not None:
        is_pdf = uploaded_file.name.lower().endswith(".pdf")
        if is_pdf:
            extract_label = (
                f"Extract PDF Fields (PyMuPDF Local → {GEMINI_MODEL} Fallback)"
                if has_api_key()
                else "Extract PDF Fields (PyMuPDF Local → Sample Fallback)"
            )
        else:
            extract_label = (
                f"Extract Image Fields with {GEMINI_MODEL} Vision"
                if has_api_key()
                else "Extract Image Fields (No API Key → Load Sample Fallback)"
            )

        if st.button(extract_label, type="secondary"):
            with st.spinner("Extracting bill fields..."):
                try:
                    extracted, notice = extract_bill_from_file(
                        file_bytes=uploaded_file.getvalue(),
                        filename=uploaded_file.name,
                        mime_type=uploaded_file.type or None,
                    )
                    _set_active_bill(extracted, notice)
                    st.rerun()
                except Exception as exc:
                    st.error(
                        f"Extraction failed: {exc}. You can still click 'Load Demo Bill' "
                        "or 'Manual Entry' to audit a bill immediately."
                    )

    if st.session_state["extraction_notice"]:
        st.info(st.session_state["extraction_notice"])

    active_bill = st.session_state["active_bill"]
    if active_bill is None:
        st.caption(
            "Tip: Click **Load Demo Bill** above to immediately test the full deterministic audit pipeline."
        )
        return

    version = st.session_state["form_version"]
    with st.expander("Review or Edit Extracted Bill Fields", expanded=not has_api_key()):
        with st.form("bill_editor_form"):
            f1, f2, f3, f4 = st.columns(4)
            billing_month = f1.text_input(
                "Billing Month (YYYY-MM)",
                value=str(active_bill["billing_month"]),
                key=f"billing_month_{version}",
            )
            prev_reading = f2.number_input(
                "Previous Reading (kWh)",
                min_value=0.0,
                value=float(active_bill["prev_reading"]),
                step=1.0,
                key=f"prev_reading_{version}",
            )
            curr_reading = f3.number_input(
                "Current Reading (kWh)",
                min_value=0.0,
                value=float(active_bill["curr_reading"]),
                step=1.0,
                key=f"curr_reading_{version}",
            )
            units = f4.number_input(
                "Billed Units (kWh)",
                min_value=0.0,
                value=float(active_bill["units"]),
                step=1.0,
                key=f"units_{version}",
            )

            g1, g2, g3 = st.columns(3)
            energy_charge = g1.number_input(
                "Billed Energy Charge (Rs.)",
                min_value=0.0,
                value=float(active_bill["energy_charge"]),
                step=1.0,
                format="%.2f",
                key=f"energy_charge_{version}",
            )
            fixed_charge = g2.number_input(
                "Fixed Charge (Rs.)",
                min_value=0.0,
                value=float(active_bill["fixed_charge"]),
                step=1.0,
                format="%.2f",
                key=f"fixed_charge_{version}",
            )
            total_amount = g3.number_input(
                "Total Bill Amount (Rs.)",
                min_value=0.0,
                value=float(active_bill["total_amount"]),
                step=1.0,
                format="%.2f",
                key=f"total_amount_{version}",
            )

            submitted = st.form_submit_button("Apply & Re-Audit", use_container_width=True)
            if submitted:
                _set_active_bill(
                    {
                        "billing_month": billing_month,
                        "prev_reading": prev_reading,
                        "curr_reading": curr_reading,
                        "units": units,
                        "energy_charge": energy_charge,
                        "fixed_charge": fixed_charge,
                        "total_amount": total_amount,
                    },
                    "Updated bill fields and re-ran deterministic TGERC tariff checks.",
                )
                st.rerun()

    prior_bills = get_prior_bills(before_month=active_bill["billing_month"])
    audit_result = audit_bill(active_bill, prior_bills=prior_bills)

    _render_audit_results(active_bill, audit_result)

    st.divider()
    save_col, _ = st.columns([1, 2])
    with save_col:
        if st.button("Save Audited Bill to SQLite", type="primary", use_container_width=True):
            row_id = insert_bill(active_bill, audit_result["flags"])
            st.success(
                f"Saved bill for **{active_bill['billing_month']}** to `bills.db` (Record ID #{row_id}). "
                "Open the **Consumption History** tab to see updated trends."
            )


def _render_tab_history() -> None:
    st.header("Consumption History")
    bills = get_all_bills()

    if not bills:
        st.info("No bills stored yet. Audit and save a bill in Tab 1.")
        return

    df = pd.DataFrame(bills)
    df["flag_count"] = df["flags"].apply(len)
    df["status"] = df["flag_count"].apply(
        lambda count: "PASS" if count == 0 else f"FLAGGED ({count})"
    )
    df["flag_types"] = df["flags"].apply(
        lambda flags: ", ".join(f["type"] for f in flags) if flags else "None"
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Bills Stored", len(df))
    k2.metric("Avg Monthly Units", f"{df['units'].mean():.1f} kWh")
    k3.metric("Latest Total Bill", f"Rs. {df.iloc[-1]['total_amount']:,.2f}")
    k4.metric("Flagged Bills", int((df["flag_count"] > 0).sum()))

    st.subheader("Monthly Consumption & Billing Trends")
    chart_df = (
        df.groupby("billing_month", as_index=False)[["units", "total_amount"]]
        .mean()
        .sort_values("billing_month")
        .set_index("billing_month")
    )

    ch1, ch2 = st.columns(2)
    with ch1:
        st.caption("Units Consumed (kWh) by Billing Month")
        st.line_chart(
            chart_df[["units"]].rename(columns={"units": "Units (kWh)"}),
            use_container_width=True,
        )
    with ch2:
        st.caption("Total Bill Amount (Rs.) by Billing Month")
        st.line_chart(
            chart_df[["total_amount"]].rename(
                columns={"total_amount": "Total Amount (Rs.)"}
            ),
            use_container_width=True,
        )

    st.subheader("Stored Bill Records (SQLite)")
    display_df = df[
        [
            "id",
            "billing_month",
            "prev_reading",
            "curr_reading",
            "units",
            "energy_charge",
            "fixed_charge",
            "total_amount",
            "status",
            "flag_types",
            "created_at",
        ]
    ].rename(
        columns={
            "id": "ID",
            "billing_month": "Month",
            "prev_reading": "Prev Reading",
            "curr_reading": "Curr Reading",
            "units": "Units (kWh)",
            "energy_charge": "Energy Charge (Rs.)",
            "fixed_charge": "Fixed Charge (Rs.)",
            "total_amount": "Total (Rs.)",
            "status": "Audit Status",
            "flag_types": "Flags",
            "created_at": "Saved At",
        }
    )
    st.dataframe(display_df, hide_index=True, use_container_width=True)

    with st.expander("Manage Records", expanded=False):
        record_options = {
            f"ID #{row['id']} — {row['billing_month']} ({row['units']:g} kWh, Rs. {row['total_amount']:,.2f})": row[
                "id"
            ]
            for row in bills
        }
        selected_label = st.selectbox(
            "Select a record to delete",
            options=list(record_options.keys()),
        )
        if st.button("Delete Selected Record"):
            deleted = delete_bill(record_options[selected_label])
            if deleted:
                st.success(f"Deleted {selected_label}.")
                st.rerun()


def _render_evidence_checklist(
    bill_data: dict[str, Any],
    audit_result: dict[str, Any],
    cache_key: str,
) -> None:
    """Render structured Evidence Checklist & TGERC/TGSPDCL portal submission steps."""
    st.subheader("Evidence Checklist")
    st.caption(
        f"Prepare these attachments before submitting your {bill_data['billing_month']} "
        f"(TGERC {audit_result['tariff_category']}) billing dispute:"
    )

    items = [
        (
            "meter_photo",
            f"Timestamped Meter Photo (showing reading near {bill_data['curr_reading']:g} kWh & meter serial no.)",
        ),
        (
            "prev_bill",
            f"Previous Paid Bill & Receipt (showing closing reading {bill_data['prev_reading']:g} kWh)",
        ),
        (
            "usc_number",
            "Unique Service Connection (USC) Number, consumer name, registered mobile & address",
        ),
        (
            "disputed_bill",
            f"Disputed {bill_data['billing_month']} Bill Copy + BillSage TGERC slab calculation summary",
        ),
    ]

    checked_count = 0
    for item_id, label in items:
        if st.checkbox(label, key=f"evidence_{item_id}_{cache_key}"):
            checked_count += 1

    st.progress(checked_count / len(items), text=f"{checked_count}/{len(items)} evidence items ready")

    with st.container(border=True):
        st.markdown("**TGERC / TGSPDCL Grievance Filing Steps**")
        st.markdown(
            "1. **TGSPDCL / TGNPDCL Portal:** Open `tgsouthernpower.org` (or `tgnpdcl.com`) "
            "→ *Consumer Services / Register Complaint* → choose **Billing Dispute**, enter "
            "your **USC Number**, paste the email text, and upload the evidence files above.\n"
            "2. **Toll-Free Helpline / Local ADE:** Call **1912** or email/visit your local "
            "Electricity Revenue Office (ERO) / Assistant Divisional Engineer (ADE) and collect "
            "your **Complaint Docket Number**.\n"
            "3. **TGERC CGRF Escalation:** If unresolved within 15 days, submit your docket "
            "number and evidence bundle to the **Consumer Grievance Redressal Forum (CGRF)** "
            "under TGERC regulations (and Vidyut Ombudsman if further appeal is needed)."
        )


def _render_tab_ai_explanation() -> None:
    st.header("AI Explanation & Complaint Draft")
    st.write(
        "Gemini receives **only** the extracted numbers and deterministic TGERC discrepancy "
        "flags computed in Python — never performing tariff math itself — to produce a "
        "plain-English explanation and a copy-paste TGSPDCL / TGNPDCL grievance email."
    )

    options: dict[str, tuple[dict[str, Any], dict[str, Any], str]] = {}

    if st.session_state["active_bill"] is not None:
        active_bill = st.session_state["active_bill"]
        prior = get_prior_bills(before_month=active_bill["billing_month"])
        active_audit = audit_bill(active_bill, prior_bills=prior)
        active_key = f"active::{active_bill['billing_month']}::{active_bill['total_amount']}::{len(active_audit['flags'])}"
        options[
            f"Current Audit in Tab 1 — {active_bill['billing_month']} "
            f"({active_bill['units']:g} kWh, {active_audit['tariff_category']}, {active_audit['status']})"
        ] = (active_bill, active_audit, active_key)

    saved_bills = get_all_bills()
    for saved in reversed(saved_bills):
        prior = get_prior_bills(
            before_month=saved["billing_month"], exclude_id=saved["id"]
        )
        saved_audit = audit_bill(saved, prior_bills=prior)
        saved_key = f"db::{saved['id']}::{len(saved_audit['flags'])}"
        options[
            f"Saved Record #{saved['id']} — {saved['billing_month']} "
            f"({saved['units']:g} kWh, Rs. {saved['total_amount']:,.2f}, {saved_audit['tariff_category']}, {saved_audit['status']})"
        ] = (saved, saved_audit, saved_key)

    if not options:
        st.info("Load a bill in Tab 1 or seed the database to generate an explanation.")
        return

    selected_label = st.selectbox("Select Bill to Explain", options=list(options.keys()))
    selected_bill, selected_audit, cache_key = options[selected_label]

    payload = build_llm_audit_payload(selected_bill, selected_audit)
    with st.expander(
        "Inspect Exact JSON Payload Sent to Gemini (Deterministic-Before-LLM)",
        expanded=False,
    ):
        st.code(json.dumps(payload, indent=2), language="json")

    gen_btn_label = (
        f"Generate Explanation & Complaint Draft ({GEMINI_MODEL})"
        if has_api_key()
        else "Generate Explanation & Complaint Draft (Offline Template Fallback)"
    )

    if st.button(gen_btn_label, type="primary"):
        with st.spinner("Generating plain-English explanation and grievance draft..."):
            try:
                narrative, source_note = generate_explanation_and_complaint(
                    selected_bill, selected_audit
                )
                st.session_state["narrative_cache"][cache_key] = {
                    "narrative": narrative,
                    "source_note": source_note,
                }
            except Exception as exc:
                st.error(f"Gemini generation failed: {exc}")

    cached = st.session_state["narrative_cache"].get(cache_key)
    if cached:
        st.caption(cached["source_note"])
        narrative = cached["narrative"]

        st.subheader("Plain-English Audit Explanation")
        st.markdown(narrative["explanation"])

    email_col, checklist_col = st.columns([3, 2], gap="large")
    with email_col:
        st.subheader("Copy-Paste Grievance Email Draft")
        if cached:
            st.code(cached["narrative"]["complaint_email"], language=None)
            st.download_button(
                label="Download Grievance Email (.txt)",
                data=cached["narrative"]["complaint_email"],
                file_name=f"billsage_grievance_{selected_bill['billing_month']}.txt",
                mime="text/plain",
            )
        else:
            st.info(
                "Click **Generate Explanation & Complaint Draft** above to produce your "
                "customized TGSPDCL / TGNPDCL grievance email draft here."
            )

    with checklist_col:
        _render_evidence_checklist(selected_bill, selected_audit, cache_key)


def main() -> None:
    _init_session_state()
    _render_sidebar()

    st.title("⚡ BillSage — AI Electricity Bill Auditor")
    st.caption(
        "Telangana Domestic Tariff (TGSPDCL / TGNPDCL · TGERC LT-I) · "
        "Deterministic Math First, LLM Communication Second"
    )

    tab_audit, tab_history, tab_ai = st.tabs(
        [
            "1. Audit New Bill",
            "2. Consumption History",
            "3. AI Explanation & Complaint Draft",
        ]
    )

    with tab_audit:
        _render_tab_audit()

    with tab_history:
        _render_tab_history()

    with tab_ai:
        _render_tab_ai_explanation()


if __name__ == "__main__":
    main()
