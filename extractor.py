"""Bill extraction (PyMuPDF primary for digital PDFs + Gemini Vision fallback)
and deterministic-before-LLM explanation/complaint generator.

Extraction priority for uploaded files:
  1. Digital PDF → local PyMuPDF (`fitz`) text extraction + structured regex parser
  2. Gemini 2.5 Flash (`google-genai`) using extracted PDF text or Vision API bytes
  3. Demo bill / manual-entry fallback when no GEMINI_API_KEY is configured
"""

from __future__ import annotations

import json
import mimetypes
import os
import re
from typing import Any

from dotenv import load_dotenv
from pydantic import BaseModel, Field

load_dotenv()

GEMINI_MODEL = "gemini-2.5-flash"

# Realistic Telangana domestic sample bill (April 2026, TGERC LT-I(B)(ii))
# designed to showcase all three deterministic checks:
#   1) Meter mismatch: 4910 - 4650 = 260 actual units, but billed 285 units
#   2) Energy charge overcharge: TGERC LT-I(B)(ii) expected Rs. 1,674.50
#      (200*5.10 + 85*7.70) vs Rs. 1,850.00 billed (+Rs. 175.50 overcharge)
#   3) Consumption spike: 285 units vs prior 3-month avg of 176.67 units (+61.3%)
# Total reconciles with billed energy (1850) + fixed (50) + customer charge (100)
# + electricity duty (285 * 0.06 = 17.10) = Rs. 2,017.10.
DEMO_BILL: dict[str, Any] = {
    "billing_month": "2026-04",
    "prev_reading": 4650.0,
    "curr_reading": 4910.0,
    "units": 285.0,
    "energy_charge": 1850.00,
    "fixed_charge": 50.00,
    "total_amount": 2017.10,
}

_MONTH_NAME_MAP: dict[str, str] = {
    "jan": "01",
    "january": "01",
    "feb": "02",
    "february": "02",
    "mar": "03",
    "march": "03",
    "apr": "04",
    "april": "04",
    "may": "05",
    "jun": "06",
    "june": "06",
    "jul": "07",
    "july": "07",
    "aug": "08",
    "august": "08",
    "sep": "09",
    "sept": "09",
    "september": "09",
    "oct": "10",
    "october": "10",
    "nov": "11",
    "november": "11",
    "dec": "12",
    "december": "12",
}


class ExtractedBillSchema(BaseModel):
    """Structured schema enforced for Gemini bill extraction."""

    billing_month: str = Field(
        description="Billing month in YYYY-MM format (e.g., 2026-04)."
    )
    prev_reading: float = Field(description="Previous meter reading in kWh.")
    curr_reading: float = Field(description="Current meter reading in kWh.")
    units: float = Field(description="Total billed units consumed in kWh.")
    energy_charge: float = Field(description="Billed energy charge in INR.")
    fixed_charge: float = Field(
        description="Fixed / demand charge in INR (0 if not listed)."
    )
    total_amount: float = Field(description="Total payable bill amount in INR.")


class AuditNarrativeSchema(BaseModel):
    """Structured schema for Gemini plain-English explanation and email draft."""

    explanation: str = Field(
        description="Clear, plain-English explanation of the audit findings for the consumer."
    )
    complaint_email: str = Field(
        description="Ready-to-send formal grievance email addressed to TGSPDCL / TGNPDCL."
    )


def get_api_key() -> str:
    """Return GEMINI_API_KEY from environment (empty string if unset or placeholder)."""
    load_dotenv(override=False)
    key = os.getenv("GEMINI_API_KEY", "").strip()
    if not key or key.lower() in {"your_key_here", "your_api_key_here", "changeme"}:
        return ""
    return key


def has_api_key() -> bool:
    """Return True if a usable GEMINI_API_KEY is present."""
    return bool(get_api_key())


def get_demo_bill() -> dict[str, Any]:
    """Return a copy of the realistic flagged Telangana sample bill."""
    return dict(DEMO_BILL)


def normalize_bill_data(raw: dict[str, Any]) -> dict[str, Any]:
    """Coerce and validate extracted or manually entered bill fields."""
    billing_month = str(raw.get("billing_month") or "2026-04").strip()
    return {
        "billing_month": billing_month,
        "prev_reading": round(float(raw.get("prev_reading", 0.0)), 2),
        "curr_reading": round(float(raw.get("curr_reading", 0.0)), 2),
        "units": round(float(raw.get("units", 0.0)), 2),
        "energy_charge": round(float(raw.get("energy_charge", 0.0)), 2),
        "fixed_charge": round(float(raw.get("fixed_charge", 0.0)), 2),
        "total_amount": round(float(raw.get("total_amount", 0.0)), 2),
    }


def _detect_mime_type(filename: str, fallback: str = "application/octet-stream") -> str:
    guessed, _ = mimetypes.guess_type(filename)
    if guessed:
        return guessed
    ext = filename.lower().rsplit(".", 1)[-1] if "." in filename else ""
    mapping = {
        "pdf": "application/pdf",
        "png": "image/png",
        "jpg": "image/jpeg",
        "jpeg": "image/jpeg",
        "webp": "image/webp",
    }
    return mapping.get(ext, fallback)


def extract_text_from_pdf(file_bytes: bytes) -> str:
    """Extract embedded text from a digital PDF locally using PyMuPDF (`fitz`).

    Returns an empty string if PyMuPDF is not installed, the PDF is scanned
    (image-only), or the bytes cannot be opened as a PDF.
    """
    try:
        import fitz  # PyMuPDF
    except ImportError:
        return ""

    try:
        with fitz.open(stream=file_bytes, filetype="pdf") as doc:
            pages = [page.get_text("text") for page in doc]
        return "\n".join(pages).strip()
    except Exception:
        return ""


def _parse_number(raw_num: str) -> float:
    return float(raw_num.replace(",", "").strip())


def _parse_billing_month(text: str) -> str | None:
    """Parse billing month from PDF text and normalize to YYYY-MM."""
    # Pattern 1: explicit YYYY-MM (e.g., Billing Month: 2026-04)
    m = re.search(
        r"(?:billing\s*month|bill\s*month|month)\s*[:\-]?\s*(\d{4})[\-\/](\d{1,2})",
        text,
        flags=re.IGNORECASE,
    )
    if m:
        year, month = m.group(1), int(m.group(2))
        if 1 <= month <= 12:
            return f"{year}-{month:02d}"

    # Pattern 2: MM/YYYY or MM-YYYY
    m = re.search(
        r"(?:billing\s*month|bill\s*month|month)\s*[:\-]?\s*(\d{1,2})[\-\/](\d{4})",
        text,
        flags=re.IGNORECASE,
    )
    if m:
        month, year = int(m.group(1)), m.group(2)
        if 1 <= month <= 12:
            return f"{year}-{month:02d}"

    # Pattern 3: Month name + Year (e.g., Apr 2026, April-2026)
    month_names = "|".join(_MONTH_NAME_MAP.keys())
    m = re.search(
        rf"(?:billing\s*month|bill\s*month|bill\s*date|month)?\s*[:\-]?\s*\b({month_names})\b[\s\-\/,]+(\d{{4}})",
        text,
        flags=re.IGNORECASE,
    )
    if m:
        month_num = _MONTH_NAME_MAP[m.group(1).lower()]
        return f"{m.group(2)}-{month_num}"

    # Pattern 4: Bill Date DD-MM-YYYY or DD/MM/YYYY
    m = re.search(
        r"(?:bill\s*date|date)\s*[:\-]?\s*\d{1,2}[\-\/](\d{1,2})[\-\/](\d{4})",
        text,
        flags=re.IGNORECASE,
    )
    if m:
        month, year = int(m.group(1)), m.group(2)
        if 1 <= month <= 12:
            return f"{year}-{month:02d}"

    return None


def _match_first_number(text: str, patterns: list[str]) -> float | None:
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            try:
                return _parse_number(match.group(1))
            except ValueError:
                continue
    return None


def parse_bill_fields_from_text(text: str) -> dict[str, Any] | None:
    """Parse structured Telangana electricity bill fields from extracted PDF text.

    Returns a normalized bill dict if all required fields are present, else None.
    """
    if not text or len(text.strip()) < 20:
        return None

    num_pat = r"(?:rs\.?|inr|₹)?\s*([0-9][0-9,]*(?:\.[0-9]+)?)"

    prev_reading = _match_first_number(
        text,
        [
            rf"(?:previous|prev\.?|opening)\s*(?:meter\s*)?(?:reading|rdg\.?)\s*[:\-]?\s*{num_pat}",
        ],
    )
    curr_reading = _match_first_number(
        text,
        [
            rf"(?:current|curr\.?|present|pres\.?|closing)\s*(?:meter\s*)?(?:reading|rdg\.?)\s*[:\-]?\s*{num_pat}",
        ],
    )
    units = _match_first_number(
        text,
        [
            rf"(?:billed\s*units|units\s*consumed|total\s*units|consumption|net\s*units)\s*(?:\(kwh\))?\s*[:\-]?\s*{num_pat}",
            rf"\bunits\b\s*(?:\(kwh\))?\s*[:\-]\s*{num_pat}",
        ],
    )
    energy_charge = _match_first_number(
        text,
        [
            rf"(?:energy\s*charges?|e\.?\s*c\.?)\s*(?:\(rs\.?\))?\s*[:\-]?\s*{num_pat}",
        ],
    )
    fixed_charge = _match_first_number(
        text,
        [
            rf"(?:fixed\s*charges?|f\.?\s*c\.?)\s*(?:\(rs\.?\))?\s*[:\-]?\s*{num_pat}",
        ],
    )
    total_amount = _match_first_number(
        text,
        [
            rf"(?:total\s*(?:bill\s*)?(?:amount|payable)|net\s*amount\s*payable|amount\s*payable|bill\s*amount)\s*(?:\(rs\.?\))?\s*[:\-]?\s*{num_pat}",
        ],
    )

    required = [prev_reading, curr_reading, units, energy_charge, total_amount]
    if any(val is None for val in required):
        return None

    billing_month = _parse_billing_month(text) or "2026-04"
    return normalize_bill_data(
        {
            "billing_month": billing_month,
            "prev_reading": prev_reading,
            "curr_reading": curr_reading,
            "units": units,
            "energy_charge": energy_charge,
            "fixed_charge": fixed_charge if fixed_charge is not None else 0.0,
            "total_amount": total_amount,
        }
    )


def extract_bill_from_file(
    file_bytes: bytes,
    filename: str,
    mime_type: str | None = None,
) -> tuple[dict[str, Any], str]:
    """Extract structured electricity bill JSON from an uploaded PDF or image.

    Priority:
      1. For digital PDFs, extract embedded text locally with PyMuPDF (`fitz`)
         and parse structured fields without needing any external API call.
      2. If local PDF parsing is incomplete or the file is an image/scanned PDF,
         call Gemini 2.5 Flash (`google-genai`) when `GEMINI_API_KEY` is set.
      3. If no `GEMINI_API_KEY` is set, fall back to the realistic demo bill
         with manual editing enabled.
    """
    resolved_mime = mime_type or _detect_mime_type(filename)
    is_pdf = resolved_mime == "application/pdf" or filename.lower().endswith(".pdf")

    pdf_text = ""
    if is_pdf:
        pdf_text = extract_text_from_pdf(file_bytes)
        if pdf_text:
            local_parsed = parse_bill_fields_from_text(pdf_text)
            if local_parsed is not None:
                return (
                    local_parsed,
                    f"Extracted structured fields locally from digital PDF '{filename}' "
                    "using PyMuPDF (fitz) — no API call needed.",
                )

    api_key = get_api_key()
    if not api_key:
        if is_pdf and pdf_text:
            reason = (
                "PyMuPDF extracted text from the PDF, but not all standard fields "
                "matched local patterns and no GEMINI_API_KEY is configured."
            )
        elif is_pdf:
            reason = (
                "No embedded digital text found in PDF (likely a scanned bill or "
                "PyMuPDF not installed) and no GEMINI_API_KEY is configured."
            )
        else:
            reason = "No GEMINI_API_KEY found in .env for image OCR."

        return (
            get_demo_bill(),
            f"{reason} Loaded the sample Telangana bill — edit any field manually "
            "below or add your GEMINI_API_KEY to .env.",
        )

    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)

    prompt = (
        "You are an OCR and structured data extraction assistant for Telangana "
        "domestic electricity bills (TGSPDCL / TGNPDCL under TGERC). Extract the "
        "following fields accurately from the bill without altering or correcting "
        "the printed numbers:\n"
        "- billing_month (format YYYY-MM)\n"
        "- prev_reading (previous meter reading in kWh)\n"
        "- curr_reading (current meter reading in kWh)\n"
        "- units (billed units consumed in kWh)\n"
        "- energy_charge (energy charge in INR)\n"
        "- fixed_charge (fixed charge in INR; 0 if absent)\n"
        "- total_amount (total bill amount payable in INR)\n"
        "Return strictly valid JSON matching the schema."
    )

    # If PyMuPDF extracted text from a digital PDF, pass the text to Gemini;
    # otherwise fall back to Gemini Vision API with raw file bytes.
    if is_pdf and pdf_text:
        contents: list[Any] = [
            f"{prompt}\n\nExtracted PDF Text:\n{pdf_text}",
        ]
        method_note = (
            f"Extracted PDF text with PyMuPDF and structured fields with {GEMINI_MODEL}."
        )
    else:
        contents = [
            types.Part.from_bytes(data=file_bytes, mime_type=resolved_mime),
            prompt,
        ]
        method_note = (
            f"Extracted structured fields from '{filename}' using {GEMINI_MODEL} Vision API."
        )

    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=contents,
        config=types.GenerateContentConfig(
            temperature=0.0,
            response_mime_type="application/json",
            response_schema=ExtractedBillSchema,
        ),
    )

    raw_text = (response.text or "").strip()
    parsed = json.loads(raw_text)
    return normalize_bill_data(parsed), method_note


def build_llm_audit_payload(
    bill_data: dict[str, Any],
    audit_result: dict[str, Any],
) -> dict[str, Any]:
    """Build the minimal deterministic payload sent to Gemini for Tab 3.

    Strictly contains ONLY extracted bill numbers and deterministic discrepancy
    flags (plus deterministic TGERC category/charges) — never raw documents or
    unverified guesses.
    """
    return {
        "bill": normalize_bill_data(bill_data),
        "tariff_category": audit_result.get("tariff_category"),
        "audit_status": audit_result.get("status", "PASS"),
        "expected_units": audit_result.get("expected_units"),
        "expected_energy_charge": audit_result.get("expected_energy_charge"),
        "customer_charge": audit_result.get("customer_charge"),
        "electricity_duty": audit_result.get("electricity_duty"),
        "expected_total_amount": audit_result.get("expected_total_amount"),
        "prior_avg_units": audit_result.get("prior_avg_units"),
        "spike_pct": audit_result.get("spike_pct"),
        "discrepancy_flags": audit_result.get("flags", []),
    }


def _offline_fallback_narrative(
    payload: dict[str, Any],
) -> dict[str, str]:
    """Deterministic fallback explanation & complaint draft when no API key is set."""
    bill = payload["bill"]
    flags = payload.get("discrepancy_flags", [])
    month = bill["billing_month"]
    category = payload.get("tariff_category") or "LT-I Domestic"
    cust_charge = payload.get("customer_charge", 0.0)
    ed = payload.get("electricity_duty", 0.0)

    if not flags:
        explanation = (
            f"Good news! Your Telangana domestic electricity bill for **{month}** "
            f"(TGERC **{category}**) passed all deterministic checks.\n\n"
            f"- **Meter reading:** {bill['curr_reading']:g} - {bill['prev_reading']:g} = "
            f"{bill['units']:g} units (exact match).\n"
            f"- **Energy charge:** Rs. {bill['energy_charge']:,.2f} matches the "
            f"TGERC {category} slab schedule.\n"
            f"- **Total payable:** Rs. {bill['total_amount']:,.2f} reconciles with "
            f"energy + fixed (Rs. {bill['fixed_charge']:,.2f}) + customer charge "
            f"(Rs. {cust_charge:,.2f}) + electricity duty (Rs. {ed:,.2f})."
        )
        complaint_email = (
            f"Subject: Billing Clarification Request — Month {month} "
            f"(USC No.: [YOUR_USC_NUMBER])\n\n"
            f"Dear Assistant Divisional Engineer (ADE) / Billing Officer,\n"
            f"TGSPDCL / TGNPDCL,\n\n"
            f"No tariff discrepancies were detected in my electricity bill for {month} "
            f"({bill['units']:g} units under TGERC {category}, Total: Rs. {bill['total_amount']:,.2f}). "
            f"If you still wish to request a meter accuracy check, please add your "
            f"specific concern below before sending.\n\n"
            f"Regards,\n"
            f"[Your Name]\n"
            f"Service Connection / USC No.: [YOUR_USC_NUMBER]\n"
            f"Phone: [YOUR_PHONE_NUMBER]"
        )
        return {"explanation": explanation, "complaint_email": complaint_email}

    bullet_lines = "\n".join(
        f"- **{flag['type'].replace('_', ' ').title()}:** {flag['message']}"
        for flag in flags
    )
    explanation = (
        f"Your Telangana domestic electricity bill for **{month}** "
        f"(Rs. {bill['total_amount']:,.2f} for {bill['units']:g} billed units under "
        f"TGERC **{category}**) triggered **{len(flags)} deterministic audit flag(s)**:\n\n"
        f"{bullet_lines}\n\n"
        f"Because these findings come directly from meter arithmetic, the "
        f"TGERC {category} slab schedule (plus Customer Charge of Rs. {cust_charge:,.2f} "
        f"and Electricity Duty of Rs. {ed:,.2f}), and your historical usage baseline, "
        f"you have concrete numerical grounds to request a bill revision or meter re-verification."
    )

    issue_lines = "\n".join(
        f"{idx}. {flag['type']}: Expected {flag['expected']}, Actual {flag['actual']} — {flag['message']}"
        for idx, flag in enumerate(flags, start=1)
    )
    complaint_email = (
        f"Subject: Formal Grievance — Discrepancy in Domestic Electricity Bill "
        f"for {month} (USC No.: [YOUR_USC_NUMBER])\n\n"
        f"To,\n"
        f"The Assistant Divisional Engineer (Operations) / Consumer Grievance Redressal Officer,\n"
        f"TGSPDCL / TGNPDCL, Telangana\n\n"
        f"Respected Sir/Madam,\n\n"
        f"I am writing to formally report billing discrepancies observed in my "
        f"TGERC {category} domestic electricity bill for the billing month {month}.\n\n"
        f"Bill Summary:\n"
        f"- Service Connection / USC No.: [YOUR_USC_NUMBER]\n"
        f"- Billing Month: {month}\n"
        f"- Applicable TGERC Category: {category}\n"
        f"- Previous / Current Meter Reading: {bill['prev_reading']:g} / {bill['curr_reading']:g}\n"
        f"- Billed Units: {bill['units']:g} kWh\n"
        f"- Billed Energy Charge: Rs. {bill['energy_charge']:,.2f}\n"
        f"- Fixed Charge: Rs. {bill['fixed_charge']:,.2f}\n"
        f"- Applicable Customer Charge / Electricity Duty: Rs. {cust_charge:,.2f} / Rs. {ed:,.2f}\n"
        f"- Total Billed Amount: Rs. {bill['total_amount']:,.2f}\n\n"
        f"Specific Discrepancies Identified:\n"
        f"{issue_lines}\n\n"
        f"I kindly request you to inspect the billing calculation and meter "
        f"reading records, issue a revised bill in accordance with the TGERC "
        f"LT-I Domestic tariff schedule, and hold any disconnection/late-fee "
        f"action while this grievance is under review.\n\n"
        f"Thank you for your prompt attention.\n\n"
        f"Sincerely,\n"
        f"[Your Full Name]\n"
        f"Address: [Your Address, Telangana]\n"
        f"Mobile: [Your Mobile Number]\n"
        f"Email: [Your Email]"
    )
    return {"explanation": explanation, "complaint_email": complaint_email}


def generate_explanation_and_complaint(
    bill_data: dict[str, Any],
    audit_result: dict[str, Any],
) -> tuple[dict[str, str], str]:
    """Generate plain-English explanation and grievance email using Gemini.

    Passes ONLY the extracted bill numbers and deterministic discrepancy flags
    to Gemini (`gemini-2.5-flash`). Falls back cleanly to a deterministic
    template if no API key is configured.
    """
    payload = build_llm_audit_payload(bill_data, audit_result)
    api_key = get_api_key()

    if not api_key:
        return (
            _offline_fallback_narrative(payload),
            "Generated using offline template (no GEMINI_API_KEY configured in .env).",
        )

    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)

    prompt = (
        "You are BillSage, a consumer-friendly electricity bill auditor for "
        "Telangana domestic households (TGSPDCL / TGNPDCL under TGERC).\n\n"
        "IMPORTANT: All tariff calculations (including TGERC LT-I category slabs, "
        "customer charges, and electricity duty) and discrepancy checks have ALREADY "
        "been verified deterministically in Python. Do NOT recalculate or contradict "
        "any numbers. Rely strictly on the JSON payload below.\n\n"
        f"Deterministic Audit Payload:\n{json.dumps(payload, indent=2)}\n\n"
        "Generate a JSON object with exactly two fields:\n"
        "1. `explanation`: A concise, plain-English explanation (with bullet points) "
        "of why the bill is high/flagged — or confirming it is clean if there are no flags.\n"
        "2. `complaint_email`: A polite, formal, copy-paste-ready grievance email "
        "addressed to TGSPDCL / TGNPDCL (ADE / Consumer Grievance Redressal Officer) "
        "citing the exact numbers, TGERC category, and discrepancies, with bracketed "
        "placeholders like [YOUR_USC_NUMBER] and [YOUR_NAME]."
    )

    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0.3,
            response_mime_type="application/json",
            response_schema=AuditNarrativeSchema,
        ),
    )

    parsed = json.loads((response.text or "").strip())
    return (
        {
            "explanation": str(parsed.get("explanation", "")).strip(),
            "complaint_email": str(parsed.get("complaint_email", "")).strip(),
        },
        f"Generated with {GEMINI_MODEL} using only verified numbers & deterministic flags.",
    )
