# ⚡ BillSage — AI Electricity Bill Auditor (Telangana Domestic Tariff)

**BillSage** is a single-app Streamlit tool that audits Telangana domestic electricity bills (TGSPDCL / TGNPDCL under **TGERC** LT-I Domestic tariff orders) using **deterministic Python tariff rules first** and **Gemini 2.5 Flash** only as a fallback OCR engine and for plain-English explanations & grievance email drafting.

---

## Architecture Summary

```text
[Uploaded PDF / Image] or [Demo / Manual Entry]
                      │
                      ▼
       extractor.py
       ├─ Digital PDF → PyMuPDF (fitz) local text extraction (primary)
       └─ Scanned PDF / Image → Gemini 2.5 Flash Vision API (fallback)
                      │
                      ▼
      tariff_rules.py (Pure Python TGERC Engine)
      ├─ TGERC Category selection: LT-I(A) / LT-I(B)(i) / LT-I(B)(ii)
      ├─ Meter check: curr - prev == units
      ├─ Category slab energy charge check
      ├─ Customer charge + Electricity Duty (Rs. 0.06/unit) reconciliation
      └─ >25% month-over-month spike detection
                      │
          ┌───────────┴───────────┐
          ▼                       ▼
   db.py (SQLite)        extractor.py (Gemini 2.5 Flash)
   bills.db history      Receives ONLY verified numbers
   & Pandas charts       + deterministic flags to draft
                         explanation, grievance email &
                         TGERC/TGSPDCL Evidence Checklist
```

### Module Layout

| File | Responsibility |
| --- | --- |
| `tariff_rules.py` | TGERC LT-I Domestic category tariff engine (`LT-I(A)`, `LT-I(B)(i)`, `LT-I(B)(ii)`), Customer Charges, Electricity Duty (`Rs. 0.06/unit`), meter verification, and spike detection returning structured discrepancy flags (`type`, `expected`, `actual`, `message`). |
| `db.py` | SQLite persistence (`bills.db`) with automatic seeding of 3 realistic Telangana domestic bills on first load. |
| `extractor.py` | Primary local PDF text extraction via PyMuPDF (`fitz`) for digital PDFs, `google-genai` (`gemini-2.5-flash`) Vision/text fallback, and deterministic-before-LLM explanation & grievance drafting. |
| `app.py` | Clean 3-tab Streamlit UI: **Audit New Bill**, **Consumption History**, and **AI Explanation & Complaint Draft** (with structured Evidence Checklist & TGERC/TGSPDCL portal steps). |
| `tests/test_tariff_rules.py` | Pytest unit test suite covering TGERC category boundary cliffs (`100` vs `101`, `200` vs `201`, `285`, and `800+` units), customer charges, electricity duty, and audit flags. |

---

## Deterministic-Before-LLM Design Note

LLMs excel at reading messy scanned bill layouts and drafting consumer communication, **not** at guaranteeing exact arithmetic or category-cliff regulatory tariff compliance.

BillSage enforces a strict boundary:
1. **Local-First Extraction:** Digital PDFs are parsed locally with PyMuPDF (`fitz`) first, avoiding unnecessary API calls. Scanned PDFs and images fall back to Gemini 2.5 Flash Vision.
2. **Zero-Hallucination TGERC Math:** Category selection (`LT-I(A)`, `LT-I(B)(i)`, `LT-I(B)(ii)`), slab energy charges, customer charges, electricity duty (`Rs. 0.06/unit`), meter reading subtractions, and >25% historical spike checks all execute deterministically in `tariff_rules.py`.
3. **Grounded Explanations:** Tab 3 passes **only** the extracted numbers and deterministic discrepancy flags to Gemini (`gemini-2.5-flash`) — never asking the model to recompute tariffs — ensuring every number cited in the explanation and grievance email is 100% auditable.

---

## TGERC LT-I Domestic Tariff Schedule (`tariff_rules.py`)

Category is determined by total monthly units consumed:

| TGERC Category | Total Units | Slab | Rate (Rs. / unit) |
| --- | --- | --- | --- |
| **LT-I(A)** | 0–100 units | 0–50 units | Rs. 1.95 |
| **LT-I(A)** | 0–100 units | 51–100 units | Rs. 3.10 |
| **LT-I(B)(i)** | 101–200 units | 0–100 units | Rs. 3.40 |
| **LT-I(B)(i)** | 101–200 units | 101–200 units | Rs. 4.80 |
| **LT-I(B)(ii)** | >200 units | 0–200 units | Rs. 5.10 |
| **LT-I(B)(ii)** | >200 units | 201–300 units | Rs. 7.70 |
| **LT-I(B)(ii)** | >200 units | 301–400 units | Rs. 9.00 |
| **LT-I(B)(ii)** | >200 units | 401–800 units | Rs. 9.50 |
| **LT-I(B)(ii)** | >200 units | >800 units | Rs. 10.00 |

**Additional TGERC Statutory Charges:**
- **Customer Charge:** Rs. 40 (0–50), Rs. 70 (51–100), Rs. 90 (101–200), **Rs. 100 (201–300)**, Rs. 120 (301–400), Rs. 140 (401–800), Rs. 160 (>800 units).
- **Electricity Duty:** **Rs. 0.06 / unit**.

---

## Setup & Run

### 1. Create and activate a virtual environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure environment variables (optional)

Copy `.env.example` to `.env` and add your Gemini API key:

```bash
cp .env.example .env
```

Edit `.env`:
```env
GEMINI_API_KEY=your_key_here
```

> **No API key?** BillSage still runs end-to-end using PyMuPDF local PDF extraction, the **Load Demo Bill** button, **Manual Entry**, deterministic TGERC auditing, SQLite history charts, offline complaint templates, and the Evidence Checklist.

### 4. Run tests & launch Streamlit

```bash
pytest
streamlit run app.py
```

On first launch, `bills.db` is created automatically and seeded with 3 sample Telangana domestic bills (`2026-01`, `2026-02`, `2026-03`) so the **Consumption History** charts and spike baseline work immediately.

---

## Screenshots

### 1. Audit New Bill — Extracted Fields & Deterministic Pass/Flag Checks
![Audit New Bill Screenshot](docs/screenshots/audit_new_bill.png)
*Placeholder: Add a screenshot showing extracted bill metrics, TGERC category badge, green pass / red flag checks, and slab breakdown.*

### 2. Consumption History, Grievance Draft & Evidence Checklist
![Consumption History and AI Grievance Screenshot](docs/screenshots/history_and_complaint.png)
*Placeholder: Add a screenshot showing the SQLite consumption line charts, generated TGSPDCL/TGNPDCL grievance email, and Evidence Checklist.*
