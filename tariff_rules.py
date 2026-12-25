"""Deterministic Telangana Domestic Electricity Tariff rules and bill auditor.

This module implements pure-Python, auditable verification rules for Telangana
LT-I Domestic electricity bills (TGSPDCL / TGNPDCL) under TGERC tariff orders.
All arithmetic, category selection, slab calculations, customer charges,
electricity duty, meter reading checks, and spike detection run deterministically
before any LLM is invoked.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


# TGERC LT-I Domestic Electricity Tariff Categories (INR per kWh):
# Category is selected by TOTAL monthly consumption (creating category cliffs
# at 100 -> 101 units and 200 -> 201 units):
#   - LT-I(A)    (0–100 units):   0–50 @ 1.95, 51–100 @ 3.10
#   - LT-I(B)(i) (101–200 units): 0–100 @ 3.40, 101–200 @ 4.80
#   - LT-I(B)(ii) (>200 units):   0–200 @ 5.10, 201–300 @ 7.70, 301–400 @ 9.00,
#                                 401–800 @ 9.50, >800 @ 10.00
TGERC_TARIFF_CATEGORIES: dict[str, dict[str, Any]] = {
    "LT-I(A)": {
        "name": "LT-I(A) (0–100 units)",
        "min_total_units": 0,
        "max_total_units": 100,
        "slabs": [
            {"label": "0–50 units", "min_units": 0, "max_units": 50, "rate_per_unit": 1.95},
            {"label": "51–100 units", "min_units": 50, "max_units": 100, "rate_per_unit": 3.10},
        ],
    },
    "LT-I(B)(i)": {
        "name": "LT-I(B)(i) (101–200 units)",
        "min_total_units": 101,
        "max_total_units": 200,
        "slabs": [
            {"label": "0–100 units", "min_units": 0, "max_units": 100, "rate_per_unit": 3.40},
            {"label": "101–200 units", "min_units": 100, "max_units": 200, "rate_per_unit": 4.80},
        ],
    },
    "LT-I(B)(ii)": {
        "name": "LT-I(B)(ii) (>200 units)",
        "min_total_units": 201,
        "max_total_units": None,
        "slabs": [
            {"label": "0–200 units", "min_units": 0, "max_units": 200, "rate_per_unit": 5.10},
            {"label": "201–300 units", "min_units": 200, "max_units": 300, "rate_per_unit": 7.70},
            {"label": "301–400 units", "min_units": 300, "max_units": 400, "rate_per_unit": 9.00},
            {"label": "401–800 units", "min_units": 400, "max_units": 800, "rate_per_unit": 9.50},
            {"label": ">800 units", "min_units": 800, "max_units": None, "rate_per_unit": 10.00},
        ],
    },
}

# Flat list of all TGERC domestic slabs for UI reference tables
TELANGANA_DOMESTIC_SLABS: list[dict[str, Any]] = [
    {
        "category": cat_info["name"],
        "label": slab["label"],
        "min_units": slab["min_units"],
        "max_units": slab["max_units"],
        "rate_per_unit": slab["rate_per_unit"],
    }
    for cat_info in TGERC_TARIFF_CATEGORIES.values()
    for slab in cat_info["slabs"]
]

# TGERC LT-I Domestic Monthly Customer Charges (INR per month by consumption slab)
TGERC_CUSTOMER_CHARGES: list[dict[str, Any]] = [
    {"label": "0–50 units", "min_units": 0, "max_units": 50, "charge_inr": 40.00},
    {"label": "51–100 units", "min_units": 50, "max_units": 100, "charge_inr": 70.00},
    {"label": "101–200 units", "min_units": 100, "max_units": 200, "charge_inr": 90.00},
    {"label": "201–300 units", "min_units": 200, "max_units": 300, "charge_inr": 100.00},
    {"label": "301–400 units", "min_units": 300, "max_units": 400, "charge_inr": 120.00},
    {"label": "401–800 units", "min_units": 400, "max_units": 800, "charge_inr": 140.00},
    {"label": ">800 units", "min_units": 800, "max_units": None, "charge_inr": 160.00},
]

ELECTRICITY_DUTY_RATE_PER_UNIT: float = 0.06  # Rs. 0.06 per kWh under TGERC
DEFAULT_CHARGE_TOLERANCE_INR: float = 2.0
DEFAULT_SPIKE_THRESHOLD_PCT: float = 25.0


@dataclass(frozen=True)
class DiscrepancyFlag:
    """Structured discrepancy flag produced by deterministic audit checks."""

    type: str
    expected: float | str
    actual: float | str
    message: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def get_tariff_category(units: float) -> str:
    """Determine the applicable TGERC LT-I Domestic category for total monthly units."""
    if units < 0:
        raise ValueError("Units consumed cannot be negative.")
    if units <= 100:
        return "LT-I(A)"
    if units <= 200:
        return "LT-I(B)(i)"
    return "LT-I(B)(ii)"


def calculate_customer_charge(units: float) -> float:
    """Return the monthly TGERC LT-I Domestic Customer Charge (INR) for given units."""
    if units < 0:
        raise ValueError("Units consumed cannot be negative.")

    total_units = float(units)
    for tier in TGERC_CUSTOMER_CHARGES:
        max_u = tier["max_units"]
        if max_u is None or total_units <= max_u:
            return round(float(tier["charge_inr"]), 2)
    return round(float(TGERC_CUSTOMER_CHARGES[-1]["charge_inr"]), 2)


def calculate_electricity_duty(units: float) -> float:
    """Calculate TGERC Electricity Duty at Rs. 0.06 per unit consumed."""
    if units < 0:
        raise ValueError("Units consumed cannot be negative.")
    return round(float(units) * ELECTRICITY_DUTY_RATE_PER_UNIT, 2)


def calculate_energy_charge(units: float) -> tuple[float, list[dict[str, Any]]]:
    """Calculate expected energy charge and slab-by-slab breakdown under TGERC LT-I.

    Args:
        units: Total electricity units consumed (kWh).

    Returns:
        Tuple of (total_expected_energy_charge_inr, slab_breakdown_list).
    """
    if units < 0:
        raise ValueError("Units consumed cannot be negative.")

    category_key = get_tariff_category(units)
    slabs = TGERC_TARIFF_CATEGORIES[category_key]["slabs"]

    remaining = float(units)
    total_charge = 0.0
    breakdown: list[dict[str, Any]] = []

    for slab in slabs:
        if remaining <= 0:
            slab_units = 0.0
        elif slab["max_units"] is None:
            slab_units = remaining
        else:
            slab_capacity = float(slab["max_units"] - slab["min_units"])
            slab_units = min(remaining, slab_capacity)

        slab_charge = round(slab_units * slab["rate_per_unit"], 2)
        total_charge += slab_charge
        remaining -= slab_units

        breakdown.append(
            {
                "category": category_key,
                "slab": slab["label"],
                "units_in_slab": round(slab_units, 2),
                "rate_per_unit": slab["rate_per_unit"],
                "charge_inr": slab_charge,
            }
        )

    return round(total_charge, 2), breakdown


def calculate_expected_bill_components(
    units: float,
    fixed_charge: float = 0.0,
) -> dict[str, Any]:
    """Compute all deterministic TGERC LT-I bill components for given units."""
    category = get_tariff_category(units)
    energy_charge, slab_breakdown = calculate_energy_charge(units)
    customer_charge = calculate_customer_charge(units)
    electricity_duty = calculate_electricity_duty(units)
    fixed = round(float(fixed_charge), 2)
    expected_total = round(
        energy_charge + fixed + customer_charge + electricity_duty, 2
    )
    return {
        "tariff_category": category,
        "energy_charge": energy_charge,
        "fixed_charge": fixed,
        "customer_charge": customer_charge,
        "electricity_duty": electricity_duty,
        "expected_total_amount": expected_total,
        "slab_breakdown": slab_breakdown,
    }


def verify_meter_reading(
    prev_reading: float,
    curr_reading: float,
    units_consumed: float,
    tolerance: float = 0.01,
) -> dict[str, Any] | None:
    """Verify that current_reading - previous_reading == units_consumed."""
    expected_units = round(float(curr_reading) - float(prev_reading), 2)
    actual_units = round(float(units_consumed), 2)

    if expected_units < 0:
        flag = DiscrepancyFlag(
            type="METER_READING_ROLLBACK",
            expected=f">= {prev_reading:.2f}",
            actual=curr_reading,
            message=(
                f"Current meter reading ({curr_reading:g}) is lower than previous "
                f"reading ({prev_reading:g}), producing a negative difference of "
                f"{expected_units:g} units."
            ),
        )
        return flag.to_dict()

    if abs(expected_units - actual_units) > tolerance:
        diff = round(actual_units - expected_units, 2)
        direction = "overstated" if diff > 0 else "understated"
        flag = DiscrepancyFlag(
            type="METER_READING_MISMATCH",
            expected=expected_units,
            actual=actual_units,
            message=(
                f"Meter difference is {expected_units:g} units "
                f"({curr_reading:g} - {prev_reading:g}), but the bill charges for "
                f"{actual_units:g} units ({direction} by {abs(diff):g} units)."
            ),
        )
        return flag.to_dict()

    return None


def verify_energy_charge(
    units_consumed: float,
    billed_energy_charge: float,
    tolerance: float = DEFAULT_CHARGE_TOLERANCE_INR,
) -> dict[str, Any] | None:
    """Verify billed energy charge against TGERC LT-I domestic category slabs."""
    safe_units = max(0.0, float(units_consumed))
    category = get_tariff_category(safe_units)
    expected_charge, _ = calculate_energy_charge(safe_units)
    actual_charge = round(float(billed_energy_charge), 2)
    diff = round(actual_charge - expected_charge, 2)

    if abs(diff) > tolerance:
        direction = "overcharged" if diff > 0 else "undercharged"
        flag = DiscrepancyFlag(
            type="ENERGY_CHARGE_MISMATCH",
            expected=expected_charge,
            actual=actual_charge,
            message=(
                f"Expected energy charge for {units_consumed:g} units under TGERC "
                f"{category} slabs is Rs. {expected_charge:,.2f}, but "
                f"Rs. {actual_charge:,.2f} was billed ({direction} by "
                f"Rs. {abs(diff):,.2f})."
            ),
        )
        return flag.to_dict()

    return None


def verify_total_amount(
    energy_charge: float,
    fixed_charge: float,
    total_amount: float,
    customer_charge: float = 0.0,
    electricity_duty: float = 0.0,
    tolerance: float = DEFAULT_CHARGE_TOLERANCE_INR,
) -> dict[str, Any] | None:
    """Verify billed total against energy + fixed + customer charge + electricity duty."""
    expected_total = round(
        float(energy_charge)
        + float(fixed_charge)
        + float(customer_charge)
        + float(electricity_duty),
        2,
    )
    actual_total = round(float(total_amount), 2)
    diff = round(actual_total - expected_total, 2)

    if abs(diff) > tolerance:
        direction = "higher" if diff > 0 else "lower"
        flag = DiscrepancyFlag(
            type="TOTAL_AMOUNT_MISMATCH",
            expected=expected_total,
            actual=actual_total,
            message=(
                f"Energy (Rs. {energy_charge:,.2f}) + Fixed (Rs. {fixed_charge:,.2f}) + "
                f"Customer Charge (Rs. {customer_charge:,.2f}) + Electricity Duty "
                f"(Rs. {electricity_duty:,.2f}) equals Rs. {expected_total:,.2f}, "
                f"but total billed amount is Rs. {actual_total:,.2f} "
                f"(Rs. {abs(diff):,.2f} {direction} — check for unitemized arrears/surcharges)."
            ),
        )
        return flag.to_dict()

    return None


def detect_consumption_spike(
    units_consumed: float,
    prior_units: list[float],
    threshold_pct: float = DEFAULT_SPIKE_THRESHOLD_PCT,
) -> tuple[dict[str, Any] | None, float | None, float | None]:
    """Detect >threshold_pct spike over the average of prior bills.

    Returns:
        Tuple of (flag_or_none, prior_avg_units, pct_change).
    """
    valid_prior = [float(u) for u in prior_units if u is not None and float(u) >= 0]
    if not valid_prior:
        return None, None, None

    prior_avg = round(sum(valid_prior) / len(valid_prior), 2)
    if prior_avg <= 0:
        return None, prior_avg, None

    pct_change = round(((float(units_consumed) - prior_avg) / prior_avg) * 100.0, 2)

    if pct_change > threshold_pct:
        flag = DiscrepancyFlag(
            type="CONSUMPTION_SPIKE",
            expected=prior_avg,
            actual=round(float(units_consumed), 2),
            message=(
                f"Consumption jumped to {units_consumed:g} units — a "
                f"+{pct_change:.1f}% increase over your prior {len(valid_prior)}-bill "
                f"average of {prior_avg:g} units (threshold: >{threshold_pct:g}%)."
            ),
        )
        return flag.to_dict(), prior_avg, pct_change

    return None, prior_avg, pct_change


def audit_bill(
    bill: dict[str, Any],
    prior_bills: list[dict[str, Any]] | None = None,
    charge_tolerance: float = DEFAULT_CHARGE_TOLERANCE_INR,
    spike_threshold_pct: float = DEFAULT_SPIKE_THRESHOLD_PCT,
) -> dict[str, Any]:
    """Run all deterministic TGERC LT-I tariff checks on a bill record.

    Args:
        bill: Dictionary containing billing_month, prev_reading, curr_reading,
            units, energy_charge, fixed_charge, and total_amount.
        prior_bills: Optional list of prior bill dicts (each containing 'units').
        charge_tolerance: Allowed rounding variance in INR.
        spike_threshold_pct: Percentage increase above prior average to flag.

    Returns:
        Structured audit summary containing `tariff_category`, `checks`, `flags`,
        `slab_breakdown`, `expected_units`, `expected_energy_charge`,
        `customer_charge`, `electricity_duty`, `expected_total_amount`,
        `prior_avg_units`, `spike_pct`, and `status` ("PASS" or "FLAGGED").
    """
    prev_reading = float(bill["prev_reading"])
    curr_reading = float(bill["curr_reading"])
    units = float(bill["units"])
    energy_charge = float(bill["energy_charge"])
    fixed_charge = float(bill["fixed_charge"])
    total_amount = float(bill["total_amount"])

    safe_units = max(0.0, units)
    expected_units = round(curr_reading - prev_reading, 2)
    tariff_category = get_tariff_category(safe_units)
    expected_energy_charge, slab_breakdown = calculate_energy_charge(safe_units)
    customer_charge = calculate_customer_charge(safe_units)
    electricity_duty = calculate_electricity_duty(safe_units)
    expected_total = round(
        energy_charge + fixed_charge + customer_charge + electricity_duty, 2
    )

    meter_flag = verify_meter_reading(prev_reading, curr_reading, units)
    energy_flag = verify_energy_charge(units, energy_charge, tolerance=charge_tolerance)
    total_flag = verify_total_amount(
        energy_charge,
        fixed_charge,
        total_amount,
        customer_charge=customer_charge,
        electricity_duty=electricity_duty,
        tolerance=charge_tolerance,
    )

    prior_unit_values = [
        float(b["units"]) for b in (prior_bills or []) if "units" in b and b["units"] is not None
    ]
    spike_flag, prior_avg_units, spike_pct = detect_consumption_spike(
        units, prior_unit_values, threshold_pct=spike_threshold_pct
    )

    checks: list[dict[str, Any]] = [
        {
            "id": "meter_reading",
            "name": "Meter Reading Reconciliation",
            "passed": meter_flag is None,
            "expected": f"{expected_units:g} units ({curr_reading:g} - {prev_reading:g})",
            "actual": f"{units:g} units billed",
            "message": (
                meter_flag["message"]
                if meter_flag
                else (
                    f"Exact match: {curr_reading:g} - {prev_reading:g} = "
                    f"{units:g} units."
                )
            ),
        },
        {
            "id": "energy_charge",
            "name": f"TGERC {tariff_category} Slab Energy Charge",
            "passed": energy_flag is None,
            "expected": f"Rs. {expected_energy_charge:,.2f}",
            "actual": f"Rs. {energy_charge:,.2f}",
            "message": (
                energy_flag["message"]
                if energy_flag
                else (
                    f"Billed energy charge (Rs. {energy_charge:,.2f}) matches TGERC "
                    f"{tariff_category} slabs (Rs. {expected_energy_charge:,.2f})."
                )
            ),
        },
        {
            "id": "total_amount",
            "name": "Bill Total Arithmetic (incl. Customer Charge & Electricity Duty)",
            "passed": total_flag is None,
            "expected": (
                f"Rs. {expected_total:,.2f} "
                f"(Customer: Rs. {customer_charge:,.2f} + ED: Rs. {electricity_duty:,.2f})"
            ),
            "actual": f"Rs. {total_amount:,.2f}",
            "message": (
                total_flag["message"]
                if total_flag
                else (
                    f"Total matches: Energy (Rs. {energy_charge:,.2f}) + Fixed "
                    f"(Rs. {fixed_charge:,.2f}) + Customer Charge (Rs. {customer_charge:,.2f}) + "
                    f"Electricity Duty (Rs. {electricity_duty:,.2f}) = Rs. {total_amount:,.2f}."
                )
            ),
        },
        {
            "id": "consumption_spike",
            "name": f"Month-over-Month Spike (>{spike_threshold_pct:g}%)",
            "passed": spike_flag is None,
            "expected": (
                f"<= {prior_avg_units * (1 + spike_threshold_pct / 100):,.1f} units "
                f"(prior avg: {prior_avg_units:g})"
                if prior_avg_units is not None
                else "No prior bills for baseline"
            ),
            "actual": (
                f"{units:g} units ({spike_pct:+.1f}% vs avg)"
                if spike_pct is not None
                else f"{units:g} units"
            ),
            "message": (
                spike_flag["message"]
                if spike_flag
                else (
                    f"Within normal range ({spike_pct:+.1f}% vs prior average of "
                    f"{prior_avg_units:g} units)."
                    if prior_avg_units is not None and spike_pct is not None
                    else "Not enough prior billing history to compute a baseline average."
                )
            ),
        },
    ]

    flags = [
        flag
        for flag in (meter_flag, energy_flag, total_flag, spike_flag)
        if flag is not None
    ]

    return {
        "status": "PASS" if not flags else "FLAGGED",
        "tariff_category": tariff_category,
        "expected_units": expected_units,
        "expected_energy_charge": expected_energy_charge,
        "customer_charge": customer_charge,
        "electricity_duty": electricity_duty,
        "expected_total_amount": expected_total,
        "slab_breakdown": slab_breakdown,
        "prior_avg_units": prior_avg_units,
        "spike_pct": spike_pct,
        "checks": checks,
        "flags": flags,
    }
