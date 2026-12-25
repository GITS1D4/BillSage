"""Pytest unit tests for TGERC LT-I Domestic tariff rules and boundary cliffs."""

from __future__ import annotations

from pathlib import Path
import sys

import pytest

# Ensure project root is importable regardless of pytest invocation mode.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from extractor import get_demo_bill, parse_bill_fields_from_text
from tariff_rules import (
    audit_bill,
    calculate_customer_charge,
    calculate_electricity_duty,
    calculate_energy_charge,
    calculate_expected_bill_components,
    detect_consumption_spike,
    get_tariff_category,
    verify_energy_charge,
    verify_meter_reading,
    verify_total_amount,
)


def test_boundary_cliff_100_vs_101_units() -> None:
    """Crossing 100 -> 101 units switches from LT-I(A) to LT-I(B)(i)."""
    # 100 units -> LT-I(A): 50 * 1.95 + 50 * 3.10 = 97.50 + 155.00 = 252.50
    assert get_tariff_category(100) == "LT-I(A)"
    charge_100, breakdown_100 = calculate_energy_charge(100)
    assert charge_100 == pytest.approx(252.50)
    assert [row["units_in_slab"] for row in breakdown_100] == [50.0, 50.0]
    assert calculate_customer_charge(100) == pytest.approx(70.00)
    assert calculate_electricity_duty(100) == pytest.approx(6.00)

    # 101 units -> LT-I(B)(i): 100 * 3.40 + 1 * 4.80 = 340.00 + 4.80 = 344.80
    assert get_tariff_category(101) == "LT-I(B)(i)"
    charge_101, breakdown_101 = calculate_energy_charge(101)
    assert charge_101 == pytest.approx(344.80)
    assert [row["units_in_slab"] for row in breakdown_101] == [100.0, 1.0]
    assert calculate_customer_charge(101) == pytest.approx(90.00)
    assert calculate_electricity_duty(101) == pytest.approx(6.06)

    # Verify the exact 1-unit category cliff jump (+Rs. 92.30 energy charge)
    assert round(charge_101 - charge_100, 2) == pytest.approx(92.30)


def test_boundary_cliff_200_vs_201_units() -> None:
    """Crossing 200 -> 201 units switches from LT-I(B)(i) to LT-I(B)(ii)."""
    # 200 units -> LT-I(B)(i): 100 * 3.40 + 100 * 4.80 = 340.00 + 480.00 = 820.00
    assert get_tariff_category(200) == "LT-I(B)(i)"
    charge_200, breakdown_200 = calculate_energy_charge(200)
    assert charge_200 == pytest.approx(820.00)
    assert [row["units_in_slab"] for row in breakdown_200] == [100.0, 100.0]
    assert calculate_customer_charge(200) == pytest.approx(90.00)
    assert calculate_electricity_duty(200) == pytest.approx(12.00)

    # 201 units -> LT-I(B)(ii): 200 * 5.10 + 1 * 7.70 = 1020.00 + 7.70 = 1027.70
    assert get_tariff_category(201) == "LT-I(B)(ii)"
    charge_201, breakdown_201 = calculate_energy_charge(201)
    assert charge_201 == pytest.approx(1027.70)
    assert [row["units_in_slab"] for row in breakdown_201] == [200.0, 1.0, 0.0, 0.0, 0.0]
    assert calculate_customer_charge(201) == pytest.approx(100.00)
    assert calculate_electricity_duty(201) == pytest.approx(12.06)

    # Verify the exact 1-unit category cliff jump (+Rs. 207.70 energy charge)
    assert round(charge_201 - charge_200, 2) == pytest.approx(207.70)


def test_285_units_lt1_b_ii_with_customer_charge_and_duty() -> None:
    """285 units falls in LT-I(B)(ii) with Rs. 100 customer charge & Rs. 0.06/unit ED."""
    components = calculate_expected_bill_components(285, fixed_charge=50.0)
    assert components["tariff_category"] == "LT-I(B)(ii)"
    # 200 * 5.10 + 85 * 7.70 = 1020.00 + 654.50 = 1674.50
    assert components["energy_charge"] == pytest.approx(1674.50)
    assert components["customer_charge"] == pytest.approx(100.00)
    # 285 * 0.06 = 17.10
    assert components["electricity_duty"] == pytest.approx(17.10)
    # 1674.50 + 50.00 + 100.00 + 17.10 = 1841.60
    assert components["expected_total_amount"] == pytest.approx(1841.60)


def test_800_and_above_units_lt1_b_ii() -> None:
    """Verify exact slab math at 800 units and >800 units (Rs. 10.00/unit top slab)."""
    # 800 units: 200*5.10 + 100*7.70 + 100*9.00 + 400*9.50
    #          = 1020 + 770 + 900 + 3800 = 6490.00
    assert get_tariff_category(800) == "LT-I(B)(ii)"
    charge_800, breakdown_800 = calculate_energy_charge(800)
    assert charge_800 == pytest.approx(6490.00)
    assert [row["units_in_slab"] for row in breakdown_800] == [200.0, 100.0, 100.0, 400.0, 0.0]
    assert calculate_customer_charge(800) == pytest.approx(140.00)
    assert calculate_electricity_duty(800) == pytest.approx(48.00)

    # 850 units: 6490.00 + 50 * 10.00 = 6990.00
    assert get_tariff_category(850) == "LT-I(B)(ii)"
    charge_850, breakdown_850 = calculate_energy_charge(850)
    assert charge_850 == pytest.approx(6990.00)
    assert [row["units_in_slab"] for row in breakdown_850] == [200.0, 100.0, 100.0, 400.0, 50.0]
    assert calculate_customer_charge(850) == pytest.approx(160.00)
    assert calculate_electricity_duty(850) == pytest.approx(51.00)

    # 1000 units: 6490.00 + 200 * 10.00 = 8490.00
    charge_1000, _ = calculate_energy_charge(1000)
    assert charge_1000 == pytest.approx(8490.00)
    assert calculate_electricity_duty(1000) == pytest.approx(60.00)


def test_zero_and_negative_units_handling() -> None:
    """0 units returns Rs. 0 energy charge; negative units raise ValueError."""
    charge_0, _ = calculate_energy_charge(0)
    assert charge_0 == pytest.approx(0.0)
    assert get_tariff_category(0) == "LT-I(A)"
    assert calculate_electricity_duty(0) == pytest.approx(0.0)

    with pytest.raises(ValueError):
        calculate_energy_charge(-10)
    with pytest.raises(ValueError):
        calculate_customer_charge(-1)
    with pytest.raises(ValueError):
        calculate_electricity_duty(-5)


def test_audit_bill_flags_on_demo_bill() -> None:
    """Demo bill (285 units) triggers meter, energy charge, and spike flags."""
    demo = get_demo_bill()
    prior_bills = [{"units": 165.0}, {"units": 175.0}, {"units": 190.0}]
    result = audit_bill(demo, prior_bills=prior_bills)

    assert result["status"] == "FLAGGED"
    assert result["tariff_category"] == "LT-I(B)(ii)"
    assert result["expected_energy_charge"] == pytest.approx(1674.50)
    assert result["customer_charge"] == pytest.approx(100.00)
    assert result["electricity_duty"] == pytest.approx(17.10)

    flag_types = {f["type"] for f in result["flags"]}
    assert flag_types == {
        "METER_READING_MISMATCH",
        "ENERGY_CHARGE_MISMATCH",
        "CONSUMPTION_SPIKE",
    }


def test_clean_bill_passes_all_checks() -> None:
    """A correctly calculated LT-I(B)(i) bill passes every deterministic check."""
    clean_bill = {
        "billing_month": "2026-04",
        "prev_reading": 4650.0,
        "curr_reading": 4830.0,
        "units": 180.0,
        "energy_charge": 724.00,  # 100*3.40 + 80*4.80
        "fixed_charge": 50.00,
        "total_amount": 874.80,   # 724 + 50 + 90 (cust) + 10.80 (ED)
    }
    prior_bills = [{"units": 165.0}, {"units": 175.0}, {"units": 190.0}]
    result = audit_bill(clean_bill, prior_bills=prior_bills)

    assert result["status"] == "PASS"
    assert result["flags"] == []
    assert verify_meter_reading(4650, 4830, 180) is None
    assert verify_energy_charge(180, 724.00) is None
    assert verify_total_amount(724.00, 50.00, 874.80, customer_charge=90.0, electricity_duty=10.80) is None
    spike_flag, _, _ = detect_consumption_spike(180, [165, 175, 190])
    assert spike_flag is None


def test_local_digital_pdf_text_parser() -> None:
    """Verify regex parser extracts structured fields from digital TGSPDCL PDF text."""
    sample_pdf_text = """
    TELANGANA SOUTHERN POWER DISTRIBUTION COMPANY LIMITED (TGSPDCL)
    TGERC LT-I Domestic Electricity Bill
    Billing Month: April 2026
    Previous Reading: 4650
    Current Reading: 4935
    Units Consumed: 285
    Energy Charges: Rs. 1,674.50
    Fixed Charges: Rs. 50.00
    Customer Charges: Rs. 100.00
    Electricity Duty: Rs. 17.10
    Total Amount Payable: Rs. 1,841.60
    """
    parsed = parse_bill_fields_from_text(sample_pdf_text)
    assert parsed is not None
    assert parsed["billing_month"] == "2026-04"
    assert parsed["prev_reading"] == pytest.approx(4650.0)
    assert parsed["curr_reading"] == pytest.approx(4935.0)
    assert parsed["units"] == pytest.approx(285.0)
    assert parsed["energy_charge"] == pytest.approx(1674.50)
    assert parsed["fixed_charge"] == pytest.approx(50.00)
    assert parsed["total_amount"] == pytest.approx(1841.60)
