"""
tests/test_prediction_service.py
----------------------------------
Basic unit tests for the prediction service and schema validation.
Run with: pytest tests/ -v
"""

import pytest
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from backend.api.schemas.prediction_schema import CustomerInput


# ─── Schema Validation Tests ─────────────────────────────────────────────────

VALID_CUSTOMER = {
    "customer_id": "TEST-001",
    "gender": "Male",
    "senior_citizen": 0,
    "partner": "Yes",
    "dependents": "No",
    "tenure": 12,
    "contract": "Month-to-month",
    "paperless_billing": "Yes",
    "payment_method": "Electronic check",
    "phone_service": "Yes",
    "multiple_lines": "No",
    "internet_service": "Fiber optic",
    "online_security": "No",
    "online_backup": "No",
    "device_protection": "No",
    "tech_support": "No",
    "streaming_tv": "Yes",
    "streaming_movies": "Yes",
    "monthly_charges": 79.85,
    "total_charges": 958.20,
}


def test_valid_customer_input():
    """Valid data should parse without errors."""
    customer = CustomerInput(**VALID_CUSTOMER)
    assert customer.gender == "Male"
    assert customer.tenure == 12
    assert customer.monthly_charges == 79.85


def test_invalid_gender():
    """Invalid gender should raise a validation error."""
    from pydantic import ValidationError
    bad_data = {**VALID_CUSTOMER, "gender": "Unknown"}
    with pytest.raises(ValidationError):
        CustomerInput(**bad_data)


def test_invalid_contract():
    """Invalid contract type should raise a validation error."""
    from pydantic import ValidationError
    bad_data = {**VALID_CUSTOMER, "contract": "Daily"}
    with pytest.raises(ValidationError):
        CustomerInput(**bad_data)


def test_negative_tenure():
    """Negative tenure should raise a validation error."""
    from pydantic import ValidationError
    bad_data = {**VALID_CUSTOMER, "tenure": -5}
    with pytest.raises(ValidationError):
        CustomerInput(**bad_data)


def test_senior_citizen_validation():
    """SeniorCitizen must be 0 or 1."""
    from pydantic import ValidationError
    bad_data = {**VALID_CUSTOMER, "senior_citizen": 2}
    with pytest.raises(ValidationError):
        CustomerInput(**bad_data)


def test_optional_customer_id():
    """customer_id should be optional (None)."""
    data = {**VALID_CUSTOMER}
    del data["customer_id"]
    customer = CustomerInput(**data)
    assert customer.customer_id is None
