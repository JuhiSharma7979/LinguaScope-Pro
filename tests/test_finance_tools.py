
import pytest

from finance_tools import (
    EXPENSE_CATEGORIES,
    validate_expense,
    validate_budget,
    get_monthly_summary,
    get_category_summary,
    get_budget_status,
    expenses_to_csv,
)


SAMPLE_EXPENSES = [
    {
        "date": "2026-10-01",
        "description": "Lunch",
        "category": "Food",
        "amount": 150.0,
    },
    {
        "date": "2026-10-02",
        "description": "Bus",
        "category": "Transport",
        "amount": 50.0,
    },
    {
        "date": "2026-09-30",
        "description": "Notebook",
        "category": "Education",
        "amount": 100.0,
    },
]


def test_valid_expense():
    assert validate_expense("Lunch", 150, "Food") is True


def test_empty_description():
    with pytest.raises(ValueError):
        validate_expense(" ", 100, "Food")


def test_zero_amount():
    with pytest.raises(ValueError):
        validate_expense("Lunch", 0, "Food")


def test_invalid_category():
    with pytest.raises(ValueError):
        validate_expense("Lunch", 100, "Invalid")


def test_invalid_amount_type():
    with pytest.raises(TypeError):
        validate_expense("Lunch", "abc", "Food")


def test_valid_budget():
    assert validate_budget(5000) is True
    assert validate_budget(0) is True


def test_negative_budget():
    with pytest.raises(ValueError):
        validate_budget(-100)


def test_monthly_summary():
    result = get_monthly_summary(SAMPLE_EXPENSES, "2026-10")

    assert result["transaction_count"] == 2
    assert result["total_spent"] == 200.0
    assert result["average_expense"] == 100.0


def test_empty_month_summary():
    result = get_monthly_summary([], "2026-10")

    assert result["transaction_count"] == 0
    assert result["total_spent"] == 0
    assert result["average_expense"] == 0


def test_category_summary():
    result = get_category_summary(SAMPLE_EXPENSES, "2026-10")

    assert result["Food"] == 150.0
    assert result["Transport"] == 50.0
    assert "Education" not in result


def test_budget_status():
    result = get_budget_status(SAMPLE_EXPENSES, 500, "2026-10")

    assert result["spent"] == 200.0
    assert result["remaining"] == 300.0
    assert result["percentage_used"] == 40.0
    assert result["over_budget"] is False


def test_over_budget():
    result = get_budget_status(SAMPLE_EXPENSES, 100, "2026-10")

    assert result["over_budget"] is True
    assert result["remaining"] == -100.0


def test_csv_export():
    result = expenses_to_csv(SAMPLE_EXPENSES)

    assert "date,description,category,amount" in result
    assert "Lunch" in result
    assert "Transport" in result


def test_all_categories_exist():
    assert "Food" in EXPENSE_CATEGORIES
    assert "Education" in EXPENSE_CATEGORIES