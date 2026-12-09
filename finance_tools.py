
import csv
from io import StringIO
from collections import defaultdict
from datetime import date


EXPENSE_CATEGORIES = [
    "Food",
    "Transport",
    "Education",
    "Shopping",
    "Bills",
    "Health",
    "Entertainment",
    "Other",
]


def validate_expense(description, amount, category):
    """Validate an expense before saving it."""
    if not isinstance(description, str) or not description.strip():
        raise ValueError("Please enter an expense description.")

    if isinstance(amount, bool) or not isinstance(amount, (int, float)):
        raise TypeError("Amount must be a number.")

    if amount <= 0:
        raise ValueError("Amount must be greater than zero.")

    if category not in EXPENSE_CATEGORIES:
        raise ValueError("Please select a valid expense category.")

    return True


def get_monthly_summary(expenses, month):
    """
    Summarize expenses for a month.
    month must be in YYYY-MM format.
    """
    monthly_expenses = [
        item for item in expenses
        if str(item.get("date", "")).startswith(month)
    ]

    total = round(
        sum(float(item.get("amount", 0)) for item in monthly_expenses), 2
    )

    return {
        "transaction_count": len(monthly_expenses),
        "total_spent": total,
        "average_expense": round(
            total / len(monthly_expenses), 2
        ) if monthly_expenses else 0,
    }


def get_category_summary(expenses, month=None):
    """Calculate total spending for each category."""
    totals = defaultdict(float)

    for item in expenses:
        if month and not str(item.get("date", "")).startswith(month):
            continue

        category = item.get("category", "Other")
        totals[category] += float(item.get("amount", 0))

    return {
        category: round(amount, 2)
        for category, amount in sorted(
            totals.items(), key=lambda pair: pair[1], reverse=True
        )
    }


def get_budget_status(expenses, budget, month):
    """Calculate remaining budget and percentage used."""
    summary = get_monthly_summary(expenses, month)
    spent = summary["total_spent"]
    remaining = round(budget - spent, 2)

    percentage_used = round((spent / budget) * 100, 1) if budget > 0 else 0

    return {
        "budget": round(budget, 2),
        "spent": spent,
        "remaining": remaining,
        "percentage_used": percentage_used,
        "over_budget": spent > budget,
    }


def expenses_to_csv(expenses):
    """Convert expense records into downloadable CSV text."""
    output = StringIO()
    fields = ["date", "description", "category", "amount"]

    writer = csv.DictWriter(output, fieldnames=fields)
    writer.writeheader()

    for item in expenses:
        writer.writerow({
            "date": item.get("date", ""),
            "description": item.get("description", ""),
            "category": item.get("category", "Other"),
            "amount": item.get("amount", 0),
        })

    return output.getvalue()


def validate_budget(budget):
    """Check that a budget is a valid non-negative number."""
    if isinstance(budget, bool) or not isinstance(budget, (int, float)):
        raise TypeError("Budget must be a number.")

    if budget < 0:
        raise ValueError("Budget cannot be negative.")

    return True