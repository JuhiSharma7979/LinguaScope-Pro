
import streamlit as st
import pandas as pd
from datetime import date

from finance_tools import (
    EXPENSE_CATEGORIES,
    validate_expense,
    validate_budget,
    get_monthly_summary,
    get_category_summary,
    get_budget_status,
    expenses_to_csv,
)


st.set_page_config(
    page_title="Personal Expense Tracker",
    page_icon="",
    layout="wide",
)

st.title(" Personal Expense Tracker")
st.write(
    "Track daily spending, monitor your monthly budget, "
    "and understand your spending habits."
)

# Initialize session data
if "finance_expenses" not in st.session_state:
    st.session_state.finance_expenses = []

if "finance_monthly_budgets" not in st.session_state:
    st.session_state.finance_monthly_budgets = {}

today = date.today()
current_month = today.strftime("%Y-%m")

# Month and budget controls
st.subheader("Monthly Budget")

budget_month = st.date_input(
    "Choose a date in the month you want to review",
    value=today,
    key="finance_budget_month_picker",
)

selected_month = budget_month.strftime("%Y-%m")
budgets = st.session_state.finance_monthly_budgets

default_budget = budgets.get(selected_month, 5000.0)

budget_value = st.number_input(
    f"Budget for {selected_month}",
    min_value=0.0,
    value=float(default_budget),
    step=500.0,
    key=f"budget_input_{selected_month}",
)

if st.button("Save Monthly Budget"):
    try:
        validate_budget(budget_value)
        budgets[selected_month] = float(budget_value)
        st.success("Monthly budget saved.")
    except (TypeError, ValueError) as error:
        st.error(str(error))

# Get current budget after saving
monthly_budget = budgets.get(selected_month, float(budget_value))
expenses = st.session_state.finance_expenses

summary = get_monthly_summary(expenses, selected_month)
budget_status = get_budget_status(
    expenses, monthly_budget, selected_month
)

st.divider()
st.subheader(f"Overview for {selected_month}")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Spent", f"₹{summary['total_spent']:,.2f}")
col2.metric("Monthly Budget", f"₹{monthly_budget:,.2f}")
col3.metric("Budget Remaining", f"₹{budget_status['remaining']:,.2f}")
col4.metric("Transactions", summary["transaction_count"])

if monthly_budget > 0:
    progress = min(budget_status["percentage_used"] / 100, 1.0)
    st.progress(progress)
    st.caption(f"{budget_status['percentage_used']}% of your budget used")

if budget_status["over_budget"]:
    st.error(
        f"You are ₹{abs(budget_status['remaining']):,.2f} "
        "over your monthly budget."
    )
elif monthly_budget > 0:
    st.success("You are currently within your monthly budget.")
else:
    st.info("Set a budget above zero to track your spending limit.")

st.divider()

# Add a new expense
st.subheader("Add an Expense")

with st.form("add_expense_form", clear_on_submit=True):
    expense_description = st.text_input(
        "Expense description",
        placeholder="Example: Lunch, bus ticket, notebooks",
    )

    expense_amount = st.number_input(
        "Amount (₹)",
        min_value=0.0,
        value=0.0,
        step=10.0,
    )

    expense_category = st.selectbox(
        "Category",
        EXPENSE_CATEGORIES,
    )

    expense_date = st.date_input(
        "Expense date",
        value=today,
        max_value=today,
    )

    submitted = st.form_submit_button("Add Expense")

    if submitted:
        try:
            validate_expense(
                expense_description,
                expense_amount,
                expense_category,
            )

            st.session_state.finance_expenses.append({
                "date": expense_date.isoformat(),
                "description": expense_description.strip(),
                "category": expense_category,
                "amount": round(float(expense_amount), 2),
            })

            st.success("Expense added successfully.")
            st.rerun()

        except (TypeError, ValueError) as error:
            st.error(str(error))

st.divider()

# Category report
st.subheader("Spending by Category")

category_totals = get_category_summary(
    st.session_state.finance_expenses,
    selected_month,
)

if category_totals:
    category_df = pd.DataFrame(
        list(category_totals.items()),
        columns=["Category", "Amount (₹)"],
    )

    left, right = st.columns(2)

    with left:
        st.dataframe(
            category_df,
            use_container_width=True,
            hide_index=True,
        )

    with right:
        st.bar_chart(
            category_df.set_index("Category"),
            y="Amount (₹)",
        )
else:
    st.info("No expenses recorded for this month yet.")

st.divider()

# Full transaction history
st.subheader("Expense History")

all_expenses = st.session_state.finance_expenses

if all_expenses:
    history_df = pd.DataFrame(all_expenses)
    history_df["amount"] = history_df["amount"].map(
        lambda amount: round(float(amount), 2)
    )

    st.dataframe(
        history_df.sort_values("date", ascending=False),
        use_container_width=True,
        hide_index=True,
    )

    st.download_button(
        "Download All Expenses as CSV",
        data=expenses_to_csv(all_expenses),
        file_name="linguascope_expenses.csv",
        mime="text/csv",
    )

    st.subheader("Delete an Expense")

    options = list(range(len(all_expenses)))
    selected_index = st.selectbox(
        "Choose the expense to delete",
        options,
        format_func=lambda index: (
            f"{all_expenses[index]['date']} | "
            f"{all_expenses[index]['description']} | "
            f"₹{all_expenses[index]['amount']:.2f}"
        ),
    )

    if st.button("Delete Selected Expense", type="secondary"):
        st.session_state.finance_expenses.pop(selected_index)
        st.success("Expense deleted.")
        st.rerun()

    if st.button("Delete All Expenses", type="secondary"):
        st.session_state.finance_expenses = []
        st.warning("All expense records in this session were deleted.")
        st.rerun()

else:
    st.info("Your expense history will appear here after you add an expense.")

st.caption(
    "Privacy note: this version keeps records in Streamlit session memory. "
    "Records may disappear when the session resets. Download the CSV to "
    "keep a copy. No bank account is connected."
)