
from datetime import date

import streamlit as st

from productivity_tools import (
    validate_task,
    get_task_summary,
    get_habit_summary,
    tasks_to_csv,
)

st.set_page_config(
    page_title="Daily Planner | LinguaScope",
    page_icon="",
    layout="wide",
)

# Initialize session data.
# Tasks and habits stay available while this Streamlit session is active.
if "planner_tasks" not in st.session_state:
    st.session_state.planner_tasks = []

if "planner_habits" not in st.session_state:
    st.session_state.planner_habits = []

st.title(" Personal Productivity Planner")
st.write(
    "Organize your daily work, manage deadlines, and build useful habits."
)

st.caption(f"Today's date: {date.today().strftime('%d %B %Y')}")

tasks = st.session_state.planner_tasks
habits = st.session_state.planner_habits

summary = get_task_summary(tasks, date.today().isoformat())
habit_summary = get_habit_summary(habits)

# Overview dashboard
st.subheader(" Your Progress Today")

col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Tasks", summary["total"])
col2.metric("Completed", summary["completed"])
col3.metric("Pending", summary["pending"])
col4.metric("Overdue", summary["overdue"])

st.progress(summary["completion_rate"] / 100)
st.caption(f"Task completion: {summary['completion_rate']}%")

if summary["overdue"] > 0:
    st.warning("You have overdue tasks. Review their deadlines below.")
elif summary["total"] > 0 and summary["pending"] == 0:
    st.success("Great work! All your tasks are completed.")

st.divider()

task_tab, habit_tab, export_tab = st.tabs(
    [" Daily Tasks", " Habit Tracker", " Export & Reports"]
)

# ---------------------------------------------------------
# DAILY TASKS
# ---------------------------------------------------------
with task_tab:
    st.subheader("Add a New Task")

    with st.form("add_task_form", clear_on_submit=True):
        title = st.text_input(
            "Task name",
            placeholder="Example: Complete machine learning assignment",
        )

        col_a, col_b = st.columns(2)

        with col_a:
            priority = st.selectbox(
                "Priority",
                ["High", "Medium", "Low"],
                index=1,
            )

        with col_b:
            due_date = st.date_input(
                "Deadline",
                value=date.today(),
            )

        add_task = st.form_submit_button(" Add Task")

    if add_task:
        try:
            validate_task(title, priority)

            st.session_state.planner_tasks.append({
                "title": title.strip(),
                "priority": priority,
                "due_date": due_date.isoformat(),
                "completed": False,
            })

            st.success("Task added successfully!")
            st.rerun()

        except (ValueError, TypeError) as error:
            st.error(str(error))

    st.divider()
    st.subheader("Your Task List")

    filter_option = st.selectbox(
        "Filter tasks",
        ["All Tasks", "Pending", "Completed", "Overdue"],
    )

    today_string = date.today().isoformat()

    visible_tasks = []

    for index, task in enumerate(st.session_state.planner_tasks):
        is_overdue = (
            not task["completed"]
            and task["due_date"] < today_string
        )

        if filter_option == "Pending" and task["completed"]:
            continue
        if filter_option == "Completed" and not task["completed"]:
            continue
        if filter_option == "Overdue" and not is_overdue:
            continue

        visible_tasks.append((index, task, is_overdue))

    if not visible_tasks:
        st.info("No tasks found for this filter. Add a task above!")

    for index, task, is_overdue in visible_tasks:
        with st.container(border=True):
            check_col, detail_col, delete_col = st.columns(
                [0.6, 4, 1]
            )

            with check_col:
                completed_now = st.checkbox(
                    "Done",
                    value=task["completed"],
                    key=f"task_done_{index}",
                    label_visibility="collapsed",
                )

            # Update completion status when the checkbox changes.
            task["completed"] = completed_now

            with detail_col:
                if task["completed"]:
                    st.markdown(f"~~**{task['title']}**~~")
                    st.caption("Completed")
                else:
                    st.markdown(f"**{task['title']}**")

                priority_label = f"Priority: {task['priority']}"
                deadline_label = f"Deadline: {task['due_date']}"

                st.caption(f"{priority_label}  |  {deadline_label}")

                if is_overdue and not task["completed"]:
                    st.error("Deadline has passed.")

            with delete_col:
                if st.button("️", key=f"delete_task_{index}"):
                    st.session_state.planner_tasks.pop(index)
                    st.rerun()

    st.caption(
        "Task and habit data currently stays in the active Streamlit session. "
        "Download a CSV backup from the Export & Reports tab."
    )

# ---------------------------------------------------------
# HABIT TRACKER
# ---------------------------------------------------------
with habit_tab:
    st.subheader("Build Better Daily Habits")

    with st.form("add_habit_form", clear_on_submit=True):
        habit_name = st.text_input(
            "New habit",
            placeholder="Example: Practise coding for 30 minutes",
        )

        add_habit = st.form_submit_button(" Add Habit")

    if add_habit:
        if not habit_name.strip():
            st.warning("Please enter a habit name.")
        elif any(
            habit["name"].casefold() == habit_name.strip().casefold()
            for habit in st.session_state.planner_habits
        ):
            st.warning("This habit is already in your list.")
        else:
            st.session_state.planner_habits.append({
                "name": habit_name.strip(),
                "done": False,
            })
            st.success("Habit added!")
            st.rerun()

    st.divider()

    habits = st.session_state.planner_habits
    habit_summary = get_habit_summary(habits)

    habit_col1, habit_col2, habit_col3 = st.columns(3)
    habit_col1.metric("Habits", habit_summary["total"])
    habit_col2.metric("Completed Today", habit_summary["completed"])
    habit_col3.metric("Progress", f"{habit_summary['percentage']}%")

    st.progress(habit_summary["percentage"] / 100)

    if not habits:
        st.info(
            "Add habits such as reading, vocabulary revision, coding, "
            "exercise, or drinking enough water."
        )

    for index, habit in enumerate(habits):
        col_name, col_delete = st.columns([5, 1])

        with col_name:
            habit["done"] = st.checkbox(
                habit["name"],
                value=habit["done"],
                key=f"habit_done_{index}",
            )

        with col_delete:
            if st.button("Remove", key=f"delete_habit_{index}"):
                st.session_state.planner_habits.pop(index)
                st.rerun()

    if habits and habit_summary["completed"] == habit_summary["total"]:
        st.success("Wonderful! You completed all your habits for this session.")

    if st.button("Reset Today's Habit Checkboxes"):
        for habit in st.session_state.planner_habits:
            habit["done"] = False
        st.rerun()

    st.caption(
        "Habit checkmarks are session-based and are not yet saved by date. "
        "Use this page as a simple daily checklist."
    )

# ---------------------------------------------------------
# EXPORTS
# ---------------------------------------------------------
with export_tab:
    st.subheader("Download Your Planner Data")

    st.write(
        "Save a copy of your tasks so you can keep a record or open it "
        "in Excel."
    )

    st.download_button(
        " Download Tasks as CSV",
        data=tasks_to_csv(st.session_state.planner_tasks),
        file_name=f"linguascope_tasks_{date.today().isoformat()}.csv",
        mime="text/csv",
    )

    st.divider()
    st.subheader("Summary Report")

    latest_summary = get_task_summary(
        st.session_state.planner_tasks,
        date.today().isoformat(),
    )

    latest_habits = get_habit_summary(
        st.session_state.planner_habits
    )

    st.write(f"- Total tasks: {latest_summary['total']}")
    st.write(f"- Completed tasks: {latest_summary['completed']}")
    st.write(f"- Pending tasks: {latest_summary['pending']}")
    st.write(f"- Overdue tasks: {latest_summary['overdue']}")
    st.write(f"- Task completion: {latest_summary['completion_rate']}%")
    st.write(f"- Habits completed: {latest_habits['completed']}")
    st.write(f"- Total habits: {latest_habits['total']}")

st.divider()
st.caption("LinguaScope | Personal Productivity Planner")