import random
import streamlit as st

from lifeboard_tools import (
    get_day_greeting,
    get_today,
    calculate_task_progress,
    calculate_water_progress,
    calculate_day_score,
    get_day_message,
    add_water,
    remove_water,
    create_quick_task,
)


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="LifeBoard",
    page_icon="",
    layout="wide",
)


# ============================================================
# CUSTOM DESIGN
# ============================================================

st.markdown(
    """
    <style>

    .main-title {
        font-size: 48px;
        font-weight: 800;
        margin-bottom: 0px;
    }

    .subtitle {
        font-size: 18px;
        opacity: 0.7;
        margin-bottom: 25px;
    }

    .card {
        padding: 22px;
        border-radius: 20px;
        border: 1px solid rgba(128,128,128,0.25);
        margin-bottom: 15px;
        min-height: 130px;
    }

    .card-title {
        font-size: 17px;
        font-weight: 700;
        margin-bottom: 8px;
    }

    .big-number {
        font-size: 32px;
        font-weight: 800;
    }

    .small-text {
        font-size: 14px;
        opacity: 0.7;
    }

    .quote {
        font-size: 24px;
        font-weight: 600;
        padding: 25px;
        border-radius: 20px;
        border: 1px solid rgba(128,128,128,0.25);
        text-align: center;
        margin-top: 10px;
        margin-bottom: 25px;
    }

    .section-title {
        font-size: 26px;
        font-weight: 750;
        margin-top: 15px;
        margin-bottom: 15px;
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# SESSION STATE
# ============================================================

if "lifeboard_tasks" not in st.session_state:
    st.session_state.lifeboard_tasks = []

if "lifeboard_water" not in st.session_state:
    st.session_state.lifeboard_water = 0

if "lifeboard_water_target" not in st.session_state:
    st.session_state.lifeboard_water_target = 8

if "lifeboard_study" not in st.session_state:
    st.session_state.lifeboard_study = False

if "lifeboard_journal" not in st.session_state:
    st.session_state.lifeboard_journal = ""

if "lifeboard_quote" not in st.session_state:
    st.session_state.lifeboard_quote = (
        "Small steps every day create big results. "
    )


# ============================================================
# VARIABLES
# ============================================================

tasks = st.session_state.lifeboard_tasks

water = st.session_state.lifeboard_water

water_target = st.session_state.lifeboard_water_target

study_done = st.session_state.lifeboard_study

journal = st.session_state.lifeboard_journal


# ============================================================
# HEADER
# ============================================================

st.markdown(
    f'<div class="main-title">{get_day_greeting()}</div>',
    unsafe_allow_html=True,
)

st.markdown(
    f'<div class="subtitle">{get_today()}</div>',
    unsafe_allow_html=True,
)


st.markdown(
    """
    <div class="subtitle">
     Welcome to your personal LifeBoard — one place for your day.
    </div>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# TOP STATISTICS
# ============================================================

task_progress = calculate_task_progress(tasks)

water_progress = calculate_water_progress(
    water,
    water_target,
)

day_score = calculate_day_score(
    task_progress,
    water_progress,
    study_done,
    bool(journal.strip()),
)


col1, col2, col3, col4 = st.columns(4)


with col1:

    st.markdown(
        f"""
        <div class="card">
            <div class="card-title"> Tasks</div>
            <div class="big-number">{task_progress}%</div>
            <div class="small-text">completed</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


with col2:

    st.markdown(
        f"""
        <div class="card">
            <div class="card-title"> Water</div>
            <div class="big-number">
                {water}/{water_target}
            </div>
            <div class="small-text">glasses</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


with col3:

    st.markdown(
        f"""
        <div class="card">
            <div class="card-title"> Study</div>
            <div class="big-number">
                {"" if study_done else "—"}
            </div>
            <div class="small-text">
                {"completed" if study_done else "not completed"}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


with col4:

    st.markdown(
        f"""
        <div class="card">
            <div class="card-title"> Day Score</div>
            <div class="big-number">{day_score}%</div>
            <div class="small-text">overall progress</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


st.progress(day_score / 100)


st.success(
    get_day_message(day_score)
)


# ============================================================
# MOTIVATIONAL QUOTE
# ============================================================

st.markdown(
    '<div class="section-title"> Your Thought for Today</div>',
    unsafe_allow_html=True,
)


st.markdown(
    f"""
    <div class="quote">
    “{st.session_state.lifeboard_quote}”
    </div>
    """,
    unsafe_allow_html=True,
)


if st.button(" Give Me Another Thought"):

    quotes = [
        "Small steps every day create big results. ",
        "You are capable of more than you think. ",
        "Focus on progress, not perfection. ",
        "One good decision can change your entire day. ",
        "Do something today your future self will thank you for. ️",
        "Consistency beats intensity. ",
        "Start now. Improve later. ",
    ]

    st.session_state.lifeboard_quote = random.choice(
        quotes
    )

    st.rerun()


# ============================================================
# DAILY TASKS
# ============================================================

st.markdown(
    '<div class="section-title"> Today\'s Tasks</div>',
    unsafe_allow_html=True,
)


task_input_col, task_button_col = st.columns(
    [4, 1]
)


with task_input_col:

    task_title = st.text_input(
        "Add a task",
        placeholder="Example: Finish ML assignment",
        label_visibility="collapsed",
    )


with task_button_col:

    if st.button(
        " Add",
        use_container_width=True,
    ):

        try:

            task = create_quick_task(task_title)

            st.session_state.lifeboard_tasks.append(task)

            st.rerun()

        except (TypeError, ValueError) as error:

            st.error(str(error))


if tasks:

    for index, task in enumerate(tasks):

        completed = st.checkbox(
            task["title"],
            value=task["completed"],
            key=f"life_task_{index}",
        )

        task["completed"] = completed

        if completed:

            st.caption(" Completed")


else:

    st.info(
        "No tasks yet. Add something important for today."
    )


st.divider()


# ============================================================
# WATER TRACKER
# ============================================================

st.markdown(
    '<div class="section-title"> Hydration</div>',
    unsafe_allow_html=True,
)


water_col1, water_col2, water_col3 = st.columns(3)


with water_col1:

    st.metric(
        "Glasses",
        f"{water}/{water_target}",
    )


with water_col2:

    if st.button(" Drink Water"):

        st.session_state.lifeboard_water = add_water(
            water,
            water_target,
        )

        st.rerun()


with water_col3:

    if st.button("↩️ Undo"):

        st.session_state.lifeboard_water = remove_water(
            water
        )

        st.rerun()


st.progress(
    water_progress / 100
)


water_target_input = st.slider(
    "Daily water target",
    min_value=1,
    max_value=15,
    value=water_target,
)


st.session_state.lifeboard_water_target = water_target_input


# ============================================================
# STUDY / FOCUS
# ============================================================

st.markdown(
    '<div class="section-title"> Focus Session</div>',
    unsafe_allow_html=True,
)


study_col1, study_col2 = st.columns(2)


with study_col1:

    study_checked = st.checkbox(
        "I completed my main study/focus session today.",
        value=study_done,
    )

    st.session_state.lifeboard_study = study_checked


with study_col2:

    if study_checked:

        st.success(
            "Great! Your main focus session is complete. "
        )

    else:

        st.info(
            "Choose one important thing and focus on it."
        )


# ============================================================
# JOURNAL
# ============================================================

st.markdown(
    '<div class="section-title"> Daily Reflection</div>',
    unsafe_allow_html=True,
)


journal_text = st.text_area(
    "What happened today?",
    value=journal,
    placeholder=(
        "Write one thing you learned, "
        "one thing you enjoyed, or something "
        "you want to improve..."
    ),
    height=150,
)


st.session_state.lifeboard_journal = journal_text


if journal_text.strip():

    st.success(
        "Your daily reflection is ready. ️"
    )


# ============================================================
# FINAL SCORE
# ============================================================

st.divider()

st.markdown(
    '<div class="section-title"> Your LifeBoard Score</div>',
    unsafe_allow_html=True,
)


st.progress(day_score / 100)


st.markdown(
    f"""
    <div class="quote">
        <div class="big-number">{day_score}%</div>
        <div class="small-text">
            You don't need a perfect day.
            You just need a day that moves you forward.
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


st.caption(
    " LifeBoard is a personal productivity and "
    "well-being dashboard. It does not provide medical advice."
)