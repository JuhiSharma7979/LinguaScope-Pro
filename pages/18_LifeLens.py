import streamlit as st

from decision_tools import (
    prioritize_tasks,
    create_time_plan,
    create_study_plan,
    get_break_ideas,
    clean_shopping_list,
    compare_choices,
    get_small_goal,
    get_life_lens_advice,
)


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="LifeLens",
    page_icon="",
    layout="wide",
)


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown(
    """
    <style>

    .main-title {
        font-size: 3rem;
        font-weight: 800;
        text-align: center;
        margin-bottom: 0.2rem;
    }

    .subtitle {
        text-align: center;
        font-size: 1.15rem;
        opacity: 0.75;
        margin-bottom: 2rem;
    }

    .feature-card {
        padding: 1.3rem;
        border-radius: 18px;
        border: 1px solid rgba(128,128,128,0.25);
        margin-bottom: 1rem;
        min-height: 140px;
    }

    .feature-title {
        font-size: 1.15rem;
        font-weight: 700;
    }

    .result-card {
        padding: 1.5rem;
        border-radius: 18px;
        border: 1px solid rgba(128,128,128,0.3);
        margin-top: 1rem;
    }

    .big-result {
        font-size: 1.8rem;
        font-weight: 800;
    }

    .small-label {
        font-size: 0.85rem;
        opacity: 0.7;
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# HEADER
# ============================================================

st.markdown(
    '<div class="main-title"> LifeLens</div>',
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="subtitle">
    Your simple everyday decision and planning assistant
    </div>
    """,
    unsafe_allow_html=True,
)

st.info(
    " LifeLens uses simple rule-based suggestions. "
    "It does not know your personal life or make decisions for you."
)


# ============================================================
# FEATURE OVERVIEW
# ============================================================

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.markdown(
        """
        <div class="feature-card">
        <div class="feature-title"> Prioritize</div>
        Decide what to do first.
        </div>
        """,
        unsafe_allow_html=True,
    )

with col2:
    st.markdown(
        """
        <div class="feature-card">
        <div class="feature-title">⏰ Time Planner</div>
        Turn free time into a useful plan.
        </div>
        """,
        unsafe_allow_html=True,
    )

with col3:
    st.markdown(
        """
        <div class="feature-card">
        <div class="feature-title"> Study Planner</div>
        Create a simple study session.
        </div>
        """,
        unsafe_allow_html=True,
    )

with col4:
    st.markdown(
        """
        <div class="feature-card">
        <div class="feature-title"> Decisions</div>
        Compare different choices.
        </div>
        """,
        unsafe_allow_html=True,
    )


st.divider()


# ============================================================
# TABS
# ============================================================

tabs = st.tabs(
    [
        " What Should I Do?",
        "⏰ Time Planner",
        " Study Plan",
        " Break Ideas",
        " Shopping List",
        " Choose Between Options",
        " Small Goal",
        " Life Advice",
    ]
)


# ============================================================
# TAB 1 - WHAT SHOULD I DO?
# ============================================================

with tabs[0]:

    st.header(" What should I do first?")

    st.write(
        "Enter the tasks you need to complete. "
        "LifeLens will arrange them by estimated priority."
    )

    task_text = st.text_area(
        "Enter one task per line",
        placeholder=(
            "Submit assignment today\n"
            "Study Python\n"
            "Clean my room\n"
            "Go for a walk\n"
            "Watch a movie"
        ),
        height=180,
    )

    if st.button(
        " Prioritize My Tasks",
        use_container_width=True,
    ):

        tasks = [
            task.strip()
            for task in task_text.splitlines()
            if task.strip()
        ]

        if not tasks:

            st.warning("Please enter at least one task.")

        else:

            ordered = prioritize_tasks(tasks)

            st.success("Here is a suggested order:")

            for index, task in enumerate(ordered, start=1):

                if index == 1:
                    st.markdown(
                        f"###  {index}. {task}"
                    )
                elif index == 2:
                    st.markdown(
                        f"###  {index}. {task}"
                    )
                elif index == 3:
                    st.markdown(
                        f"###  {index}. {task}"
                    )
                else:
                    st.markdown(
                        f"**{index}. {task}**"
                    )


# ============================================================
# TAB 2 - TIME PLANNER
# ============================================================

with tabs[1]:

    st.header("⏰ Plan your available time")

    st.write(
        "Tell LifeLens how much free time you have "
        "and what you want to accomplish."
    )

    col1, col2 = st.columns(2)

    with col1:

        available_time = st.number_input(
            "How many minutes do you have?",
            min_value=10,
            max_value=1440,
            value=120,
            step=10,
        )

    with col2:

        time_tasks = st.text_area(
            "What do you want to do?",
            placeholder=(
                "Study Python\n"
                "Exercise\n"
                "Clean room"
            ),
            height=130,
        )

    if st.button(
        "⏰ Create My Plan",
        use_container_width=True,
    ):

        tasks = [
            task.strip()
            for task in time_tasks.splitlines()
            if task.strip()
        ]

        if not tasks:

            st.warning("Please enter at least one task.")

        else:

            plan = create_time_plan(
                tasks,
                available_time,
            )

            st.success("Your suggested plan:")

            for item in plan:

                priority = item["priority"]

                if priority == "High":
                    icon = ""
                elif priority == "Medium":
                    icon = ""
                else:
                    icon = ""

                st.markdown(
                    f"""
                    **{icon} {item['task']}**

                    Priority: **{priority}**

                    Suggested time: **{item['minutes']} minutes**
                    """
                )

                st.divider()


# ============================================================
# TAB 3 - STUDY PLAN
# ============================================================

with tabs[2]:

    st.header(" Create a study session")

    subject = st.text_input(
        "What do you want to study?",
        placeholder="Example: Python, DBMS, Machine Learning",
    )

    study_minutes = st.slider(
        "How much time do you have?",
        min_value=10,
        max_value=240,
        value=60,
        step=5,
    )

    if st.button(
        " Create Study Plan",
        use_container_width=True,
    ):

        if not subject.strip():

            st.warning("Please enter a subject.")

        else:

            plan = create_study_plan(
                subject,
                study_minutes,
            )

            st.success("Your study session:")

            for index, item in enumerate(plan, start=1):

                st.markdown(
                    f"""
                    ### {index}. {item['activity']}

                    ⏱️ **{item['minutes']} minutes**

                    {item['description']}
                    """
                )

                st.divider()


# ============================================================
# TAB 4 - BREAK IDEAS
# ============================================================

with tabs[3]:

    st.header(" Take a useful break")

    st.write(
        "If you have been studying or working for a while, "
        "try one of these small activities."
    )

    number_of_ideas = st.slider(
        "How many ideas do you want?",
        min_value=1,
        max_value=7,
        value=3,
    )

    if st.button(
        " Give Me Break Ideas",
        use_container_width=True,
    ):

        ideas = get_break_ideas(number_of_ideas)

        for idea in ideas:
            st.success(idea)


# ============================================================
# TAB 5 - SHOPPING LIST
# ============================================================

with tabs[4]:

    st.header(" Clean my shopping list")

    st.write(
        "Paste a messy shopping list and LifeLens "
        "will turn it into a clean checklist."
    )

    shopping_text = st.text_area(
        "Shopping list",
        placeholder=(
            "milk, bread, apples\n"
            "rice; shampoo; soap\n"
            "- toothpaste"
        ),
        height=180,
    )

    if st.button(
        " Create Checklist",
        use_container_width=True,
    ):

        if not shopping_text.strip():

            st.warning("Please enter your shopping list.")

        else:

            items = clean_shopping_list(
                shopping_text
            )

            st.success(
                f"{len(items)} items found."
            )

            for index, item in enumerate(items):

                st.checkbox(
                    item,
                    key=f"shopping_{index}",
                )


# ============================================================
# TAB 6 - CHOICE ASSISTANT
# ============================================================

with tabs[5]:

    st.header(" Help me choose")

    st.write(
        "Enter two or more options. "
        "LifeLens will give a simple keyword-based recommendation."
    )

    choices_text = st.text_area(
        "Enter one option per line",
        placeholder=(
            "Study Python\n"
            "Watch a movie\n"
            "Go for a walk"
        ),
        height=150,
    )

    if st.button(
        " Compare My Options",
        use_container_width=True,
    ):

        choices = [
            choice.strip()
            for choice in choices_text.splitlines()
            if choice.strip()
        ]

        if len(choices) < 2:

            st.warning(
                "Please enter at least two options."
            )

        else:

            result = compare_choices(choices)

            st.markdown(
                """
                <div class="result-card">
                <div class="small-label">
                SUGGESTED OPTION
                </div>
                <div class="big-result">
                """
                + result["recommended"]
                + """
                </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.subheader(" Ranking")

            for index, choice in enumerate(
                result["ranking"],
                start=1,
            ):

                score = result["scores"][choice]

                st.write(
                    f"**{index}. {choice}** — score: {score}"
                )

            st.caption(
                "This is only a simple rule-based suggestion. "
                "You should make the final decision yourself."
            )


# ============================================================
# TAB 7 - SMALL GOAL
# ============================================================

with tabs[6]:

    st.header(" Give me one small goal")

    st.write(
        "Sometimes the best way to start is with "
        "one very small action."
    )

    if st.button(
        " Give Me a Goal",
        use_container_width=True,
    ):

        goal = get_small_goal()

        st.markdown(
            f"""
            <div class="result-card">
            <div class="small-label">
            TODAY'S SMALL GOAL
            </div>
            <div class="big-result">
            {goal}
            </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.write(
            "You do not have to complete everything today. "
            "Just start with this one step."
        )


# ============================================================
# TAB 8 - LIFE ADVICE
# ============================================================

with tabs[7]:

    st.header(" I need a little direction")

    situations = [
        "I have limited time",
        "I feel overwhelmed",
        "I don't know what to study",
        "I need a break",
        "I am procrastinating",
    ]

    selected_situation = st.selectbox(
        "Choose your situation",
        situations,
    )

    if st.button(
        " Give Me Advice",
        use_container_width=True,
    ):

        advice = get_life_lens_advice(
            selected_situation
        )

        st.info(advice)


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    " LifeLens is part of LinguaScope — "
    "a collection of language, learning and everyday productivity tools."
)