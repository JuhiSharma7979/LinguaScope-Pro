import random
import streamlit as st

from daily_life_tools import (
    MOTIVATIONAL_MESSAGES,
    calculate_day_score,
    get_goal_summary,
    get_daily_message,
    create_goal,
)


st.set_page_config(
    page_title="LinguaLife",
    page_icon="",
    layout="wide",
)


# ============================================================
# SESSION DATA
# ============================================================

if "daily_goals" not in st.session_state:
    st.session_state.daily_goals = []

if "daily_mood" not in st.session_state:
    st.session_state.daily_mood = " Happy"

if "daily_energy" not in st.session_state:
    st.session_state.daily_energy = 3


goals = st.session_state.daily_goals


# ============================================================
# HEADER
# ============================================================

st.title(" LinguaLife")

st.markdown(
    """
    ### Your little dashboard for a better day.

    Plan your goals, check your mood, track your progress,
    and get a little motivation — all in one place.
    """
)


st.divider()


# ============================================================
# DAILY CHECK-IN
# ============================================================

st.subheader(" How is your day going?")


col1, col2, col3 = st.columns(3)


with col1:

    mood = st.selectbox(
        "Your mood",
        [
            " Happy",
            " Excited",
            " Calm",
            " Normal",
            " Worried",
            " Tired",
        ],
        index=[
            " Happy",
            " Excited",
            " Calm",
            " Normal",
            " Worried",
            " Tired",
        ].index(st.session_state.daily_mood),
    )

    st.session_state.daily_mood = mood


with col2:

    energy = st.slider(
        "Energy level",
        min_value=1,
        max_value=5,
        value=st.session_state.daily_energy,
    )

    st.session_state.daily_energy = energy


with col3:

    st.info(
        " You don't need a perfect day. "
        "You only need a meaningful one."
    )


st.divider()


# ============================================================
# TODAY'S GOALS
# ============================================================

st.subheader(" Today's Goals")


goal_col1, goal_col2 = st.columns([3, 1])


with goal_col1:

    new_goal = st.text_input(
        "What do you want to accomplish?",
        placeholder="Example: Study DSA for 1 hour",
    )


with goal_col2:

    st.write("")

    if st.button(
        " Add Goal",
        use_container_width=True,
    ):

        try:

            goal = create_goal(new_goal)

            st.session_state.daily_goals.append(goal)

            st.success("Goal added!")

            st.rerun()

        except ValueError as error:

            st.error(str(error))


# ============================================================
# DISPLAY GOALS
# ============================================================

if goals:

    for index, goal in enumerate(goals):

        goal_col1, goal_col2, goal_col3 = st.columns(
            [0.7, 4, 1]
        )


        with goal_col1:

            completed = st.checkbox(
                "Done",
                value=goal["completed"],
                key=f"goal_checkbox_{index}",
                label_visibility="collapsed",
            )

            goal["completed"] = completed


        with goal_col2:

            if completed:

                st.markdown(
                    f"~~{goal['title']}~~"
                )

            else:

                st.write(
                    f" {goal['title']}"
                )


        with goal_col3:

            if st.button(
                "️",
                key=f"delete_goal_{index}",
            ):

                st.session_state.daily_goals.pop(index)

                st.rerun()

else:

    st.info(
        "You don't have any goals yet. "
        "Add your first goal above!"
    )


st.divider()


# ============================================================
# PROGRESS DASHBOARD
# ============================================================

summary = get_goal_summary(goals)

score = calculate_day_score(goals)


st.subheader(" Your Day")


metric1, metric2, metric3, metric4 = st.columns(4)


with metric1:

    st.metric(
        "Goals",
        summary["total"],
    )


with metric2:

    st.metric(
        "Completed",
        summary["completed"],
    )


with metric3:

    st.metric(
        "Remaining",
        summary["pending"],
    )


with metric4:

    st.metric(
        "Day Score",
        f"{score}%",
    )


st.progress(score / 100 if score else 0)


st.success(
    get_daily_message(score)
)


st.divider()


# ============================================================
# MOTIVATION
# ============================================================

st.subheader(" A Little Motivation")


message_col1, message_col2 = st.columns(
    [4, 1]
)


with message_col1:

    st.markdown(
        f"""
        ### “{random.choice(MOTIVATIONAL_MESSAGES)}”
        """
    )


with message_col2:

    if st.button(" New Quote"):

        st.rerun()


st.divider()


# ============================================================
# QUICK ACTIONS
# ============================================================

st.subheader(" Quick Actions")


action1, action2, action3, action4 = st.columns(4)


with action1:

    st.markdown(
        """
        ###  Study

        Focus on one topic today.
        """
    )


with action2:

    st.markdown(
        """
        ###  Hydrate

        Remember to drink water.
        """
    )


with action3:

    st.markdown(
        """
        ###  Move

        Take a short walk or stretch.
        """
    )


with action4:

    st.markdown(
        """
        ###  Break

        Give your mind some rest.
        """
    )


st.divider()


# ============================================================
# DAILY REFLECTION
# ============================================================

st.subheader(" End-of-Day Reflection")


reflection = st.text_area(
    "What went well today?",
    placeholder=(
        "Write something you are proud of, "
        "something you learned, or something "
        "you want to improve tomorrow..."
    ),
    height=120,
)


if st.button(" Save Reflection"):

    if reflection.strip():

        st.session_state.daily_reflection = reflection.strip()

        st.success(
            "Your reflection has been saved for this session. ️"
        )

    else:

        st.warning(
            "Write something before saving your reflection."
        )


if "daily_reflection" in st.session_state:

    st.caption("Your reflection:")

    st.write(
        st.session_state.daily_reflection
    )


st.divider()


# ============================================================
# FOOTER
# ============================================================

st.caption(
    " LinguaLife — Plan less. Focus more. Live better."
)