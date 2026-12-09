import pytest

from daily_life_tools import (
    calculate_day_score,
    get_goal_summary,
    get_daily_message,
    validate_goal,
    create_goal,
)


def test_valid_goal():

    assert validate_goal(
        "Study Python"
    ) is True


def test_empty_goal():

    with pytest.raises(ValueError):

        validate_goal("")


def test_non_text_goal():

    with pytest.raises(TypeError):

        validate_goal(123)


def test_create_goal():

    goal = create_goal("Read a book")

    assert goal["title"] == "Read a book"

    assert goal["completed"] is False


def test_day_score():

    goals = [
        {
            "title": "Study",
            "completed": True,
        },
        {
            "title": "Exercise",
            "completed": False,
        },
    ]

    assert calculate_day_score(goals) == 50


def test_all_goals_completed():

    goals = [
        {
            "title": "Study",
            "completed": True,
        },
        {
            "title": "Exercise",
            "completed": True,
        },
    ]

    assert calculate_day_score(goals) == 100


def test_empty_goals():

    assert calculate_day_score([]) == 0


def test_goal_summary():

    goals = [
        {
            "title": "Study",
            "completed": True,
        },
        {
            "title": "Exercise",
            "completed": False,
        },
        {
            "title": "Read",
            "completed": True,
        },
    ]

    result = get_goal_summary(goals)

    assert result["total"] == 3
    assert result["completed"] == 2
    assert result["pending"] == 1
    assert result["percentage"] == 67


def test_daily_message():

    assert "Amazing" in get_daily_message(100)

    assert "Excellent" in get_daily_message(75)

    assert "Good progress" in get_daily_message(50)

    assert "step" in get_daily_message(10)

    assert "waiting" in get_daily_message(0)