import pytest

from lifeboard_tools import (
    calculate_task_progress,
    calculate_water_progress,
    calculate_day_score,
    get_day_message,
    create_quick_task,
)


def test_task_progress():

    tasks = [
        {"completed": True},
        {"completed": False},
        {"completed": True},
        {"completed": False},
    ]

    assert calculate_task_progress(tasks) == 50


def test_empty_task_progress():

    assert calculate_task_progress([]) == 0


def test_water_progress():

    assert calculate_water_progress(4, 8) == 50


def test_water_cannot_exceed_100():

    assert calculate_water_progress(12, 8) == 100


def test_day_score():

    score = calculate_day_score(
        task_progress=100,
        water_progress=100,
        study_completed=True,
        journal_written=True,
    )

    assert score == 100


def test_zero_day_score():

    score = calculate_day_score(
        task_progress=0,
        water_progress=0,
        study_completed=False,
        journal_written=False,
    )

    assert score == 0


def test_day_messages():

    assert "Outstanding" in get_day_message(95)

    assert "Excellent" in get_day_message(80)

    assert "Good" in get_day_message(60)

    assert "started" in get_day_message(20)

    assert "opportunity" in get_day_message(0)


def test_create_task():

    task = create_quick_task(
        "Complete assignment"
    )

    assert task["title"] == "Complete assignment"

    assert task["completed"] is False


def test_empty_task():

    with pytest.raises(ValueError):

        create_quick_task("")


def test_invalid_task():

    with pytest.raises(TypeError):

        create_quick_task(123)