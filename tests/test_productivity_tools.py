
import pytest

from productivity_tools import (
    validate_task,
    get_task_summary,
    get_habit_summary,
    tasks_to_csv,
)


def test_valid_task():
    assert validate_task("Finish assignment", "High") is True


def test_empty_task_title():
    with pytest.raises(ValueError):
        validate_task("   ", "Medium")


def test_invalid_priority():
    with pytest.raises(ValueError):
        validate_task("Study Python", "Urgent")


def test_task_summary():
    tasks = [
        {
            "title": "Task 1",
            "priority": "High",
            "due_date": "2026-10-05",
            "completed": True,
        },
        {
            "title": "Task 2",
            "priority": "Medium",
            "due_date": "2026-10-04",
            "completed": False,
        },
        {
            "title": "Task 3",
            "priority": "Low",
            "due_date": "2026-10-06",
            "completed": False,
        },
    ]

    result = get_task_summary(tasks, "2026-10-05")

    assert result["total"] == 3
    assert result["completed"] == 1
    assert result["pending"] == 2
    assert result["overdue"] == 1
    assert result["completion_rate"] == 33.3


def test_empty_task_summary():
    result = get_task_summary([], "2026-10-05")

    assert result["total"] == 0
    assert result["completed"] == 0
    assert result["pending"] == 0
    assert result["overdue"] == 0
    assert result["completion_rate"] == 0


def test_habit_summary():
    habits = [
        {"name": "Read", "done": True},
        {"name": "Code", "done": False},
    ]

    result = get_habit_summary(habits)

    assert result["total"] == 2
    assert result["completed"] == 1
    assert result["remaining"] == 1
    assert result["percentage"] == 50


def test_empty_habit_summary():
    result = get_habit_summary([])

    assert result["total"] == 0
    assert result["completed"] == 0
    assert result["remaining"] == 0
    assert result["percentage"] == 0


def test_csv_export():
    tasks = [
        {
            "title": "Study Python",
            "priority": "High",
            "due_date": "2026-10-05",
            "completed": False,
        }
    ]

    csv_text = tasks_to_csv(tasks)

    assert "title,priority,due_date,completed" in csv_text
    assert "Study Python" in csv_text
    assert "High" in csv_text


def test_non_string_task_title():
    with pytest.raises(TypeError):
        validate_task(None, "High")