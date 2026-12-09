
import csv
from io import StringIO


VALID_PRIORITIES = {"Low", "Medium", "High"}


def validate_task(title, priority):
    """Validate a task before it is saved."""
    if not isinstance(title, str):
        raise TypeError("Task title must be text.")

    if not title.strip():
        raise ValueError("Please enter a task title.")

    if priority not in VALID_PRIORITIES:
        raise ValueError("Priority must be Low, Medium, or High.")

    return True


def get_task_summary(tasks, today):
    """Calculate daily task progress."""
    total = len(tasks)
    completed = sum(1 for task in tasks if task.get("completed", False))
    pending = total - completed

    overdue = sum(
        1
        for task in tasks
        if not task.get("completed", False)
        and task.get("due_date")
        and task["due_date"] < today
    )

    completion_rate = round((completed / total) * 100, 1) if total else 0

    return {
        "total": total,
        "completed": completed,
        "pending": pending,
        "overdue": overdue,
        "completion_rate": completion_rate,
    }


def get_habit_summary(habits):
    """Calculate habit completion progress."""
    total = len(habits)
    completed = sum(1 for habit in habits if habit.get("done", False))
    percentage = round((completed / total) * 100, 1) if total else 0

    return {
        "total": total,
        "completed": completed,
        "remaining": total - completed,
        "percentage": percentage,
    }


def tasks_to_csv(tasks):
    """Convert task records into downloadable CSV text."""
    output = StringIO()
    fieldnames = ["title", "priority", "due_date", "completed"]

    writer = csv.DictWriter(output, fieldnames=fieldnames)
    writer.writeheader()

    for task in tasks:
        writer.writerow({
            "title": task.get("title", ""),
            "priority": task.get("priority", "Medium"),
            "due_date": task.get("due_date", ""),
            "completed": task.get("completed", False),
        })

    return output.getvalue()