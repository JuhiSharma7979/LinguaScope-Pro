from datetime import date


def get_day_greeting():
    """Return a greeting based on the current time."""

    from datetime import datetime

    hour = datetime.now().hour

    if hour < 12:
        return "Good Morning ️"

    if hour < 17:
        return "Good Afternoon ️"

    if hour < 21:
        return "Good Evening "

    return "Good Night "


def get_today():
    """Return today's date."""

    return date.today().strftime("%A, %d %B %Y")


def calculate_task_progress(tasks):
    """Calculate task completion percentage."""

    if not tasks:
        return 0

    completed = sum(
        1
        for task in tasks
        if task.get("completed", False)
    )

    return round((completed / len(tasks)) * 100)


def calculate_water_progress(glasses, target):
    """Calculate water drinking progress."""

    if target <= 0:
        return 0

    return min(round((glasses / target) * 100), 100)


def calculate_day_score(
    task_progress,
    water_progress,
    study_completed,
    journal_written,
):
    """
    Calculate an overall daily score.

    Tasks = 40%
    Water = 20%
    Study = 20%
    Journal = 20%
    """

    score = (
        task_progress * 0.40
        + water_progress * 0.20
        + (100 if study_completed else 0) * 0.20
        + (100 if journal_written else 0) * 0.20
    )

    return round(score)


def get_day_message(score):

    if score >= 90:
        return "Outstanding day!  You are doing amazing."

    if score >= 75:
        return "Excellent progress!  Keep going."

    if score >= 50:
        return "Good job!  There is still time to improve your day."

    if score > 0:
        return "You have started. One small step at a time. "

    return "A new day means a new opportunity. "


def add_water(glasses, target):
    """Add one glass of water."""

    if glasses < target:
        return glasses + 1

    return glasses


def remove_water(glasses):
    """Remove one glass of water."""

    return max(glasses - 1, 0)


def create_quick_task(title):

    if not isinstance(title, str):
        raise TypeError("Task must be text.")

    if not title.strip():
        raise ValueError("Please enter a task.")

    return {
        "title": title.strip(),
        "completed": False,
    }