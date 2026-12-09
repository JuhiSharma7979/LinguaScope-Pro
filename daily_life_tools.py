from datetime import date


MOTIVATIONAL_MESSAGES = [
    "Small progress is still progress. ",
    "You do not have to do everything today. Just do the important things. ",
    "One focused hour can change your entire day. ",
    "Start where you are. Use what you have. Do what you can. ",
    "Your future self will thank you for what you do today. ",
    "Consistency is more powerful than perfection. ",
    "Take one step at a time. You are doing better than you think. ️",
]


def get_today():
    """Return today's date."""
    return date.today().isoformat()


def calculate_day_score(goals):
    """
    Calculate a simple daily score.

    Each completed goal contributes equally.
    """
    if not goals:
        return 0

    completed = sum(
        1 for goal in goals
        if goal.get("completed", False)
    )

    return round((completed / len(goals)) * 100)


def get_goal_summary(goals):
    """Return basic goal statistics."""
    total = len(goals)

    completed = sum(
        1 for goal in goals
        if goal.get("completed", False)
    )

    pending = total - completed

    return {
        "total": total,
        "completed": completed,
        "pending": pending,
        "percentage": round(
            (completed / total) * 100
        ) if total else 0,
    }


def validate_goal(goal):
    """Check whether a goal is valid."""
    if not isinstance(goal, str):
        raise TypeError("Goal must be text.")

    if not goal.strip():
        raise ValueError("Please enter a goal.")

    return True


def get_daily_message(score):
    """Return a message according to the user's progress."""
    if score == 100:
        return "Amazing! You completed everything today! "

    if score >= 75:
        return "Excellent work! You are almost there! "

    if score >= 50:
        return "Good progress! Keep going! "

    if score > 0:
        return "You have started. Now take the next step. "

    return "Your day is waiting for you. Start with one small goal. "


def create_goal(text):
    """Create a new goal."""
    validate_goal(text)

    return {
        "title": text.strip(),
        "completed": False,
    }