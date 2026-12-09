# ============================================================
# LifeLens - Everyday Decision Assistant
# ============================================================

import re


# ------------------------------------------------------------
# 1. TASK PRIORITY
# ------------------------------------------------------------

PRIORITY_KEYWORDS = {
    "high": [
        "urgent",
        "important",
        "exam",
        "deadline",
        "submit",
        "submission",
        "interview",
        "meeting",
        "today",
        "due",
        "emergency",
    ],
    "medium": [
        "study",
        "assignment",
        "project",
        "work",
        "exercise",
        "practice",
        "clean",
        "shopping",
    ],
}


def validate_task(task):
    """Validate a task entered by the user."""

    if not isinstance(task, str):
        raise TypeError("Task must be text.")

    if not task.strip():
        raise ValueError("Please enter a task.")

    return True


def get_task_priority(task):
    """
    Estimate task priority using simple keyword rules.

    Returns:
        High, Medium, or Low
    """

    validate_task(task)

    text = task.lower()

    for keyword in PRIORITY_KEYWORDS["high"]:
        if re.search(r"\b" + re.escape(keyword) + r"\b", text):
            return "High"

    for keyword in PRIORITY_KEYWORDS["medium"]:
        if re.search(r"\b" + re.escape(keyword) + r"\b", text):
            return "Medium"

    return "Low"


def prioritize_tasks(tasks):
    """
    Sort tasks from highest to lowest priority.
    """

    priority_order = {
        "High": 1,
        "Medium": 2,
        "Low": 3,
    }

    valid_tasks = []

    for task in tasks:
        if isinstance(task, str) and task.strip():
            valid_tasks.append(task.strip())

    return sorted(
        valid_tasks,
        key=lambda task: priority_order[get_task_priority(task)]
    )


# ------------------------------------------------------------
# 2. TIME PLANNER
# ------------------------------------------------------------

def create_time_plan(tasks, available_minutes):
    """
    Create a simple time plan.

    Each task receives an estimated amount of time.
    """

    if not isinstance(available_minutes, (int, float)):
        raise TypeError("Available time must be a number.")

    if available_minutes <= 0:
        raise ValueError("Available time must be greater than zero.")

    valid_tasks = [
        task.strip()
        for task in tasks
        if isinstance(task, str) and task.strip()
    ]

    if not valid_tasks:
        return []

    ordered_tasks = prioritize_tasks(valid_tasks)

    number_of_tasks = len(ordered_tasks)

    # Basic allocation
    base_time = int(available_minutes // number_of_tasks)

    # Keep a minimum useful block
    base_time = max(base_time, 10)

    plan = []
    remaining = int(available_minutes)

    for index, task in enumerate(ordered_tasks):

        if index == number_of_tasks - 1:
            allocated = remaining
        else:
            allocated = min(base_time, remaining)

        if allocated <= 0:
            break

        plan.append(
            {
                "task": task,
                "priority": get_task_priority(task),
                "minutes": allocated,
            }
        )

        remaining -= allocated

    return plan


# ------------------------------------------------------------
# 3. STUDY PLAN
# ------------------------------------------------------------

def create_study_plan(subject, available_minutes):
    """
    Create a simple study schedule.
    """

    if not isinstance(subject, str) or not subject.strip():
        raise ValueError("Please enter a subject.")

    if not isinstance(available_minutes, (int, float)):
        raise TypeError("Study time must be a number.")

    if available_minutes <= 0:
        raise ValueError("Study time must be greater than zero.")

    minutes = int(available_minutes)

    plan = []

    if minutes <= 25:
        plan.append(
            {
                "activity": f"Study {subject.strip()}",
                "minutes": minutes,
                "description": "Focus only on the main topic.",
            }
        )

    elif minutes <= 60:
        study_time = minutes - 5

        plan.append(
            {
                "activity": f"Study {subject.strip()}",
                "minutes": study_time,
                "description": "Read concepts and make short notes.",
            }
        )

        plan.append(
            {
                "activity": "Quick Break",
                "minutes": 5,
                "description": "Stretch, drink water and relax.",
            }
        )

    else:
        study_time = int(minutes * 0.70)
        practice_time = int(minutes * 0.20)
        break_time = minutes - study_time - practice_time

        plan.append(
            {
                "activity": f"Learn {subject.strip()}",
                "minutes": study_time,
                "description": "Understand concepts carefully.",
            }
        )

        plan.append(
            {
                "activity": f"Practice {subject.strip()}",
                "minutes": practice_time,
                "description": "Solve questions or write code.",
            }
        )

        plan.append(
            {
                "activity": "Break",
                "minutes": break_time,
                "description": "Rest and recharge.",
            }
        )

    return plan


# ------------------------------------------------------------
# 4. BREAK PLANNER
# ------------------------------------------------------------

BREAK_IDEAS = [
    "Drink a glass of water ",
    "Stand up and stretch for a few minutes ",
    "Take a short walk ",
    "Look away from the screen and rest your eyes ",
    "Take some deep breaths ",
    "Listen to one relaxing song ",
    "Tidy your study table for a few minutes ",
]


def get_break_ideas(limit=3):
    """Return simple break suggestions."""

    if not isinstance(limit, int):
        raise TypeError("Limit must be an integer.")

    if limit <= 0:
        return []

    return BREAK_IDEAS[:limit]


# ------------------------------------------------------------
# 5. SHOPPING LIST CLEANER
# ------------------------------------------------------------

def clean_shopping_list(text):
    """
    Convert a messy shopping list into clean checklist items.
    """

    if not isinstance(text, str):
        raise TypeError("Shopping list must be text.")

    if not text.strip():
        raise ValueError("Please enter a shopping list.")

    # Replace common separators with commas
    cleaned = text.replace("\n", ",")
    cleaned = cleaned.replace(";", ",")
    cleaned = cleaned.replace("|", ",")

    items = []

    for item in cleaned.split(","):

        item = item.strip()

        # Remove bullets and numbering
        item = re.sub(r"^[\-\*\•\d\.\)\s]+", "", item)

        if item:
            items.append(item)

    # Remove duplicates while preserving order
    unique_items = []

    for item in items:
        if item.casefold() not in [
            existing.casefold() for existing in unique_items
        ]:
            unique_items.append(item)

    return unique_items


# ------------------------------------------------------------
# 6. CHOICE ASSISTANT
# ------------------------------------------------------------

def compare_choices(choices):
    """
    Give a simple recommendation between choices.

    The function does not claim to know the user's life.
    It simply ranks options based on useful keywords.
    """

    if not isinstance(choices, list):
        raise TypeError("Choices must be a list.")

    valid_choices = [
        choice.strip()
        for choice in choices
        if isinstance(choice, str) and choice.strip()
    ]

    if len(valid_choices) < 2:
        raise ValueError("Please provide at least two choices.")

    scores = {}

    useful_keywords = {
        "study": 4,
        "learn": 4,
        "exam": 5,
        "assignment": 4,
        "exercise": 3,
        "health": 4,
        "walk": 2,
        "work": 3,
        "project": 4,
        "deadline": 5,
        "urgent": 5,
        "important": 4,
        "practice": 3,
        "sleep": 4,
        "rest": 2,
    }

    for choice in valid_choices:

        score = 0
        text = choice.lower()

        for keyword, points in useful_keywords.items():

            if re.search(r"\b" + re.escape(keyword) + r"\b", text):
                score += points

        scores[choice] = score

    # Stable ranking: original order is preserved for equal scores
    ranked = sorted(
        valid_choices,
        key=lambda item: scores[item],
        reverse=True,
    )

    recommended = ranked[0]

    return {
        "recommended": recommended,
        "ranking": ranked,
        "scores": scores,
    }


# ------------------------------------------------------------
# 7. DAILY SMALL GOAL
# ------------------------------------------------------------

SMALL_GOALS = [
    "Read 5 pages of something useful ",
    "Practice one programming problem ",
    "Learn 5 new words ",
    "Drink enough water today ",
    "Take a 15-minute walk ",
    "Clean one small area of your room ",
    "Write down three things you want to accomplish today ️",
    "Spend 20 minutes learning something new ",
]


def get_small_goal(index=None):
    """
    Return a small achievable daily goal.
    """

    if index is None:
        return SMALL_GOALS[0]

    if not isinstance(index, int):
        raise TypeError("Index must be an integer.")

    return SMALL_GOALS[index % len(SMALL_GOALS)]


# ------------------------------------------------------------
# 8. LIFE ADVICE
# ------------------------------------------------------------

def get_life_lens_advice(mode):
    """
    Return a simple suggestion for the selected situation.
    """

    advice = {
        "I have limited time": (
            "Choose the most important task first. "
            "Avoid trying to finish everything."
        ),

        "I feel overwhelmed": (
            "Write everything down, choose one small task, "
            "and start for just 10 minutes."
        ),

        "I don't know what to study": (
            "Choose one topic that is either important for your "
            "next deadline or currently difficult for you."
        ),

        "I need a break": (
            "Step away from the screen, drink some water, "
            "stretch, and return with a clear mind."
        ),

        "I am procrastinating": (
            "Make the task smaller. Instead of 'finish the project', "
            "start with 'open the project and work for 10 minutes'."
        ),
    }

    return advice.get(
        mode,
        "Take one small useful step and build from there."
    )