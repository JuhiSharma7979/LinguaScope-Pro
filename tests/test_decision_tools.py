from decision_tools import (
    validate_task,
    get_task_priority,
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
# VALIDATION TESTS
# ============================================================

def test_validate_task():

    assert validate_task("Study Python") is True


def test_empty_task():

    try:
        validate_task("")
        assert False
    except ValueError:
        assert True


# ============================================================
# PRIORITY TESTS
# ============================================================

def test_high_priority():

    assert get_task_priority(
        "Submit assignment today"
    ) == "High"


def test_medium_priority():

    assert get_task_priority(
        "Study Python"
    ) == "Medium"


def test_low_priority():

    assert get_task_priority(
        "Watch a movie"
    ) == "Low"


def test_prioritize_tasks():

    tasks = [
        "Watch a movie",
        "Study Python",
        "Submit assignment today",
    ]

    result = prioritize_tasks(tasks)

    assert result[0] == "Submit assignment today"


# ============================================================
# TIME PLAN TESTS
# ============================================================

def test_create_time_plan():

    tasks = [
        "Study Python",
        "Exercise",
    ]

    result = create_time_plan(
        tasks,
        60,
    )

    assert len(result) == 2

    total_time = sum(
        item["minutes"]
        for item in result
    )

    assert total_time == 60


# ============================================================
# STUDY PLAN TESTS
# ============================================================

def test_study_plan():

    result = create_study_plan(
        "Python",
        60,
    )

    assert len(result) > 0

    total_time = sum(
        item["minutes"]
        for item in result
    )

    assert total_time == 60


# ============================================================
# BREAK TESTS
# ============================================================

def test_break_ideas():

    result = get_break_ideas(3)

    assert len(result) == 3


# ============================================================
# SHOPPING TESTS
# ============================================================

def test_clean_shopping_list():

    result = clean_shopping_list(
        "milk, bread; apples\nmilk"
    )

    assert result == [
        "milk",
        "bread",
        "apples",
    ]


# ============================================================
# CHOICE TESTS
# ============================================================

def test_compare_choices():

    result = compare_choices(
        [
            "Study Python",
            "Watch a movie",
        ]
    )

    assert "recommended" in result
    assert "ranking" in result
    assert "scores" in result

    assert result["recommended"] == "Study Python"


# ============================================================
# SMALL GOAL TESTS
# ============================================================

def test_small_goal():

    goal = get_small_goal()

    assert isinstance(goal, str)
    assert len(goal) > 0


# ============================================================
# ADVICE TESTS
# ============================================================

def test_life_lens_advice():

    advice = get_life_lens_advice(
        "I feel overwhelmed"
    )

    assert isinstance(advice, str)
    assert len(advice) > 0