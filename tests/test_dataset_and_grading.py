import json

import pytest

from routebench.dataset import (CATEGORIES, DIFFICULTIES, Item, build_dataset, find_exact_duplicates,
                                leakage_report, stratified_split)
from routebench.grading import format_reference, grade, is_correct, validate


@pytest.fixture(scope="module")
def items():
    return stratified_split(build_dataset(seed=7), seed=7)


def test_dataset_is_deterministic():
    a = [i.prompt for i in build_dataset(seed=3)]
    b = [i.prompt for i in build_dataset(seed=3)]
    assert a == b


def test_every_category_and_difficulty_is_present(items):
    cells = {(i.category, i.difficulty) for i in items}
    assert cells == {(c, d) for c in CATEGORIES for d in DIFFICULTIES}


def test_split_is_stratified(items):
    for c in CATEGORIES:
        for d in DIFFICULTIES:
            cell = [i for i in items if i.category == c and i.difficulty == d]
            share = sum(i.split == "test" for i in cell) / len(cell)
            assert 0.3 <= share <= 0.5


def test_no_leakage_between_splits(items):
    assert find_exact_duplicates(items) == []
    assert leakage_report(items)["exact_overlap"] == []


def test_references_grade_correct_and_distractors_wrong(items):
    for it in items:
        assert grade(it, format_reference(it), None) == ("correct", True), it.id
        for d in it.distractors:
            assert grade(it, d, None)[0] == "wrong_answer", (it.id, d)


def _item(answer_type, reference, **kw):
    return Item("x-1", "math", "easy", "q", answer_type, reference, **kw)


@pytest.mark.parametrize("text,valid,correct", [
    ("42", True, True), ("42.", True, True), ("RM42", True, True), ("1,042", True, False),
    ("The answer is 42", False, False), ("about forty", False, False), ("41 or 42", False, False),
])
def test_number_grading(text, valid, correct):
    it = _item("number", 42)
    assert validate(it, text) is valid
    assert is_correct(it, text) is correct


def test_number_tolerance():
    it = _item("number", 811.44, tolerance=0.01)
    assert is_correct(it, "811.45")
    assert not is_correct(it, "811.46")


def test_json_grading_accepts_code_fences_and_checks_every_key():
    it = _item("json", {"order_id": "ORD-1", "quantity": 5})
    assert grade(it, '```json\n{"order_id": "ord-1", "quantity": 5}\n```', None) == ("correct", True)
    assert grade(it, json.dumps({"order_id": "ORD-1", "quantity": 6}), None) == ("wrong_answer", True)
    assert grade(it, json.dumps({"order_id": "ORD-1"}), None) == ("invalid_format", False)
    assert grade(it, "order ORD-1, five units", None) == ("invalid_format", False)


def test_label_and_text_grading():
    lab = _item("label", "billing", labels=["billing", "delivery"])
    assert grade(lab, "Billing.", None) == ("correct", True)
    assert grade(lab, "It is billing", None)[0] == "invalid_format"
    txt = _item("text", ["Gabriel Garcia Marquez", "Marquez"])
    assert is_correct(txt, "Gabriel García Márquez")
    assert is_correct(txt, "Márquez")
    assert not is_correct(txt, "Borges")


def test_provider_error_wins():
    assert grade(_item("number", 1), "1", "timeout") == ("provider_error", False)
