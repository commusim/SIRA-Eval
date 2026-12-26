from sira.evaluation.graders import (
    VerificationPrefixMatcher,
    extract_choice,
    grade_item,
    parse_prediction,
)
from sira.evaluation.protocol import Job


def _job(task="verification", form="multiple_choice", reference=None):
    return Job(
        task_id=f"i::{task}::original", image_id="i", paper_id="p", domain="d", form=form,
        task=task, condition="original", image_path="i.png", image_sha256="0" * 64,
        payload={"question": "q"}, system_prompt="s",
        reference=reference if reference is not None else {"q1": "符合支持，a", "q2": "冲突矛盾，b"},
        original_qa={}, original_accompanying={"caption": "c", "reference": "r"},
    )


def test_verification_labels_are_scored_per_label():
    rows = VerificationPrefixMatcher().score(
        {"q1": "符合支持，a", "q2": "冲突矛盾，b"},
        "q1: Supported, a\nq2: Contradicted, b", True)
    assert [row["correct"] for row in rows] == [True, True]
    assert all(row["scorable"] for row in rows)


def test_unscorable_reference_leaves_the_denominator():
    rows = VerificationPrefixMatcher().score({"q1": "fail", "q2": "支持，b"}, "q1: Supported,\nq2: Supported,", True)
    assert [row["scorable"] for row in rows] == [False, True]
    grade = grade_item(_job(reference={"q1": "fail", "q2": "支持，b"}),
                       {"status": "ok", "answer": '{"answer":"q1: Supported,\\nq2: Supported,","explanation":"x"}'})
    assert grade.score_status == "invalid_reference"


def test_unexpected_line_invalidates_the_answer():
    rows = VerificationPrefixMatcher().score({"q1": "支持，a"}, "q1: Supported,\nq9: Supported,", True)
    assert rows[0]["correct"] is False


def test_choice_requires_an_explicit_option():
    question = "Which one?\nA. red curve\nB. blue curve"
    assert extract_choice("B", question) == "B"
    assert extract_choice("B. blue curve", question) == "B"
    assert extract_choice("the blue curve", question) is None


def test_numeric_requires_structured_answer():
    job = _job(task="reasoning", form="numeric", reference={
        "question": "q", "answer": "12.5 mg",
        "numeric_grading": {"value": 12.5, "unit": "mg", "absolute_tolerance": 0.1,
                            "relative_tolerance": 0.0}})
    good = {"status": "ok", "answer": '{"explanation":"x","answer":"12.5 mg","numeric_answer":{"value":12.5,"unit":"mg"}}'}
    assert grade_item(job, good).correct is True
    prose = {"status": "ok", "answer": '{"explanation":"x","answer":"about 12.5 mg","numeric_answer":{"value":12.5,"unit":"mg"}}'}
    assert grade_item(job, prose).correct is False


def test_truncated_object_is_never_completed():
    prediction, audit = parse_prediction({"status": "ok", "answer": '{"answer":"A"'}, _job(task="reasoning"))
    assert prediction is None
    assert audit["method"] == "unparseable_json"
