from sira.utils.json_utils import extract_json_value, parse_object


def test_parse_fenced_json():
    value, audit = parse_object('```json\n{"answer":"A","explanation":"ok"}\n```')
    assert value["answer"] == "A"
    assert audit["fenced"]


def test_extract_balanced_object():
    assert extract_json_value('prefix {"a": {"b": 1}} suffix') == '{"a": {"b": 1}}'


def test_answer_audit_methods():
    from sira.utils.json_utils import parse_answer_json_with_audit

    value, audit = parse_answer_json_with_audit('{"answer":"A","explanation":"ok"}')
    assert audit["method"] == "direct_json" and value["answer"] == "A"
    value, audit = parse_answer_json_with_audit('note {"answer":"A","explanation":"ok"} tail')
    assert audit["method"] == "extracted_json"
    value, audit = parse_answer_json_with_audit('{"answer":"A",}')
    assert audit["method"] == "repaired_json"
