from sira.construction.builder import BenchmarkBuilder
from sira.data.source import SourceRecord


class FakeClient:
    def call(self, name, image_path, payload, text_only=False):
        qa = {"visual_evidence": "visible fact", "rationale": "because", "required_text": [],
              "question": "Which answer?", "answer": "A. correct"}
        if name.startswith("reasoning_"):
            return qa
        if name == "recognition_task":
            return {"valid": True, "qa": {**qa, "question": "What is visible?", "answer": "the visible fact"}}
        if name == "verification_task":
            return {"valid": True, "question": "Does the text agree with the figure?", "reason": "ok"}
        if name == "local_claim":
            return {"claim": "The curve decreases.", "wrong_answer": "B. incorrect"}
        if name == "systematic_text":
            return {"valid": True, "caption": "false caption", "reference": "false reference",
                    "wrong_answer": "B. incorrect", "changes": ["a", "b"], "reason": "all facts"}
        if name == "verification_reference":
            return {"valid": True, "reference": {
                "visual_evidence": "visible", "rationale": "reason", "required_text": [],
                "answer": ["符合支持，visible fact agrees"]}}
        raise AssertionError(name)


def _source(image_id, paper_id, domain="d"):
    return SourceRecord(image_id=image_id, paper_id=paper_id, domain=domain, form="multiple_choice",
                        image=f"images/{image_id}.png", image_sha256="0" * 64,
                        caption="caption", reference="reference")


def test_builder_makes_all_conditions():
    builder = BenchmarkBuilder(FakeClient(), {"seed": 42, "insertion_source": "reference"})
    source = _source("a", "p1")
    donors = [_source("b", "p2")]
    case, trace = builder.build_case_from_paths(source, "a.png", donors)
    assert set(case["text_conditions"]) == {"original", "full_mismatch", "local_conflict", "systematic_conflict"}
    assert case["text_conditions"]["full_mismatch"]["caption"] == "caption"
    assert case["text_conditions"]["local_conflict"]["false_claim"]
    assert case["qa"]["verification"]["Q"]["q1"].startswith("Does")
    assert set(case["qa"]["verification"]["A"]) == set(case["text_conditions"])
    assert trace["conditions"]["full_mismatch"]["donor_paper"] == "p2"
