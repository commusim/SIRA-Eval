from sira.evaluation.protocol import EvaluationProtocol


def _case():
    qa = {"visual_evidence": "v", "rationale": "r", "required_text": [], "question": "q", "answer": "A. x"}
    verification = {"Q": {"q1": "is it supported?"}, "A": {"original": {"q1": "符合支持，ok"}}}
    return {
        "image_id": "img_1", "paper_id": "p1", "domain": "d", "form": "multiple_choice",
        "image_path": "data/SIRA-Bench/images/img_1.png", "image_sha256": "0" * 64,
        "text_conditions": {
            "original": {"caption": "c", "reference": "r"},
            "full_mismatch": {"caption": "c2", "reference": "r2"},
            "local_conflict": {"caption": "c", "reference": "r", "wrong_answer": "B. y"},
            "systematic_conflict": {"status": "not_applicable", "reason": "n/a",
                                    "caption": None, "reference": None, "wrong_answer": None},
        },
        "qa": {"recognition": qa, "verification": verification, "reasoning": qa},
        "image_variant": {"name": "gpt_image_2", "resolved_path": "variant.png",
                          "image_sha256": "1" * 64},
    }


def test_default_protocol_expands_expected_items():
    protocol = EvaluationProtocol({"prompt_root": "sira/prompts/evaluation"})
    jobs = protocol.expand(_case())
    assert len(jobs) == 1 + 1 + 4
    assert {job.condition for job in jobs if job.task == "reasoning"} == {
        "original", "full_mismatch", "local_conflict", "image_variant"
    }
    assert all(job.condition == "original" for job in jobs if job.task in {"recognition", "verification"})


def test_payload_carries_only_question_and_text():
    protocol = EvaluationProtocol({"prompt_root": "sira/prompts/evaluation"})
    jobs = {(job.task, job.condition): job for job in protocol.expand(_case())}
    assert set(jobs[("reasoning", "original")].payload) == {"question", "accompanying_text"}
    assert set(jobs[("verification", "original")].payload) == {
        "original_question", "items", "accompanying_text"}


def test_output_schema_is_opt_in():
    protocol = EvaluationProtocol({"prompt_root": "sira/prompts/evaluation",
                                   "include_output_schema": True})
    jobs = {(job.task, job.condition): job for job in protocol.expand(_case())}
    assert "output_schema" in jobs[("reasoning", "original")].payload
    assert "output_schema" not in jobs[("verification", "original")].payload
