from sira.evaluation.models import ModelResponse
from sira.evaluation.protocol import Job
from sira.evaluation.runner import EvaluationRunner


class FakeModel:
    def generate(self, image_path, system_prompt, payload):
        return ModelResponse(text='{"answer":"A","explanation":"ok"}',
                             parsed={"answer": "A", "explanation": "ok"})


def _job():
    return Job(
        task_id="i::reasoning::original", image_id="i", paper_id="p", domain="d",
        form="multiple_choice", task="reasoning", condition="original",
        image_path="i.png", image_sha256="0" * 64, payload={"question": "q"},
        system_prompt="s", reference={"question": "Which?\nA. x", "answer": "A"},
    )


def test_generate_resume_with_fake_model(monkeypatch, tmp_path):
    runner = EvaluationRunner(None, None, tmp_path, {"resume": True})
    monkeypatch.setattr(runner, "jobs", lambda: [_job()])
    monkeypatch.setattr("sira.evaluation.runner.build_model", lambda cfg: FakeModel())
    first = runner.generate([{"name": "m", "type": "openai", "workers": 1}])
    assert first["models"][0]["ok"] == 1
    second = runner.generate([{"name": "m", "type": "openai", "workers": 1}])
    assert second["models"][0]["ok"] == 1
    assert second["models"][0]["resumed"] == 1


def test_grade_and_report_from_records(tmp_path):
    runner = EvaluationRunner(None, None, tmp_path, {})
    job = _job()
    record = {
        "record_id": "m::i::reasoning::original", "model": "m", "task_id": job.task_id,
        "image_id": "i", "task": "reasoning", "condition": "original", "form": "multiple_choice",
        "status": "ok", "answer": '{"answer":"A","explanation":"ok"}', "attempt": 1,
    }
    (tmp_path / "answers.jsonl").write_text(
        __import__("json").dumps(record) + "\n", encoding="utf-8")
    runner.jobs = lambda: [job]
    summary = runner.grade()
    assert summary["items"] == 1
    report = runner.report()
    stats = report["report"]["stats"]["m|reasoning|original"]
    assert stats["normal"] == 1 and stats["correct"] == 1
