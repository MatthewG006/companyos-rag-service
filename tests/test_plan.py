"""Command planning: JSON extraction, degradation, and the job endpoints."""

import time

from app.plan import parse_plan, plan_tasks


class _StubLLM:
    name = "stub"

    def __init__(self, reply: str):
        self.reply = reply

    def complete(self, prompt: str) -> str:
        return self.reply


def test_parse_extracts_plan_object():
    raw = (
        'Here is the plan: {"tasks": [{"agent": "Engineer", "project": "Sky Mountain Graphics", '
        '"title": "Improve SEO on Tired of AI", "instructions": "Update the Betheme SEO fields."}]}'
    )
    result = parse_plan(raw)
    assert result["tasks"][0]["agent"] == "Engineer"
    assert result["tasks"][0]["project"] == "Sky Mountain Graphics"


def test_parse_garbage_degrades_to_empty_plan():
    assert parse_plan("let me think about this request") == {"tasks": []}
    assert parse_plan("[1, 2, 3]") == {"tasks": []}
    assert parse_plan('{"tasks": [') == {"tasks": []}


def test_plan_tasks_uses_llm_reply():
    llm = _StubLLM('{"tasks": []}')
    result = plan_tasks(
        llm,
        {
            "command": "improve the SEO on the page Tired of AI?",
            "instructions": "Answer with ONLY a JSON object.",
            "agents": [{"name": "Engineer", "role": None, "playbook": None}],
            "projects": [{"name": "Sky Mountain Graphics", "slug": "sky-mountain-graphics"}],
            "wordpress_pages": [
                {"id": 2220, "slug": "tired-of-ai-graphics", "title": "Tired of AI?", "status": "publish"}
            ],
        },
    )
    assert result == {"tasks": []}


def _poll_until_done(client, job_id: str, deadline_seconds: float = 10.0) -> dict:
    deadline = time.time() + deadline_seconds
    while time.time() < deadline:
        resp = client.get(f"/plan/jobs/{job_id}")
        assert resp.status_code == 200
        body = resp.json()
        if body["status"] in ("done", "error"):
            return body
        assert body["status"] in ("queued", "running")
        time.sleep(0.05)
    raise AssertionError("plan job did not finish before the deadline")


def test_plan_job_roundtrip_with_dev_llm(client):
    # The dev LLM is extractive, not a planner: the job must still complete,
    # with the degraded empty plan CompanyOS treats as "no plan".
    started = client.post(
        "/plan/jobs",
        json={
            "command": "improve the SEO on the page Tired of AI?",
            "instructions": "Answer with ONLY a JSON object.",
            "agents": [{"name": "Engineer"}],
            "projects": [{"name": "Sky Mountain Graphics", "slug": "sky-mountain-graphics"}],
            "wordpress_pages": [
                {"id": 2220, "slug": "tired-of-ai-graphics", "title": "Tired of AI?", "status": "publish"}
            ],
        },
    )
    assert started.status_code == 202
    body = _poll_until_done(client, started.json()["job_id"])
    assert body["status"] == "done"
    assert body["plan"] == {"tasks": []}


def test_plan_job_unknown_id_404s(client):
    resp = client.get("/plan/jobs/nope")
    assert resp.status_code == 404


def test_plan_job_requires_command(client):
    resp = client.post("/plan/jobs", json={"instructions": "x"})
    assert resp.status_code == 422
