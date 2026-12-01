"""Command planning: turn a plain-English owner request into a task plan.

This is the service half of the CompanyOS command planner. CompanyOS
sends the owner's words plus the context a plan needs (the agents with
their standing playbooks, the projects, the WordPress page index) and
the planner instructions, which fix the output shape: ONLY a JSON
object {"tasks": [{"agent", "project", "title", "instructions"}]}.

The plan crosses a trust boundary on the way back: CompanyOS validates
it strictly and applies the deterministic WordPress expansion itself,
so this module's job is only to give the model a clean prompt and to
extract a JSON object from its reply. Anything unparseable degrades to
the empty plan ({"tasks": []}), which CompanyOS reads as "no plan" and
falls back to its rule-based routing — a bad reply can never become a
half-applied plan.
"""

import json

from app.rag import LLM

PROMPT_TEMPLATE = """{instructions}

Context (JSON):
{context}

Owner's request:
{command}
"""

# The context carries agent playbooks and the WordPress page index; bound
# it so a large index cannot crowd the owner's request out of the prompt.
_MAX_CONTEXT_CHARS = 20_000


def empty_plan() -> dict:
    """The degraded plan: valid shape, no tasks, nothing to act on."""
    return {"tasks": []}


def parse_plan(raw: str) -> dict:
    """Extract the model's JSON object; anything off-spec degrades to
    the empty plan rather than propagating into CompanyOS."""
    start = raw.find("{")
    end = raw.rfind("}")
    if start < 0 or end <= start:
        return empty_plan()
    try:
        parsed = json.loads(raw[start : end + 1])
    except (ValueError, TypeError):
        return empty_plan()
    if not isinstance(parsed, dict):
        return empty_plan()
    return parsed


def plan_tasks(llm: LLM, payload: dict) -> dict:
    context = {
        "agents": payload.get("agents") or [],
        "projects": payload.get("projects") or [],
        "wordpress_pages": payload.get("wordpress_pages") or [],
    }
    context_json = json.dumps(context, indent=2, default=str)[:_MAX_CONTEXT_CHARS]
    prompt = PROMPT_TEMPLATE.format(
        instructions=payload.get("instructions") or "",
        context=context_json,
        command=payload.get("command") or "",
    )
    raw = llm.complete(prompt)
    return parse_plan(raw)
