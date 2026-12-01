"""HTTP request/response models for the RAG service API."""

from pydantic import BaseModel, Field


class DocumentIn(BaseModel):
    """One source document to ingest."""

    source: str = Field(
        description="Where the document came from, e.g. 'project_memory', 'brand_kit', 'support_case'."
    )
    external_id: str = Field(description="Stable id of the document in its source system.")
    title: str = ""
    text: str = Field(min_length=1)
    project_id: str | None = Field(
        default=None, description="CompanyOS project id the document belongs to, if any."
    )


class IngestRequest(BaseModel):
    documents: list[DocumentIn] = Field(min_length=1)


class IngestResponse(BaseModel):
    documents: int
    chunks: int


class CompanyOSIngestResponse(BaseModel):
    documents: int
    chunks: int
    sources: dict[str, int]


class SearchRequest(BaseModel):
    query: str = Field(min_length=1)
    project_id: str | None = None
    limit: int = Field(default=5, ge=1, le=25)


class SearchHit(BaseModel):
    source: str
    external_id: str
    title: str
    project_id: str | None
    chunk_index: int
    content: str
    score: float = Field(description="Cosine similarity in [0, 1]; higher is closer.")


class SearchResponse(BaseModel):
    query: str
    hits: list[SearchHit]


class AskRequest(BaseModel):
    question: str = Field(min_length=1)
    project_id: str | None = None
    limit: int = Field(default=5, ge=1, le=25)


class AskResponse(BaseModel):
    question: str
    answer: str
    citations: list[SearchHit]


class AskJobCreated(BaseModel):
    job_id: str
    status: str = Field(description="Always 'queued' at creation; poll the job for progress.")


class AskJobStatus(BaseModel):
    job_id: str
    status: str = Field(description="One of: queued, running, done, error.")
    question: str
    answer: str | None = None
    citations: list[SearchHit] | None = None
    error: str | None = None


class HealthResponse(BaseModel):
    status: str
    store: str
    embedder: str
    llm: str


class DiagnoseRequest(BaseModel):
    evidence: dict = Field(description="Worker-health evidence: heartbeat, recent failed runs, queue counts.")


class Diagnosis(BaseModel):
    summary: str
    likely_cause: str
    recommended_action: str = Field(
        description="One of: restart_worker, update_worker, rollback_worker, code_fix, none."
    )
    commit: str | None = None
    rationale: str


class DiagnoseJobCreated(BaseModel):
    job_id: str
    status: str = Field(description="Always 'queued' at creation; poll the job for progress.")


class DiagnoseJobStatus(BaseModel):
    job_id: str
    status: str = Field(description="One of: queued, running, done, error.")
    diagnosis: Diagnosis | None = None
    error: str | None = None


class PlanAgent(BaseModel):
    name: str
    role: str | None = None
    playbook: str | None = None


class PlanProject(BaseModel):
    name: str
    slug: str


class PlanPage(BaseModel):
    id: int
    slug: str
    title: str
    status: str = "publish"


class PlanRequest(BaseModel):
    """The planner payload CompanyOS assembles: the owner's words, the
    planner instructions (output shape + expansion rules), and context."""

    command: str = Field(min_length=1)
    instructions: str = ""
    agents: list[PlanAgent] = Field(default_factory=list)
    projects: list[PlanProject] = Field(default_factory=list)
    wordpress_pages: list[PlanPage] = Field(default_factory=list)


class PlanJobCreated(BaseModel):
    job_id: str
    status: str = Field(description="Always 'queued' at creation; poll the job for progress.")


class PlanJobStatus(BaseModel):
    job_id: str
    status: str = Field(description="One of: queued, running, done, error.")
    plan: dict | None = Field(
        default=None,
        description="The model's raw plan JSON ({'tasks': [...]}); CompanyOS validates it.",
    )
    error: str | None = None
