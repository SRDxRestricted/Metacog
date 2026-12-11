"""The AI learning assistant: real topics from a workspace, four real outputs.

The page used to guess: topics came from a hard-coded table keyed by demo
workspace ids, and a failed model call fell back to invented page numbers. Here
the assistant reads the chunks the hub already indexed for the exercises it was
asked for, so every citation is a page that exists in a note the user uploaded.

The provider key never reaches the browser: this module calls the model on the
server with ``ASSISTANT_API_KEY`` when it is set, then the shared keys. A
request that fails is retried once on ``LLM_FALLBACK_API_KEY`` by
:func:`app.llm.with_fallback`, the same rule the hub uses.

Nothing in ``rag/`` is modified: retrieval is the pipeline's own cross-encoder,
reached through :class:`app.knowledge._ScopedReranker`, which searches several
notes as if they were one.
"""

from __future__ import annotations

import json
import os
import re
import sys
import threading
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

#: The ``rag`` directory, which is the import root its modules expect. The same
#: bootstrap ``app.knowledge`` does, repeated here so this module imports on its
#: own rather than depending on which of the two is imported first.
_RAG_ROOT = Path(__file__).resolve().parent.parent / "rag"
if str(_RAG_ROOT) not in sys.path:
    sys.path.insert(0, str(_RAG_ROOT))

from sqlalchemy import text as sql_text  # noqa: E402

from src.database import CHUNKS_TABLE  # noqa: E402
from src.llm_service import (  # noqa: E402
    LLMConfigError,
    LLMRequestError,
    LLMResponseError,
    LLMService,
)
from src.reranker import CrossEncoderReranker  # noqa: E402

from .knowledge import (  # noqa: E402
    KnowledgeError,
    _ScopedReranker,
    _engine,
    list_documents,
)
from .llm import with_fallback  # noqa: E402

ModeId = Literal["explanation", "quiz", "cards", "roadmap"]

#: Keys the assistant will use, its own first so its spend stays separable.
ASSISTANT_KEY_VARIABLES = ("ASSISTANT_API_KEY", "LLM_API_KEY", "GROQ_API_KEY")

#: The model the four outputs are written with, unless ``ASSISTANT_MODEL`` says
#: otherwise. The hub's ``LLM_MODEL`` stays whatever it is. The smaller models
#: answer faster, but this provider also caps a key's output tokens per minute
#: per model, and the fast ones stop after about one mode a minute; this model
#: has room for the whole page at once.
DEFAULT_ASSISTANT_MODEL = "openai/gpt-oss-120b"

#: Chunks handed to the model per output; each is one passage with its page.
PASSAGE_COUNT = 6

#: Candidates the cross-encoder ranks before the passages are chosen. The
#: default is twenty per note and most of that work is discarded, so the
#: assistant ranks fewer: measured at 1.2 s instead of 3.8 s for the same six
#: passages. The scorer runs on the CPU, so this is the request's slowest step.
RERANK_CANDIDATES = 8

#: Output tokens per mode. Each was the smallest budget that finished its
#: shape without truncating it. The model reasons before it writes, and that
#: reasoning is counted here, so a budget that fits only the answer still cuts
#: it off mid-object: the explanation is the one that needs the most.
_BUDGETS: dict[str, int] = {
    "explanation": 3200,
    "quiz": 1700,
    "cards": 1100,
    "roadmap": 1400,
}

#: Chunks sampled for topic naming (spread by hash, not just the first pages).
TOPIC_SAMPLE = 24

_SYSTEM = (
    "You are Metacog's study assistant. You write only from the passages you "
    "are given, in plain academic English, with no markdown and no invented "
    "page numbers. Never invent dates, names, schools or readings the passages "
    "do not give: when the material is thin, keep every claim general and say "
    "what the passage would have to show."
)

_BRIEFS: dict[str, str] = {
    "explanation": (
        "Write one explanation of the topic as exactly three paragraphs, in "
        "this order: plain (about 40 words, no jargon), standard (about 60 "
        "words, in course language) and deeper (about 70 words, naming what "
        "the reading leaves open). Each paragraph stands on its own; no "
        "introduction and no summary."
    ),
    "quiz": (
        "Write exactly three multiple-choice questions on the topic, four "
        "short options each, one clearly correct. answerIndex is the zero-based "
        "index of the correct option. note is one short sentence explaining the "
        "answer."
    ),
    "cards": (
        "Write exactly four flashcards. front is a prompt under twelve words; "
        "back is one sentence that would satisfy a marker."
    ),
    "roadmap": (
        "Write a roadmap for studying the topic as exactly five steps, in the "
        "order a student should take them. Each step is one subtopic inside the "
        "topic: title names it in under six words; body is one or two sentences "
        "saying what it covers and what to do with it. Each step builds on the "
        "one before it, so the five read as one flow."
    ),
}

_SCHEMAS: dict[str, str] = {
    "explanation": (
        '{"depths":[{"depth":"plain","body":"..."},'
        '{"depth":"standard","body":"..."},{"depth":"deeper","body":"..."}]}'
    ),
    "quiz": (
        '{"questions":[{"prompt":"...","options":["...","...","...","..."],'
        '"answerIndex":0,"note":"..."}]}'
    ),
    "cards": '{"cards":[{"front":"...","back":"..."}]}',
    "roadmap": '{"steps":[{"title":"...","body":"..."}]}',
}

_TOPIC_SYSTEM = (
    "You name the topics a set of course excerpts covers. Plain academic "
    "English, short noun phrases, no markdown, no numbering."
)

_SERVICE: LLMService | None = None
_SERVICE_LOCK = threading.Lock()

_TOPIC_CACHE: dict[tuple[str, int, str], list[str]] = {}
_TOPIC_LOCK = threading.Lock()

#: Passages already ranked for a topic. The page asks for one mode at a time
#: on the same topic, so without this every mode pays the reranker again. The
#: key holds the newest upload time, so a changed note is never served from it.
_HITS_CACHE: dict[tuple[str, str, str], list] = {}
_HITS_LOCK = threading.Lock()
_HITS_SIZE = 32


class AssistantSource(BaseModel):
    """One passage an output was written from."""

    document: str = Field(..., description="Storage id of the note.")
    label: str = Field(..., description="The note's own name, as uploaded.")
    page: int = Field(..., ge=1, description="1-based page in that note.")
    excerpt: str = Field(..., description="The passage, trimmed for display.")


class AssistantCitation(BaseModel):
    """The passage the output is cited against."""

    source: str = Field(..., description='Reads as "CNT 101 · module-1.pdf".')
    page: int = Field(..., ge=1)


class AssistantTopics(BaseModel):
    """The topics one workspace's notes cover."""

    workspace: str
    topics: list[str] = Field(default_factory=list)
    note: str = Field("", description="Why the list is empty, when it is.")


class AssistantRequest(BaseModel):
    """What to make, for which note, on which topic."""

    workspace: str = Field(..., min_length=1)
    topic: str = Field(..., min_length=1)
    mode: ModeId


class AssistantResult(BaseModel):
    """One generated output, with the passages and page it came from."""

    workspace: str
    topic: str
    mode: str
    model: str
    citation: AssistantCitation
    sources: list[AssistantSource] = Field(default_factory=list)
    payload: dict[str, object] = Field(
        ..., description="The model's JSON, checked by the caller's parser."
    )


def assistant_api_key() -> str:
    """The first non-blank assistant key, or ``""`` when none is configured."""
    for name in ASSISTANT_KEY_VARIABLES:
        value = os.environ.get(name, "").strip()
        if value:
            return value
    return ""


def _service() -> LLMService:
    """The assistant's provider, built once on first use."""
    global _SERVICE
    if _SERVICE is None:
        with _SERVICE_LOCK:
            if _SERVICE is None:
                key = assistant_api_key()
                if not key:
                    raise LLMConfigError(
                        "no assistant key: set ASSISTANT_API_KEY (or LLM_API_KEY) "
                        "in the environment. Nothing was sent."
                    )
                _SERVICE = with_fallback(  # type: ignore[assignment]
                    LLMService(
                        api_key=key,
                        model=os.environ.get("ASSISTANT_MODEL", "").strip()
                        or DEFAULT_ASSISTANT_MODEL,
                        temperature=0.3,
                        max_tokens=1400,
                    )
                )
    return _SERVICE


def _notes(workspace: str) -> list:
    """The indexed notes of one workspace, or ``[]`` when it holds none."""
    return list_documents(workspace)


def warm() -> None:
    """Load both local models, so the first request does not wait for them.

    The embedder and the cross-encoder are each cached at module level, and
    loading them costs about thirty seconds of disk and memory the first time
    a process touches them. Done here, on the server's own thread, the first
    topic a student picks is answered in seconds. A failure is not fatal: the
    next request loads the model itself.
    """
    try:
        from src.embedding_service import get_default_service
        from src.reranker import get_default_scorer

        get_default_service().model
        get_default_scorer().model
    except Exception:  # noqa: BLE001 - warming must never stop the server
        return


def _label(document_id: str, fallback: str) -> str:
    """The note's readable name: the last path segment of its storage id."""
    name = document_id.rsplit("/", 1)[-1] or fallback
    return name.replace("-", " ").replace("_", " ").strip() or fallback


def _cd(raw: str | bytes) -> str:
    """One chunk's text, whatever the driver returned."""
    return raw.decode("utf-8", "replace") if isinstance(raw, bytes) else raw


def _sampled_text(workspace: str, limit: int = TOPIC_SAMPLE) -> list[str]:
    """Chunks spread across the workspace by hash, so topics are not just page 1."""
    statement = sql_text(
        f"SELECT chunk_text FROM {CHUNKS_TABLE} "
        "WHERE document_id LIKE :prefix ORDER BY md5(chunk_id) LIMIT :limit"
    )
    with _engine().connect() as connection:
        rows = connection.execute(
            statement, {"prefix": f"hub/{workspace}/%", "limit": limit}
        ).all()

    return [_cd(row[0]).strip() for row in rows if _cd(row[0]).strip()]


def _json_object(raw: str) -> dict[str, object]:
    """The first JSON object in a reply, fenced or not."""
    fenced = re.search(r"```(?:json)?\s*([\s\S]*?)```", raw)
    candidate = fenced.group(1) if fenced else raw

    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError:
        start = candidate.find("{")
        end = candidate.rfind("}")
        if start < 0 or end <= start:
            raise KnowledgeError("The model replied without JSON.") from None
        parsed = json.loads(candidate[start : end + 1])

    if not isinstance(parsed, dict):
        raise KnowledgeError("The model replied with JSON that is not an object.")

    return parsed


def topics_for(workspace: str) -> AssistantTopics:
    """Name the topics one workspace's notes cover.

    Read from the notes themselves, so a newly uploaded PDF gets its own
    topics. When the model cannot be reached the note names stand in, which is
    still real content rather than a guess.

    Raises:
        KnowledgeError: ``workspace`` is blank.
        RuntimeError: ``DATABASE_URL`` is not set, or the database refused.
    """
    key = workspace.strip()
    if not key:
        raise KnowledgeError("Name a workspace to list its topics.")

    notes = _notes(key)
    if not notes:
        return AssistantTopics(
            workspace=key,
            topics=[],
            note="No notes are indexed for this subject yet.",
        )

    # A note that was re-uploaded since the last call changes the newest
    # upload time, so the cache cannot serve topics for text that is gone.
    stamp = max((note.uploaded for note in notes), default=None)
    cache_key = (key, len(notes), str(stamp))

    with _TOPIC_LOCK:
        cached = _TOPIC_CACHE.get(cache_key)
    if cached:
        return AssistantTopics(workspace=key, topics=cached)

    fallback = [_label(note.document, note.label) for note in notes[:6]]
    excerpts = _sampled_text(key)

    if not excerpts:
        return AssistantTopics(workspace=key, topics=fallback)

    listing = "\n\n".join(
        f"[{index}] {passage}" for index, passage in enumerate(excerpts, start=1)
    )
    prompt = (
        f"Subject: {key}, {len(notes)} note(s).\n\n"
        f"Excerpts:\n{listing}\n\n"
        "Name the topics these excerpts actually cover. Reply with JSON only, "
        'in exactly this shape: {"topics":["...","..."]} — 4 to 6 topics, each '
        "under six words, no numbering, no repeats."
    )

    try:
        payload = _json_object(_service().generate(_TOPIC_SYSTEM, prompt))
    except (LLMConfigError, LLMRequestError, LLMResponseError):
        return AssistantTopics(workspace=key, topics=fallback)

    raw = payload.get("topics")
    topics: list[str] = []
    for entry in raw if isinstance(raw, list) else []:
        if not isinstance(entry, str):
            continue
        clean = entry.strip().strip("-•0123456789. ").strip()
        if clean and clean.lower() not in {seen.lower() for seen in topics}:
            topics.append(clean)

    if not topics:
        return AssistantTopics(workspace=key, topics=fallback)

    topics = topics[:6]
    with _TOPIC_LOCK:
        _TOPIC_CACHE[cache_key] = topics

    return AssistantTopics(workspace=key, topics=topics)


def generate(request: AssistantRequest) -> AssistantResult:
    """Write one of the four outputs from the note passages that cover a topic.

    Raises:
        KnowledgeError: the workspace holds no notes, the topic has no passage,
            or the model replied in the wrong shape.
        LLMConfigError: no provider key is configured.
        LLMRequestError, LLMResponseError: the provider failed, on both keys.
        RuntimeError: ``DATABASE_URL`` is not set, or the database refused.
    """
    workspace = request.workspace.strip()
    topic = request.topic.strip()

    if not workspace:
        raise KnowledgeError("Name a workspace to generate from.")
    if not topic:
        raise KnowledgeError("Choose a topic to generate.")
    if request.mode not in _BRIEFS:
        raise KnowledgeError(f"{request.mode!r} is not one of the four modes.")

    notes = _notes(workspace)
    if not notes:
        raise KnowledgeError(
            "That subject has no indexed notes, so there is nothing to generate "
            "from. Upload a document in the knowledge hub first."
        )

    labels = {note.document: _label(note.document, note.label) for note in notes}
    stamp = str(max((note.uploaded for note in notes), default=None))
    cache_key = (workspace, topic.lower(), stamp)

    with _HITS_LOCK:
        hits = _HITS_CACHE.get(cache_key)

    if hits is None:
        reranker = _ScopedReranker(CrossEncoderReranker(), list(labels))
        hits = reranker.retrieve(
            topic, top_k=PASSAGE_COUNT, candidate_k=RERANK_CANDIDATES
        )
        if hits:
            with _HITS_LOCK:
                if len(_HITS_CACHE) >= _HITS_SIZE:
                    _HITS_CACHE.pop(next(iter(_HITS_CACHE)), None)
                _HITS_CACHE[cache_key] = hits

    if not hits:
        raise KnowledgeError(
            f'No passage in this subject covers "{topic}". Try another topic, or '
            "upload a note that covers it."
        )

    passages = "\n\n".join(
        f'[{labels.get(hit.document_id, "note")} · page {hit.page_number}]\n'
        f"{hit.text.strip()}"
        for hit in hits
    )
    brief = "\n".join(
        [
            f"Subject: {workspace}.",
            f"Topic: {topic}.",
            "Passages from the student's own notes:",
            passages,
            "",
            _BRIEFS[request.mode],
            f"Reply with JSON only, in exactly this shape: {_SCHEMAS[request.mode]}",
        ]
    )

    service = _service()
    payload = _json_object(
        service.generate(_SYSTEM, brief, max_tokens=_BUDGETS[request.mode])
    )

    first = hits[0]
    citation = AssistantCitation(
        source=f"{workspace} · {labels.get(first.document_id, 'note')}",
        page=first.page_number,
    )

    seen: set[tuple[str, int]] = set()
    sources: list[AssistantSource] = []
    for hit in hits:
        marker = (hit.document_id, hit.page_number)
        if marker in seen:
            continue
        seen.add(marker)
        excerpt = hit.text.strip().replace("\n", " ")
        sources.append(
            AssistantSource(
                document=hit.document_id,
                label=labels.get(hit.document_id, "note"),
                page=hit.page_number,
                excerpt=excerpt[:240] + ("…" if len(excerpt) > 240 else ""),
            )
        )

    return AssistantResult(
        workspace=workspace,
        topic=topic,
        mode=request.mode,
        model=service.model_name,
        citation=citation,
        sources=sources,
        payload=payload,
    )
