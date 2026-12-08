"""Prompt text for grounded answer generation — stage 8.

Holds the instructions, the citation label format and the context formatting
that stage 8 sends to the language model, so no prompt text lives in
application logic and one place owns the wording::

    SOURCES
      (1) [Source: handbook, Page: 4]
      Layer norm rescales the hidden vector ...
      (2) [Source: handbook, Page: 7]
      RMSNorm drops the mean subtraction ...

    QUESTION: how is layer norm computed?

Design notes
------------
* **Grounding first.** The system prompt says the sources are the only
  evidence: no outside knowledge, no guessing. If the sources do not answer
  the question, the model must reply with exactly
  :data:`INSUFFICIENT_CONTEXT_ANSWER`, which is a sentence a caller can
  detect instead of a made-up answer.
* **Citations are labels, not prose.** Every source block is introduced by
  :func:`citation_label`, ``[Source: document_id, Page: page_number]``, the
  same text the model is told to quote, so a citation it writes can be
  matched against the sources that were actually supplied (stage 8's
  generator drops any other citation).
* **The context carries only what was reranked.** :func:`build_context`
  labels the chunks in the order stage 7 returned them, with their own
  document id and page number, and adds no text of its own.
* **Prompts are pure functions of their arguments.** Nothing here reads the
  database, a model or the environment, so a test can assert the exact text
  that reached the model.

Example
-------
>>> from src.prompts import build_context, build_user_prompt
>>> print(build_user_prompt("how is layer norm computed?", build_context(hits)))
"""

from __future__ import annotations

from collections.abc import Sequence

from src.reranker import RerankedChunk

__all__ = [
    "INSUFFICIENT_CONTEXT_ANSWER",
    "SYSTEM_INSTRUCTIONS",
    "build_context",
    "build_system_prompt",
    "build_user_prompt",
    "citation_label",
]

#: The sentence the model must answer with when the sources do not answer the
#: question, and the answer stage 8 returns when retrieval finds nothing.
INSUFFICIENT_CONTEXT_ANSWER = (
    "The provided context does not contain enough information to answer "
    "this question."
)

#: The system instructions, with the refusal sentence substituted by
#: :func:`build_system_prompt`.
SYSTEM_INSTRUCTIONS = """You answer questions about the supplied sources.

Rules:
1. Use only the SOURCES below. Do not use outside knowledge and do not guess.
2. Support every factual statement with a citation copied from the source it
   came from, in exactly this format: [Source: <document_id>, Page: <page_number>]
3. Cite only a document and page that appear in SOURCES. Never invent a
   document, a page number or a citation.
4. If the sources do not contain the answer, reply with exactly this sentence
   and nothing else — no bold, no bullets, no added words: "{insufficient}"
5. Be concise and answer in your own words; quote only what is necessary.
6. Write for a reader, not as one block of text:
   - Start with one short sentence that answers the question directly.
   - When the answer has several parts, list them as "- " bullets, each
     opening with a short bold lead-in, e.g.
     "- **Query processing:** chooses an efficient plan ...".
   - Use **bold** for the name of a term, component or role, and for nothing
     else. Do not bold whole sentences.
   - Separate paragraphs with one blank line.
7. Put each citation at the end of the sentence it supports, outside any bold
   text, exactly as the source is labelled.
8. Do not use headings (#), tables, code fences or nested lists."""


def build_system_prompt() -> str:
    """The system prompt, including the exact refusal sentence."""
    return SYSTEM_INSTRUCTIONS.format(
        insufficient=INSUFFICIENT_CONTEXT_ANSWER
    )


def citation_label(document_id: str, page_number: int) -> str:
    """The citation text for a source: what the model must quote."""
    return f"[Source: {document_id}, Page: {page_number}]"


def build_context(hits: Sequence[RerankedChunk]) -> str:
    """Numbered source blocks for the reranked chunks, best first.

    Each block is the chunk's own citation label followed by its text, so the
    model can copy a label and the generator can match it against the chunks
    that were supplied. An empty sequence gives an empty string.
    """
    return "\n\n".join(
        f"({position}) {citation_label(hit.document_id, hit.page_number)}\n"
        f"{hit.text.strip()}"
        for position, hit in enumerate(hits, start=1)
    )


def build_user_prompt(question: str, context: str) -> str:
    """The user prompt: the sources, then the question and the rules."""
    return (
        "SOURCES\n\n"
        f"{context}\n\n"
        f"QUESTION: {question}\n\n"
        "Answer the question using only the sources above, and cite each "
        "statement with [Source: <document_id>, Page: <page_number>] exactly "
        "as the source is labelled. If the sources do not contain the "
        "answer, reply with the sentence given in your instructions."
    )
