import {
  buildStudio,
  type RoadmapStep,
  type Explanation,
  type Flashcard,
  type ModeId,
  type QuizQuestion,
  type Studio,
} from "./assistant";
import type { Workspace } from "./workspaces";
import { API_URL } from "./api";

/*
  The four outputs are written on the server (`app/assistant.py`): the provider
  key stays there, and the passages — and so the citation page — come from the
  chunks the hub already indexed for the subject. The browser sends a topic and
  a mode and receives JSON.

  `listTopics` asks the same service which topics a subject's notes cover, so a
  newly uploaded note names its own topics instead of needing a table here.

  When the API cannot answer at all, `generateMode` returns the locally written
  draft and `remote: false`; the page shows what it has rather than an error.
*/

export type Generated = { studio: Studio; remote: boolean };

type Reply = {
  citation?: { source?: string; page?: number };
  payload?: unknown;
};

function str(value: unknown): string {
  return typeof value === "string" ? value.trim() : "";
}

function items(value: unknown): Record<string, unknown>[] {
  return Array.isArray(value)
    ? value.filter(
        (entry): entry is Record<string, unknown> =>
          typeof entry === "object" && entry !== null,
      )
    : [];
}

function asExplanation(
  base: Studio,
  payload: unknown,
): Explanation[] | null {
  const byDepth = new Map(
    items((payload as { depths?: unknown }).depths).map((entry) => [
      str(entry.depth),
      str(entry.body),
    ]),
  );

  const depths = ["plain", "standard", "deeper"] as const;
  const built: Explanation[] = [];

  for (const depth of depths) {
    const body = byDepth.get(depth);

    if (!body) {
      return null;
    }

    built.push({ depth, body, citation: base.citation });
  }

  return built;
}

function asQuiz(base: Studio, payload: unknown): QuizQuestion[] | null {
  const built: QuizQuestion[] = [];

  items((payload as { questions?: unknown }).questions).forEach(
    (entry, questionIndex) => {
      const prompt = str(entry.prompt);
      const options = Array.isArray(entry.options)
        ? entry.options.map(str).filter(Boolean)
        : [];

      if (!prompt || options.length < 2) {
        return;
      }

      const raw = typeof entry.answerIndex === "number" ? entry.answerIndex : 0;
      const answerIndex = Math.min(
        Math.max(Math.round(raw), 0),
        options.length - 1,
      );

      built.push({
        id: `${base.subject.id}-${questionIndex}`,
        prompt,
        options: options.map((text, optionIndex) => ({
          id: `${base.subject.id}-${questionIndex}-${optionIndex}`,
          text,
        })),
        answer: `${base.subject.id}-${questionIndex}-${answerIndex}`,
        note: str(entry.note),
        citation: base.citation,
      });
    },
  );

  return built.length > 0 ? built : null;
}

function asCards(base: Studio, payload: unknown): Flashcard[] | null {
  const built: Flashcard[] = [];

  items((payload as { cards?: unknown }).cards).forEach((entry, index) => {
    const front = str(entry.front);
    const back = str(entry.back);

    if (!front || !back) {
      return;
    }

    built.push({
      id: `${base.subject.id}-card-${index}`,
      front,
      back,
      citation: base.citation,
    });
  });

  return built.length > 0 ? built : null;
}

function asRoadmap(base: Studio, payload: unknown): RoadmapStep[] | null {
  const built: RoadmapStep[] = [];

  items((payload as { steps?: unknown }).steps).forEach((entry, index) => {
    const title = str(entry.title);
    const body = str(entry.body);

    if (!title || !body) {
      return;
    }

    built.push({ id: `${base.subject.id}-step-${index}`, title, body });
  });

  return built.length > 0 ? built : null;
}

function merge(base: Studio, mode: ModeId, payload: unknown): Studio | null {
  if (mode === "explanation") {
    const explanation = asExplanation(base, payload);
    return explanation ? { ...base, explanation } : null;
  }

  if (mode === "quiz") {
    const quiz = asQuiz(base, payload);
    return quiz ? { ...base, quiz } : null;
  }

  if (mode === "cards") {
    const cards = asCards(base, payload);
    return cards ? { ...base, cards } : null;
  }

  const roadmap = asRoadmap(base, payload);
  return roadmap ? { ...base, roadmap } : null;
}

/** The topics one subject's notes cover, read from the index by the API. */
export async function listTopics(
  workspaceId: string,
  signal?: AbortSignal,
): Promise<string[]> {
  const query = new URLSearchParams({ workspace: workspaceId });
  const response = await fetch(`${API_URL}/assistant/topics?${query}`, {
    signal,
  });

  if (!response.ok) {
    throw new Error(`Could not read this subject's topics (${response.status})`);
  }

  const payload = (await response.json()) as { topics?: unknown };
  const topics = Array.isArray(payload.topics) ? payload.topics : [];

  return topics
    .filter((entry): entry is string => typeof entry === "string")
    .map((entry) => entry.trim())
    .filter(Boolean);
}

export async function generateMode(
  workspace: Workspace,
  topic: string,
  mode: ModeId,
  signal?: AbortSignal,
): Promise<Generated> {
  const base = buildStudio(workspace, topic);

  try {
    const response = await fetch(`${API_URL}/assistant/generate`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal: signal ?? new AbortController().signal,
      body: JSON.stringify({ workspace: workspace.id, topic, mode }),
    });

    if (!response.ok) {
      throw new Error(`Model request failed (${response.status})`);
    }

    const reply = (await response.json()) as Reply;
    const cited: Studio = {
      ...base,
      citation: {
        source: reply.citation?.source || base.citation.source,
        page:
          typeof reply.citation?.page === "number" && reply.citation.page > 0
            ? reply.citation.page
            : base.citation.page,
      },
    };
    const studio = merge(cited, mode, reply.payload);

    if (!studio) {
      throw new Error("The model replied in an unexpected shape");
    }

    return { studio, remote: true };
  } catch {
    return { studio: base, remote: false };
  }
}
