import {
  buildStudio,
  type AdaptationRow,
  type Explanation,
  type Flashcard,
  type ModeId,
  type QuizQuestion,
  type Studio,
} from "./assistant";
import type { Workspace } from "./workspaces";

/*
  The key never reaches the browser: vite.config.ts proxies /api/llm to the
  provider and attaches the Authorization header on the dev/preview server.
  If the proxy or the model is unavailable, the caller falls back to the
  locally written draft so the page still answers.
*/

const ENDPOINT = "/api/llm/chat/completions";
const MODEL = "openai/gpt-oss-120b";

const SYSTEM =
  "You are Metacog's study assistant. You write only from the course material you are given, in plain academic English, with no markdown and no invented page numbers. Never invent dates, names, schools or readings the material does not give: when the brief is thin, keep every claim general and say what the passage would have to show.";

const BRIEFS: Record<ModeId, string> = {
  explanation:
    "Write exactly three explanations of the topic: plain (about 90 words, no jargon), standard (about 130 words, in course language) and deeper (about 140 words, naming what the reading leaves open). Each stands on its own.",
  quiz:
    "Write exactly three multiple-choice questions on the topic, four options each, one clearly correct. answerIndex is the zero-based index of the correct option. note is one sentence explaining the answer.",
  cards:
    "Write exactly four flashcards. front is a prompt under twelve words; back is a full-sentence answer that would satisfy a marker.",
  adaptation:
    "Write exactly four rows describing how the study order adapts to the student's results. Use the labels Starting point, Retires first, Returns first, Next question. value is short (under six words); note is one or two sentences.",
};

const SCHEMAS: Record<ModeId, string> = {
  explanation:
    '{"depths":[{"depth":"plain","body":"..."},{"depth":"standard","body":"..."},{"depth":"deeper","body":"..."}]}',
  quiz: '{"questions":[{"prompt":"...","options":["...","...","...","..."],"answerIndex":0,"note":"..."}]}',
  cards: '{"cards":[{"front":"...","back":"..."}]}',
  adaptation: '{"rows":[{"label":"...","value":"...","note":"..."}]}',
};

export type Generated = { studio: Studio; remote: boolean };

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

function unwrap(raw: string): unknown {
  const fenced = raw.match(/```(?:json)?\s*([\s\S]*?)```/);

  return JSON.parse(fenced?.[1] ?? raw);
}

async function askModel(brief: string, signal: AbortSignal): Promise<unknown> {
  const response = await fetch(ENDPOINT, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    signal,
    body: JSON.stringify({
      model: MODEL,
      temperature: 0.4,
      max_tokens: 1400,
      reasoning_effort: "low",
      response_format: { type: "json_object" },
      messages: [
        { role: "system", content: SYSTEM },
        { role: "user", content: brief },
      ],
    }),
  });

  if (!response.ok) {
    throw new Error(`Model request failed (${response.status})`);
  }

  const payload = (await response.json()) as {
    choices?: { message?: { content?: string } }[];
  };
  const content = payload.choices?.[0]?.message?.content;

  if (!content) {
    throw new Error("The model returned nothing");
  }

  return unwrap(content);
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

function asAdaptation(payload: unknown): AdaptationRow[] | null {
  const built: AdaptationRow[] = [];

  items((payload as { rows?: unknown }).rows).forEach((entry) => {
    const label = str(entry.label);
    const value = str(entry.value);

    if (!label || !value) {
      return;
    }

    built.push({ label, value, note: str(entry.note) });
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

  const adaptation = asAdaptation(payload);
  return adaptation ? { ...base, adaptation } : null;
}

function briefFor(workspace: Workspace, topic: string, mode: ModeId, page: number) {
  return [
    `Subject: ${workspace.title} (${workspace.code}).`,
    `Course description: ${workspace.summary}`,
    `Source document: ${workspace.source}, page ${page}.`,
    `Topic: ${topic}.`,
    BRIEFS[mode],
    `Reply with JSON only, in exactly this shape: ${SCHEMAS[mode]}`,
  ].join("\n");
}

export async function generateMode(
  workspace: Workspace,
  topic: string,
  mode: ModeId,
  signal?: AbortSignal,
): Promise<Generated> {
  const base = buildStudio(workspace, topic);

  try {
    const payload = await askModel(
      briefFor(workspace, topic, mode, base.citation.page),
      signal ?? new AbortController().signal,
    );
    const studio = merge(base, mode, payload);

    if (!studio) {
      throw new Error("The model replied in an unexpected shape");
    }

    return { studio, remote: true };
  } catch {
    return { studio: base, remote: false };
  }
}
