import { API_URL } from "./api";
import type { Verdict } from "./evaluation";
import type { AnswerStats } from "./listening";

/**
 * The reading of one whole interview, as the API returns it.
 *
 * The overall score is the mean of `questions[].score` and was computed on the
 * server, so this screen can not show a band its own rows contradict.
 */
export type InterviewReport = {
  score: number;
  verdict: Verdict;
  questions: ReportQuestion[];
  themes: ReportTheme[];
  nextSteps: string[];
  summary: string;
  model: string;
};

export type ReportQuestion = {
  index: number;
  focus: string;
  score: number;
  gap: string;
};

export type ReportTheme = {
  name: string;
  detail: string;
};

export type ReportRequest = {
  role: string | null;
  subject: string | null;
  minutes: number;
  answers: {
    question: string;
    focus: string;
    answer: string;
    stats: AnswerStats;
  }[];
};

/** Reading a whole interview takes longer than reading one answer. */
const REQUEST_TIMEOUT = 40000;

function parseStrings(value: unknown, limit: number): string[] {
  if (!Array.isArray(value)) {
    return [];
  }

  const out: string[] = [];

  for (const row of value) {
    if (typeof row !== "string") {
      continue;
    }

    const text = row.trim();

    if (text) {
      out.push(text);
    }

    if (out.length === limit) {
      break;
    }
  }

  return out;
}

function parseReport(value: unknown): InterviewReport | null {
  if (!value || typeof value !== "object") {
    return null;
  }

  const data = value as Record<string, unknown>;
  const score = data.score;

  if (typeof score !== "number" || !Number.isFinite(score)) {
    return null;
  }

  const questions: ReportQuestion[] = [];

  if (Array.isArray(data.questions)) {
    for (const row of data.questions) {
      if (!row || typeof row !== "object") {
        continue;
      }

      const question = row as Record<string, unknown>;
      const index = question.index;
      const points = question.score;

      if (typeof index !== "number" || typeof points !== "number") {
        continue;
      }

      questions.push({
        index,
        focus: typeof question.focus === "string" ? question.focus : "Interview",
        score: Math.max(0, Math.min(100, Math.round(points))),
        gap: typeof question.gap === "string" ? question.gap.trim() : "",
      });
    }
  }

  if (questions.length === 0) {
    return null;
  }

  const themes: ReportTheme[] = [];

  if (Array.isArray(data.themes)) {
    for (const row of data.themes) {
      if (!row || typeof row !== "object") {
        continue;
      }

      const theme = row as Record<string, unknown>;

      if (typeof theme.name !== "string" || !theme.name.trim()) {
        continue;
      }

      themes.push({
        name: theme.name.trim(),
        detail: typeof theme.detail === "string" ? theme.detail.trim() : "",
      });
    }
  }

  const bounded = Math.max(0, Math.min(100, Math.round(score)));
  const verdict = data.verdict;

  return {
    score: bounded,
    verdict:
      verdict === "strong" || verdict === "solid" || verdict === "developing"
        ? verdict
        : bounded >= 80
          ? "strong"
          : bounded >= 60
            ? "solid"
            : "developing",
    questions,
    themes,
    nextSteps: parseStrings(data.next_steps, 3),
    summary: typeof data.summary === "string" ? data.summary.trim() : "",
    model: typeof data.model === "string" ? data.model : "",
  };
}

/**
 * The reading of the whole interview, or `null` when the API is not running,
 * refuses the request or returns something unusable. The caller then says the
 * report is unavailable and keeps every answer it has.
 */
export async function requestReport(
  request: ReportRequest,
): Promise<InterviewReport | null> {
  if (request.answers.length === 0) {
    return null;
  }

  const controller = new AbortController();
  const timer = window.setTimeout(() => controller.abort(), REQUEST_TIMEOUT);

  try {
    const response = await fetch(`${API_URL}/interview/report`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(request),
      signal: controller.signal,
    });

    if (!response.ok) {
      return null;
    }

    return parseReport(await response.json());
  } catch {
    return null;
  } finally {
    window.clearTimeout(timer);
  }
}
