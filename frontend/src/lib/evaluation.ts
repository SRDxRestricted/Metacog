import { API_URL } from "./api";
import type { AnswerStats } from "./listening";

/**
 * The reading of one answer, as the API returns it.
 *
 * `unverified` is the important field: those are quotes the model attributed
 * to the answer but which do not occur in it, so they were removed before
 * being shown. It is expected to be empty, and it is shown when it is not.
 */
export type Evaluation = {
  verdict: Verdict;
  score: number;
  rubric: RubricPoint[];
  strengths: string[];
  gaps: string[];
  modelAnswer: string;
  unverified: string[];
  model: string;
};

export type Verdict = "strong" | "solid" | "developing";

export type RubricPoint = {
  name: string;
  hit: boolean;
  evidence: string;
};

export type EvaluationRequest = {
  question: string;
  focus: string;
  answer: string;
  stats: AnswerStats;
};

/** Judging is slower than planning, and slower still on a cold provider. */
const REQUEST_TIMEOUT = 20000;

/**
 * The five steps a score falls in. Every score on the interview pages shows
 * the label from here, so a 45 reads the same in the live feedback and in the
 * final result.
 */
export const SCORE_BANDS = [
  { min: 80, label: "Strong" },
  { min: 60, label: "Solid" },
  { min: 40, label: "Developing" },
  { min: 20, label: "Building" },
  { min: 0, label: "Starting out" },
] as const;

/** The label for one score: 0–19, 20–39, 40–59, 60–79 and 80–100. */
export function scoreBand(value: number): string {
  const bounded = Math.max(0, Math.min(100, Math.round(value)));

  return (
    SCORE_BANDS.find((entry) => bounded >= entry.min) ??
    SCORE_BANDS[SCORE_BANDS.length - 1]!
  ).label;
}

function verdictFor(score: number): Verdict {
  return score >= 80 ? "strong" : score >= 60 ? "solid" : "developing";
}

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

function parseEvaluation(value: unknown): Evaluation | null {
  if (!value || typeof value !== "object") {
    return null;
  }

  const data = value as Record<string, unknown>;
  const score = data.score;

  if (typeof score !== "number" || !Number.isFinite(score)) {
    return null;
  }

  const rubric: RubricPoint[] = [];

  if (Array.isArray(data.rubric)) {
    for (const row of data.rubric) {
      if (!row || typeof row !== "object") {
        continue;
      }

      const point = row as Record<string, unknown>;

      if (typeof point.name !== "string" || !point.name.trim()) {
        continue;
      }

      rubric.push({
        name: point.name.trim(),
        hit: point.hit === true,
        evidence: typeof point.evidence === "string" ? point.evidence.trim() : "",
      });
    }
  }

  if (rubric.length === 0) {
    return null;
  }

  const bounded = Math.max(0, Math.min(100, Math.round(score)));
  const verdict = data.verdict;

  return {
    score: bounded,
    verdict:
      verdict === "strong" || verdict === "solid" || verdict === "developing"
        ? verdict
        : verdictFor(bounded),
    rubric,
    strengths: parseStrings(data.strengths, 2),
    gaps: parseStrings(data.gaps, 3),
    modelAnswer:
      typeof data.model_answer === "string" ? data.model_answer.trim() : "",
    unverified: parseStrings(data.unverified_evidence, 6),
    model: typeof data.model === "string" ? data.model : "",
  };
}

/**
 * The reading of one answer, or `null` when the API is not running, refuses
 * the request or returns something unusable. The caller says feedback is
 * unavailable and keeps the answer, so nothing is lost.
 */
export async function requestEvaluation(
  request: EvaluationRequest,
): Promise<Evaluation | null> {
  const controller = new AbortController();
  const timer = window.setTimeout(() => controller.abort(), REQUEST_TIMEOUT);

  try {
    const response = await fetch(`${API_URL}/interview/evaluate`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question: request.question,
        focus: request.focus,
        answer: request.answer,
        stats: request.stats,
      }),
      signal: controller.signal,
    });

    if (!response.ok) {
      return null;
    }

    return parseEvaluation(await response.json());
  } catch {
    return null;
  } finally {
    window.clearTimeout(timer);
  }
}
