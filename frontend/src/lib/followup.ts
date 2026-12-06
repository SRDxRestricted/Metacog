import { API_URL } from "./api";
import type { AnswerStats } from "./listening";

/**
 * The follow-up question: one answer, read for what it left out.
 *
 * After an answer is captured, the API reads it for a mistake (something
 * wrong), a flaw (something unsupported, contradictory or dodged) or a
 * hesitation (hedging, pauses, fillers), and returns the one question an
 * interviewer would ask next — or nothing at all:
 *
 *   answer + speech figures
 *              │  POST /interview/followup
 *              ▼
 *   { status: "asked", followup }  ──▶  the question, inserted after the answer
 *   { status: "none" }              ──▶  the answer is sound, say so
 *   { status: "failed" }            ──▶  the API is unavailable, say so
 *
 * The three outcomes are kept apart on purpose: "nothing worth probing" and
 * "the API is down" are different facts, and pretending one is the other is
 * how a loop ends up telling the candidate their answer was fine when it was
 * never read.
 */

export type FollowupKind = "mistake" | "flaw" | "hesitation";

export type Followup = {
  /** The exact question, one sentence. */
  text: string;
  /** What it goes after: a wrong answer, a weak one or a hedge. */
  kind: FollowupKind;
  /** One line naming what is wrong with the answer. */
  probe: string;
  /** The words of the answer the question is about, when there are some. */
  quote: string;
};

export type FollowupRequest = {
  question: string;
  focus: string;
  answer: string;
  stats: AnswerStats;
  role: string | null;
  subject: string | null;
  /** Follow-ups already asked, so the same probe is not asked twice. */
  asked: string[];
};

export type FollowupResult =
  | { status: "asked"; followup: Followup }
  | { status: "none" }
  | { status: "failed" };

const REQUEST_TIMEOUT = 25000;

const KINDS: FollowupKind[] = ["mistake", "flaw", "hesitation"];

function text(value: unknown, limit: number): string {
  return typeof value === "string" ? value.trim().slice(0, limit) : "";
}

function parseFollowup(value: unknown): Followup | null {
  if (!value || typeof value !== "object") {
    return null;
  }

  const row = value as Record<string, unknown>;
  const body = text(row.text, 400);
  const kind = row.kind;

  if (!body || !KINDS.includes(kind as FollowupKind)) {
    return null;
  }

  return {
    text: body,
    kind: kind as FollowupKind,
    probe: text(row.probe, 200),
    quote: text(row.quote, 300),
  };
}

/**
 * The one follow-up this answer deserves, or why there is none.
 *
 * `stats` is what the recorder measured, so the API can tell a hesitation
 * from a firm answer instead of guessing at one.
 */
export async function requestFollowup(
  request: FollowupRequest,
): Promise<FollowupResult> {
  const controller = new AbortController();
  const timer = window.setTimeout(() => controller.abort(), REQUEST_TIMEOUT);

  try {
    const response = await fetch(`${API_URL}/interview/followup`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(request),
      signal: controller.signal,
    });

    if (!response.ok) {
      return { status: "failed" };
    }

    const data = (await response.json()) as { followup?: unknown };
    const row = data.followup;

    if (row === null || row === undefined) {
      return { status: "none" };
    }

    const followup = parseFollowup(row);

    return followup ? { status: "asked", followup } : { status: "failed" };
  } catch {
    return { status: "failed" };
  } finally {
    window.clearTimeout(timer);
  }
}
