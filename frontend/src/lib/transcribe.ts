import { API_URL } from "./api";
import type { AnswerTiming } from "./listening";

/**
 * Turning a recording into the answer's text.
 *
 * The bytes `AnswerRecorder` produced are posted to `/interview/transcribe`,
 * which forwards them to Whisper (see `app/transcription.py`) and returns the
 * text with the word timestamps the pauses are measured from. Nothing is
 * invented here: a recording that cannot be transcribed comes back as `null`,
 * and the caller says so instead of guessing at what was said.
 */

export type Transcription = {
  text: string;
  timing: AnswerTiming;
};

/** A two-minute answer takes a while to transcribe; this is generous, not tight. */
const REQUEST_TIMEOUT = 90000;

function number(value: unknown, limit: number): number {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    return 0;
  }

  return Math.max(0, Math.min(limit, value));
}

function parseTranscription(value: unknown, seconds: number): Transcription | null {
  if (!value || typeof value !== "object") {
    return null;
  }

  const data = value as Record<string, unknown>;

  if (typeof data.text !== "string") {
    return null;
  }

  return {
    text: data.text.trim(),
    timing: {
      seconds,
      pauses: Math.round(number(data.pauses, 600)),
      longestPause: Math.round(number(data.longest_pause, 600) * 10) / 10,
    },
  };
}

/**
 * The text of one recording, or `null` when the API could not transcribe it.
 *
 * `seconds` is the recorder's own clock, so the words-per-minute figure is the
 * time the candidate actually spoke rather than the provider's estimate.
 */
export async function requestTranscription(
  blob: Blob,
  seconds: number,
): Promise<Transcription | null> {
  const controller = new AbortController();
  const timer = window.setTimeout(() => controller.abort(), REQUEST_TIMEOUT);

  try {
    const response = await fetch(`${API_URL}/interview/transcribe`, {
      method: "POST",
      headers: { "Content-Type": blob.type || "audio/webm" },
      body: blob,
      signal: controller.signal,
    });

    if (!response.ok) {
      return null;
    }

    return parseTranscription(await response.json(), seconds);
  } catch {
    return null;
  } finally {
    window.clearTimeout(timer);
  }
}
