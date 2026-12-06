/**
 * What an answer measured, once it was heard.
 *
 * Capture lives next door now:
 *
 *   AnswerRecorder (./recorder)  ──▶  MediaRecorder  ──▶  a recording
 *          │
 *          │  POST /interview/transcribe   (./transcribe)
 *          ▼
 *   text + timing  ──▶  measureAnswer(transcript, timing)  ──▶  statistics
 *
 * Why the browser's own `SpeechRecognition` is not here any more
 * --------------------------------------------------------------
 * It is a network service inside the browser. On some machines and networks it
 * ends the session the moment it starts (`onend` with no result, or `network`),
 * which is exactly what "the microphone switches off as soon as I press start"
 * looked like: permission, device and restarts were all fine, and the service
 * itself was gone. A recording only needs the microphone, and the API turns it
 * into text with Whisper, so capture can no longer fail that way.
 *
 * The measurable part is still pure
 * ---------------------------------
 * `measureAnswer` takes a transcript and a timing and nothing else: no
 * microphone, no browser and no clock, so the numbers can be tested and
 * reasoned about on their own.
 *
 * * Pauses come from the words' timestamps, not from the text, and the
 *   recorder's restart never counts as a pause.
 * * Fillers are a lexical count, not a model. It is a signal, not a verdict.
 */

export type AnswerTiming = {
  /** Seconds between starting and stopping the recording. */
  seconds: number;
  /** Gaps of `PAUSE_SECONDS` or more between words, counted. */
  pauses: number;
  /** The longest such gap, in seconds (one decimal). */
  longestPause: number;
};

export type AnswerStats = {
  seconds: number;
  words: number;
  /** Words per minute; `0` when nothing was said or nothing was timed. */
  wordsPerMinute: number;
  pauses: number;
  longestPause: number;
  fillers: number;
  /** Fillers per 100 words, one decimal. */
  fillerRate: number;
  /** Nothing was said: the stats are not worth showing. */
  empty: boolean;
};

/** Why the microphone cannot be used, or produced nothing. */
export type MicProblem = "unsupported" | "denied" | "unavailable" | "network";

/**
 * Where the answer is: `starting` is the permission prompt, `listening` is an
 * open microphone, and `transcribing` means it was closed and the recording is
 * being turned into text (`idle` means the panel is not capturing).
 */
export type ListenerStatus = "idle" | "starting" | "listening" | "transcribing";

const FILLERS =
  /\b(?:um+|uh+|erm?|hmm+|you know|i mean|sort of|kind of|basically|actually|literally)\b/gi;

/** How many filler words a transcript holds (a count, not a judgement). */
export function countFillers(text: string): number {
  return text.match(FILLERS)?.length ?? 0;
}

/**
 * The statistics of one spoken answer.
 *
 * Pure: no microphone, no browser and no clock, so the numbers can be tested
 * and reasoned about on their own.
 */
export function measureAnswer(
  transcript: string,
  timing: AnswerTiming,
): AnswerStats {
  const text = transcript.replace(/\s+/g, " ").trim();
  const words = text ? text.split(" ").length : 0;
  const minutes = timing.seconds / 60;
  const fillers = countFillers(text);

  return {
    seconds: timing.seconds,
    words,
    wordsPerMinute: minutes > 0 ? Math.round(words / minutes) : 0,
    pauses: timing.pauses,
    longestPause: timing.longestPause,
    fillers,
    fillerRate: words > 0 ? Math.round((fillers / words) * 1000) / 10 : 0,
    empty: words === 0,
  };
}
