/**
 * Reading the interview's questions aloud, through the API's voice.
 *
 * The browser's own speech synthesis is the operating system's voice, and on
 * Windows that is the robotic Microsoft one. The interviewer is rendered by
 * Orpheus instead, on the server, so the key stays there and every machine
 * hears the same voice:
 *
 *     question line  ──▶  POST /interview/speech  ──▶  WAV  ──▶  <audio>
 *
 * It is muted until the listener turns it on, and both that choice and the
 * chosen voice are remembered, so a practice session in a shared room never
 * starts talking on its own.
 *
 * Notes for whoever changes this
 * ------------------------------
 * * The speech model reads at most 200 characters per request, so a question
 *   is split at sentence — then word — boundaries and played piece by piece.
 * * `cancel()` bumps a token that every pending step checks, and stops the
 *   element already playing. Without it the previous question keeps talking
 *   over the next one, which is the classic defect of a spoken loop.
 * * Object URLs are revoked when their piece ends; one per question would
 *   otherwise be held for the life of the tab.
 * * Playback needs a user gesture. Turning the voice on is one, which is why
 *   the loop starts muted and the listener opts in.
 */

import { API_URL } from "./api";

export type SpeakOptions = {
  onStart?: () => void;
  onEnd?: () => void;
  onError?: () => void;
};

export type VoiceChoice = {
  name: string;
  label: string;
};

/** The voices the speech model offers, the interviewer's own first. */
export const VOICES: VoiceChoice[] = [
  { name: "troy", label: "Troy · male" },
  { name: "daniel", label: "Daniel · male" },
  { name: "austin", label: "Austin · male" },
  { name: "hannah", label: "Hannah · female" },
  { name: "diana", label: "Diana · female" },
  { name: "autumn", label: "Autumn · female" },
];

const PREFERENCE_KEY = "metacog.interview.voice";

const VOICE_KEY = "metacog.interview.voiceName";

/** The most characters the speech model reads in one request. */
const MAX_PIECE = 200;

/** The pause between two pieces of one question, in milliseconds. */
const PIECE_PAUSE = 220;

const SPEECH_TIMEOUT = 30000;

/** Split `text` into pieces the speech model accepts, at natural boundaries. */
function pieces(text: string, limit = MAX_PIECE): string[] {
  const out: string[] = [];
  let rest = text.trim();

  while (rest.length > limit) {
    const window = rest.slice(0, limit + 1);
    const boundary = Math.max(
      window.lastIndexOf(". "),
      window.lastIndexOf("? "),
      window.lastIndexOf("! "),
      window.lastIndexOf("; "),
      window.lastIndexOf(", "),
      window.lastIndexOf(" "),
    );
    const cut = boundary > 0 ? boundary + 1 : limit;

    out.push(rest.slice(0, cut).trim());
    rest = rest.slice(cut).trim();
  }

  if (rest) {
    out.push(rest);
  }

  return out;
}

function wait(ms: number): Promise<void> {
  return new Promise((resolve) => {
    window.setTimeout(resolve, ms);
  });
}

class QuestionSpeaker {
  private preferred: string | null = null;

  private token = 0;

  private element: HTMLAudioElement | null = null;

  private objectUrl: string | null = null;

  /** Rendered lines, so stepping back to a question plays it instantly. */
  private readonly cache = new Map<string, Blob>();

  /** Whether this browser can play audio at all. */
  get supported(): boolean {
    return typeof window !== "undefined" && typeof window.Audio === "function";
  }

  /** The voices offered, best first. There is nothing to load, so no callback. */
  watch(_listener: () => void): () => void {
    return () => undefined;
  }

  voices(): VoiceChoice[] {
    return VOICES;
  }

  /** The voice that would be used right now. */
  currentVoice(): string {
    return this.preferred ?? VOICES[0]!.name;
  }

  /** Use `name` from now on, or the default one when `null`. */
  setVoice(name: string | null): void {
    this.preferred = name;
  }

  /** Nothing to warm: the voices are fixed and rendered on demand. */
  prepare(): void {
    // Kept so the caller does not need to know how the voice is produced.
  }

  /**
   * Speak `text` from the start, replacing anything already speaking.
   *
   * Returns `false` when there is nothing to say, in which case no callback
   * fires.
   */
  speak(text: string, options: SpeakOptions = {}): boolean {
    const value = text.trim();

    if (!value) {
      return false;
    }

    this.cancel();

    const token = this.token;

    void this.play(pieces(value), token, options);

    return true;
  }

  /** Stop whatever is speaking; safe to call when nothing is. */
  cancel(): void {
    this.token += 1;

    const element = this.element;

    this.element = null;

    if (element) {
      element.pause();
      element.removeAttribute("src");
    }

    if (this.objectUrl) {
      URL.revokeObjectURL(this.objectUrl);
      this.objectUrl = null;
    }
  }

  /** Fetch one piece, from memory when it was rendered before. */
  private async render(piece: string, voice: string): Promise<Blob> {
    const key = `${voice}:${piece}`;
    const remembered = this.cache.get(key);

    if (remembered) {
      return remembered;
    }

    const controller = new AbortController();
    const timer = window.setTimeout(() => controller.abort(), SPEECH_TIMEOUT);

    try {
      const response = await fetch(`${API_URL}/interview/speech`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text: piece, voice }),
        signal: controller.signal,
      });

      if (!response.ok) {
        throw new Error(`speech failed: ${response.status}`);
      }

      const blob = await response.blob();

      if (blob.size === 0) {
        throw new Error("speech returned no audio");
      }

      this.cache.set(key, blob);

      return blob;
    } finally {
      window.clearTimeout(timer);
    }
  }

  /** Play one rendered piece, resolving when it ends. */
  private async playPiece(blob: Blob, token: number): Promise<void> {
    if (token !== this.token) {
      return;
    }

    const url = URL.createObjectURL(blob);
    const element = new Audio(url);

    element.preload = "auto";
    this.element = element;
    this.objectUrl = url;

    await new Promise<void>((resolve, reject) => {
      element.onended = () => resolve();
      element.onerror = () => reject(new Error("the audio could not be played"));

      void element.play().catch(reject);
    });

    if (this.objectUrl === url) {
      URL.revokeObjectURL(url);
      this.objectUrl = null;
    }

    if (this.element === element) {
      this.element = null;
    }
  }

  private async play(
    list: string[],
    token: number,
    options: SpeakOptions,
  ): Promise<void> {
    const voice = this.currentVoice();

    try {
      for (const [position, piece] of list.entries()) {
        if (token !== this.token) {
          return;
        }

        const blob = await this.render(piece, voice);

        if (token !== this.token) {
          return;
        }

        if (position === 0) {
          options.onStart?.();
        }

        await this.playPiece(blob, token);

        if (token !== this.token) {
          return;
        }

        if (position < list.length - 1) {
          await wait(PIECE_PAUSE);
        }
      }

      if (token === this.token) {
        options.onEnd?.();
      }
    } catch {
      if (token === this.token) {
        options.onError?.();
      }
    }
  }
}

/** The one shared speaker for the interview loop. */
export const speech = new QuestionSpeaker();

/** Whether the listener asked for the questions to be read aloud (default no). */
export function readVoicePreference(): boolean {
  try {
    return window.localStorage.getItem(PREFERENCE_KEY) === "on";
  } catch {
    return false;
  }
}

/** Remember the listener's choice across sessions and pages. */
export function writeVoicePreference(enabled: boolean): void {
  try {
    window.localStorage.setItem(PREFERENCE_KEY, enabled ? "on" : "off");
  } catch {
    // Private mode or a blocked store: the loop still works, just forgetful.
  }
}

/** The voice the listener chose by name, or `null` for the default one. */
export function readVoiceName(): string | null {
  try {
    return window.localStorage.getItem(VOICE_KEY) || null;
  } catch {
    return null;
  }
}

/** Remember the chosen voice; `null` returns to the default one. */
export function writeVoiceName(name: string | null): void {
  try {
    if (name) {
      window.localStorage.setItem(VOICE_KEY, name);
    } else {
      window.localStorage.removeItem(VOICE_KEY);
    }
  } catch {
    // Private mode or a blocked store: the choice is not remembered.
  }
}
