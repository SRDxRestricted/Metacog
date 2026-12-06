/**
 * Reading the interview's questions aloud, through the browser's own speech
 * synthesis. There is no audio file, no API key and no server in this path:
 *
 *     question text  ──▶  SpeechSynthesisUtterance  ──▶  the device's voice
 *
 * It is muted until the listener turns it on, and both that choice and the
 * chosen voice are remembered, so a practice session in a shared room never
 * starts talking on its own.
 *
 * Why the voice is scored, not just picked
 * ---------------------------------------
 * The obvious choice — `speechSynthesis.getVoices()[0]`, or the voice marked
 * `default` — is the operating system's voice, and on Windows that is the
 * robotic Microsoft one. Chrome's "Google …" voices are network voices and
 * sound dramatically more human, so they are ranked first and the known
 * robotic ones are ranked last, unless the listener picks a voice by name.
 *
 * Other notes for whoever changes this
 * ------------------------------------
 * * `cancel()` before every utterance. A previous question finishing over the
 *   new one is the classic defect of this API: `speak()` queues, it does not
 *   replace.
 * * The voice list loads asynchronously. `getVoices()` is empty on the first
 *   call in Chrome and fills in later, hence `watch` — a voice chosen only
 *   once stays silent forever.
 * * `cancel()` reports itself as an error (`canceled` / `interrupted`). Those
 *   are not failures and must not reach `onError`, because the caller already
 *   reset its own state when it cancelled.
 * * Safari only speaks from a real click. The first attempt after mounting may
 *   be ignored there; the caller offers a "Play question" button, which is a
 *   gesture, so a second press works.
 * * `supported` is false in browsers without the API: the caller then hides
 *   the controls and keeps its text-only loop.
 */

export type SpeakOptions = {
  rate?: number;
  pitch?: number;
  onStart?: () => void;
  onEnd?: () => void;
  onError?: () => void;
};

export type VoiceChoice = {
  name: string;
  label: string;
};

const PREFERENCE_KEY = "metacog.interview.voice";

const VOICE_KEY = "metacog.interview.voiceName";

const DEFAULT_RATE = 0.92;

const DEFAULT_PITCH = 1.0;

/** Names that sound more like a person than a synthesiser. */
const PREFERRED_VOICES =
  /google|natural|neural|enhanced|premium|samantha|serena|daniel|karen|moira|tessa|ava|allison|siri|aria|jenny/i;

/** The operating system's stock voices, which are the robotic ones. */
const STOCK_VOICES =
  /microsoft\s+(david|zira|mark|hazel|george|susan|richard|linda)|espeak|compact|novelty|albert|bad news|bells|boing|bubbles|cellos|good news|jester|organ|superstar|trinoids|whisper|woody|zarvox/i;

function scoreVoice(voice: SpeechSynthesisVoice): number {
  let score = 0;

  if (/^en/i.test(voice.lang)) {
    score += 4;
  }

  // A network voice is usually the good one; a device voice is the stock one.
  if (!voice.localService) {
    score += 3;
  }

  if (PREFERRED_VOICES.test(voice.name)) {
    score += 6;
  }

  if (STOCK_VOICES.test(voice.name)) {
    score -= 8;
  }

  return score;
}

function chooseVoice(
  voices: SpeechSynthesisVoice[],
  preferred: string | null,
): SpeechSynthesisVoice | null {
  if (preferred) {
    const exact = voices.find((voice) => voice.name === preferred);

    if (exact) {
      return exact;
    }
  }

  const english = voices.filter((voice) =>
    voice.lang.toLowerCase().startsWith("en"),
  );
  const pool = english.length > 0 ? english : voices;

  if (pool.length === 0) {
    return null;
  }

  return [...pool].sort((a, b) => scoreVoice(b) - scoreVoice(a))[0] ?? null;
}

class QuestionSpeaker {
  private voice: SpeechSynthesisVoice | null = null;

  private preferred: string | null = null;

  private watching = false;

  private readonly listeners = new Set<() => void>();

  // Sentence queue for a more human, paced delivery.
  private queue: string[] = [];

  private queueIndex = 0;

  private queueOptions: SpeakOptions = {};

  private queueToken = 0;

  private pauseTimer: number | null = null;

  /** Whether this browser can speak at all. */
  get supported(): boolean {
    return (
      typeof window !== "undefined" &&
      "speechSynthesis" in window &&
      typeof window.SpeechSynthesisUtterance === "function"
    );
  }

  /**
   * Start watching the voice list and call `listener` whenever it changes.
   *
   * The returned function stops watching.
   */
  watch(listener: () => void): () => void {
    this.listeners.add(listener);
    this.startWatching();

    return () => {
      this.listeners.delete(listener);
    };
  }

  /** The English voices this browser offers, best first. */
  voices(): VoiceChoice[] {
    if (!this.supported) {
      return [];
    }

    const voices = window.speechSynthesis.getVoices();
    const english = voices.filter((voice) =>
      voice.lang.toLowerCase().startsWith("en"),
    );
    const pool = english.length > 0 ? english : voices;

    return [...pool]
      .sort((a, b) => scoreVoice(b) - scoreVoice(a))
      .map((voice) => ({
        name: voice.name,
        label: `${voice.name} · ${voice.localService ? "device" : "online"}`,
      }));
  }

  /** The voice that would be used right now, or `""` when none is ready. */
  currentVoice(): string {
    return this.voice?.name ?? "";
  }

  /** Use `name` from now on, or the best available one when `null`. */
  setVoice(name: string | null): void {
    this.preferred = name;

    if (!this.supported) {
      return;
    }

    this.voice = chooseVoice(window.speechSynthesis.getVoices(), name);
  }

  /** Warm the voice list, without speaking. */
  prepare(): void {
    this.startWatching();
  }

  /**
   * Speak `text` from the start, replacing anything already speaking.
   *
   * Returns `false` when nothing could be spoken (no support, or empty text),
   * in which case no callback fires.
   */
  speak(text: string, options: SpeakOptions = {}): boolean {
    if (!this.supported) {
      return false;
    }

    const value = text.trim();

    if (!value) {
      return false;
    }

    // Split into sentences so the voice pauses between them, which sounds
    // more like a person than one long, unbroken utterance.
    const sentences = value
      .split(/(?<=[.!?])\s+/)
      .map((part) => part.trim())
      .filter(Boolean);

    const parts = sentences.length > 0 ? sentences : [value];

    this.cancel();

    const synth = window.speechSynthesis;

    if (!this.voice) {
      this.voice = chooseVoice(synth.getVoices(), this.preferred);
    }

    this.queue = parts;
    this.queueIndex = 0;
    this.queueOptions = options;
    this.queueToken += 1;
    const token = this.queueToken;

    const speakNext = () => {
      if (token !== this.queueToken) {
        return;
      }

      if (this.queueIndex >= this.queue.length) {
        this.queueOptions.onEnd?.();
        return;
      }

      const part = this.queue[this.queueIndex]!;
      this.queueIndex += 1;

      const utterance = new SpeechSynthesisUtterance(part);

      if (this.voice) {
        utterance.voice = this.voice;
        utterance.lang = this.voice.lang;
      }

      utterance.rate = this.queueOptions.rate ?? DEFAULT_RATE;
      utterance.pitch = this.queueOptions.pitch ?? DEFAULT_PITCH;
      utterance.volume = 1;

      if (this.queueIndex === 1) {
        utterance.onstart = () => this.queueOptions.onStart?.();
      }

      utterance.onend = () => {
        if (token !== this.queueToken) {
          return;
        }

        if (this.queueIndex < this.queue.length) {
          // A short, natural pause between sentences.
          this.pauseTimer = window.setTimeout(speakNext, 260);
        } else {
          this.queueOptions.onEnd?.();
        }
      };

      utterance.onerror = (event: SpeechSynthesisErrorEvent) => {
        if (event.error === "canceled" || event.error === "interrupted") {
          return;
        }

        this.queueOptions.onError?.();
      };

      synth.speak(utterance);
    };

    speakNext();

    return true;
  }

  /** Stop whatever is speaking; safe to call when nothing is. */
  cancel(): void {
    if (!this.supported) {
      return;
    }

    this.queueToken += 1;
    this.queue = [];
    this.queueIndex = 0;

    if (this.pauseTimer !== null) {
      window.clearTimeout(this.pauseTimer);
      this.pauseTimer = null;
    }

    window.speechSynthesis.cancel();
  }

  private startWatching(): void {
    if (!this.supported || this.watching) {
      return;
    }

    this.watching = true;

    const synth = window.speechSynthesis;
    const emit = () => {
      const available = synth.getVoices();

      // Keep the voice that is already speaking so the interview does not
      // switch voices mid-session when the browser finishes loading its list.
      if (this.voice && available.some((voice) => voice.name === this.voice!.name)) {
        this.listeners.forEach((listener) => listener());
        return;
      }

      this.voice = chooseVoice(available, this.preferred);

      this.listeners.forEach((listener) => listener());
    };

    synth.addEventListener("voiceschanged", emit);
    emit();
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

/** The voice the listener chose by name, or `null` for the best available. */
export function readVoiceName(): string | null {
  try {
    return window.localStorage.getItem(VOICE_KEY) || null;
  } catch {
    return null;
  }
}

/** Remember the chosen voice; `null` returns to the best available one. */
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
