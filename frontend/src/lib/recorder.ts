import type { MicProblem } from "./listening";

/**
 * Recording the answer: the microphone, and the bytes it produced.
 *
 *   getUserMedia  ──▶  MediaRecorder  ──▶  a Blob of the answer
 *     (permission)         (capture)            │
 *                                               ▼
 *                              requestTranscription (./transcribe)
 *
 * Why a recording instead of the browser's speech recognition
 * -----------------------------------------------------------
 * `SpeechRecognition` is a network service inside the browser: on some machines
 * and networks it ended the session the moment it started, which looked like the
 * microphone switching off as soon as start was pressed. Nothing about that is
 * observable from the page, so there is nothing to retry — a recording only
 * needs the microphone, and the API turns it into text (see
 * `app/transcription.py`).
 *
 * Notes for whoever changes this
 * ------------------------------
 * * `getUserMedia` is asked for here, not by `MediaRecorder`, so a refusal is
 *   a `MicProblem` (`denied` / `unavailable`) instead of one opaque failure.
 * * The stream is kept open while the session runs and stopped in `dispose()`:
 *   handing the device back and forth mid-answer is what used to cut a session
 *   short on Windows devices.
 * * `stop()` waits for the recorder's own `onstop` (with a timeout), because
 *   the last chunk arrives in that event; reading the chunks before it drops
 *   the end of the answer.
 * * The level meter is proof the microphone hears you, not the capture: if
 *   `AudioContext` is unavailable the answer is still recorded.
 */

/** Where the recorder is: `starting` is the microphone handshake. */
export type RecordingStatus = "idle" | "starting" | "listening";

export type Recording = {
  blob: Blob;
  /** Seconds between the first frame and the stop, one decimal. */
  seconds: number;
};

export type RecorderOptions = {
  onStatus?: (status: RecordingStatus) => void;
  /** `0` to `1`, the loudest sample in the last frame. */
  onLevel?: (level: number) => void;
  onError?: (problem: MicProblem) => void;
};

/** How often the encoder is asked for a chunk, in milliseconds. */
const CHUNK_MS = 400;

/** How long `stop()` waits for the recorder's final chunk. */
const FLUSH_TIMEOUT = 2000;

/** How often the level meter samples the microphone. */
const LEVEL_FRAME = 90;

/** The containers browsers can record, best first. */
const TYPES = ["audio/webm;codecs=opus", "audio/webm", "audio/mp4", "audio/ogg"];

/** Whether this browser can record an answer at all. */
export function recordingSupported(): boolean {
  return (
    typeof window !== "undefined" &&
    typeof MediaRecorder !== "undefined" &&
    typeof navigator.mediaDevices?.getUserMedia === "function"
  );
}

function preferredType(): string {
  if (typeof MediaRecorder === "undefined") {
    return "";
  }

  for (const type of TYPES) {
    if (MediaRecorder.isTypeSupported(type)) {
      return type;
    }
  }

  return "";
}

/** `AudioContext` under its prefixed name on older Safari. */
function audioContextClass(): typeof AudioContext | null {
  const scope = window as unknown as {
    AudioContext?: typeof AudioContext;
    webkitAudioContext?: typeof AudioContext;
  };

  return scope.AudioContext ?? scope.webkitAudioContext ?? null;
}

function problemFor(error: unknown): MicProblem {
  const name = (error as { name?: string } | null)?.name ?? "";

  if (name === "NotAllowedError" || name === "SecurityError") {
    return "denied";
  }

  return "unavailable";
}

/** One answer being recorded: start it, stop it, and hear what it holds. */
export class AnswerRecorder {
  private readonly options: RecorderOptions;

  private stream: MediaStream | null = null;

  private recorder: MediaRecorder | null = null;

  private context: AudioContext | null = null;

  private analysis: AnalyserNode | null = null;

  private meter = 0;

  private chunks: Blob[] = [];

  private startedAt = 0;

  private cancelled = false;

  constructor(options: RecorderOptions) {
    this.options = options;
  }

  /** Whether the microphone is open right now. */
  get active(): boolean {
    const recorder = this.recorder;

    return recorder !== null && recorder.state !== "inactive";
  }

  /**
   * Ask for the microphone and start recording.
   *
   * Returns `false` when it could not start, in which case `onError` was
   * already called (including `denied` when permission was refused).
   */
  async start(): Promise<boolean> {
    this.dispose();
    this.cancelled = false;
    this.chunks = [];

    if (!recordingSupported()) {
      this.options.onError?.("unsupported");
      return false;
    }

    this.options.onStatus?.("starting");

    let stream: MediaStream;

    try {
      stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    } catch (error) {
      if (!this.cancelled) {
        this.options.onError?.(problemFor(error));
      }

      return false;
    }

    if (this.cancelled) {
      stream.getTracks().forEach((track) => track.stop());
      return false;
    }

    this.stream = stream;

    const type = preferredType();

    let recorder: MediaRecorder;

    try {
      recorder = new MediaRecorder(
        stream,
        type ? { mimeType: type } : undefined,
      );
    } catch {
      this.dispose();
      this.options.onError?.("unavailable");
      return false;
    }

    this.recorder = recorder;

    recorder.ondataavailable = (event) => {
      if (event.data && event.data.size > 0) {
        this.chunks.push(event.data);
      }
    };

    recorder.onerror = () => {
      this.options.onError?.("unavailable");
      this.dispose();
    };

    try {
      recorder.start(CHUNK_MS);
    } catch {
      this.dispose();
      this.options.onError?.("unavailable");
      return false;
    }

    this.startedAt = performance.now();
    this.options.onStatus?.("listening");
    this.watchLevel(stream);

    return true;
  }

  /**
   * Close the microphone and hand back what it recorded.
   *
   * Returns `null` when nothing was captured. Safe to call when not recording.
   */
  async stop(): Promise<Recording | null> {
    const recorder = this.recorder;

    if (!recorder || recorder.state === "inactive") {
      this.dispose();
      this.options.onStatus?.("idle");
      return null;
    }

    // The last chunk arrives in `onstop`; a stalled flush must not hang the
    // panel, so the wait is bounded.
    const stopped = new Promise<void>((resolve) => {
      const timer = window.setTimeout(resolve, FLUSH_TIMEOUT);

      recorder.onstop = () => {
        window.clearTimeout(timer);
        resolve();
      };
    });

    const seconds =
      this.startedAt > 0
        ? Math.round(((performance.now() - this.startedAt) / 1000) * 10) / 10
        : 0;

    try {
      recorder.stop();
    } catch {
      // Already stopped.
    }

    await stopped;

    const type = recorder.mimeType || preferredType() || "audio/webm";
    const blob = new Blob(this.chunks, { type });

    this.dispose();
    this.options.onStatus?.("idle");

    return blob.size > 0 ? { blob, seconds } : null;
  }

  /** Drop the session without producing a recording (unmount, next question). */
  dispose(): void {
    this.cancelled = true;

    if (this.meter > 0) {
      window.clearTimeout(this.meter);
      this.meter = 0;
    }

    this.analysis = null;

    const recorder = this.recorder;
    this.recorder = null;

    if (recorder) {
      recorder.ondataavailable = null;
      recorder.onerror = null;
      recorder.onstop = null;

      if (recorder.state !== "inactive") {
        try {
          recorder.stop();
        } catch {
          // Already stopped.
        }
      }
    }

    this.stream?.getTracks().forEach((track) => track.stop());
    this.stream = null;

    const context = this.context;
    this.context = null;

    if (context && context.state !== "closed") {
      void context.close().catch(() => undefined);
    }

    this.chunks = [];
  }

  /** Follow the loudest sample, so the panel can show the microphone is live. */
  private watchLevel(stream: MediaStream): void {
    const Context = audioContextClass();

    if (!Context) {
      return;
    }

    try {
      const context = new Context();
      const source = context.createMediaStreamSource(stream);
      const analysis = context.createAnalyser();

      analysis.fftSize = 512;
      source.connect(analysis);

      this.context = context;
      this.analysis = analysis;

      // Created after the click, so Chrome may leave it suspended until asked.
      void context.resume().catch(() => undefined);

      const samples = new Uint8Array(analysis.fftSize);

      const tick = () => {
        if (this.analysis !== analysis) {
          return;
        }

        analysis.getByteTimeDomainData(samples);

        let loudest = 0;

        for (const sample of samples) {
          loudest = Math.max(loudest, Math.abs(sample - 128));
        }

        this.options.onLevel?.(Math.min(1, loudest / 48));
        this.meter = window.setTimeout(tick, LEVEL_FRAME);
      };

      tick();
    } catch {
      // A meter is proof, not the capture: losing it costs nothing.
    }
  }
}
