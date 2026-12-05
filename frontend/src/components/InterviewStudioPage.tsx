import { motion, useReducedMotion } from "framer-motion";
import { useCallback, useEffect, useId, useRef, useState } from "react";
import type { ChangeEvent, DragEvent } from "react";
import {
  buildQuestions,
  planSummary,
  readResume,
  ROLES,
  SUBJECTS,
  type InterviewPlan,
  type ResumeReading,
} from "../lib/interview";
import { Nav } from "./Nav";
import { FIELD_CLASS, Reveal, SectionLabel, Shell } from "./primitives";

type Mode = "resume" | "role";
type Scope = "whole" | "selected";

const TABS: { id: Mode; index: string; label: string }[] = [
  { id: "resume", index: "01", label: "Upload résumé" },
  { id: "role", index: "02", label: "Role & subject" },
];

const LOOP = [
  {
    index: "01",
    title: "Set the scope",
    body: "The whole résumé, a few of its subjects and skills, or a role and a subject with no résumé at all.",
  },
  {
    index: "02",
    title: "Six questions",
    body: "Each question is built from that scope only, and each follows the last one level deeper.",
  },
  {
    index: "03",
    title: "Camera on",
    body: "You see yourself in the corner the way a real loop feels, while Metacog asks the question.",
  },
];

function clock(total: number) {
  const minutes = Math.floor(total / 60)
    .toString()
    .padStart(2, "0");
  const seconds = (total % 60).toString().padStart(2, "0");

  return `${minutes}:${seconds}`;
}

export function InterviewStudioPage() {
  const fileId = useId();
  const [mode, setMode] = useState<Mode>("resume");
  const [reading, setReading] = useState<ResumeReading | null>(null);
  const [readingFile, setReadingFile] = useState(false);
  const [dragging, setDragging] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [scope, setScope] = useState<Scope>("whole");
  const [chosen, setChosen] = useState<string[]>([]);
  const [role, setRole] = useState("");
  const [subject, setSubject] = useState(SUBJECTS[0]);
  const [plan, setPlan] = useState<InterviewPlan | null>(null);

  const load = useCallback(async (file: File) => {
    if (file.size > 10 * 1024 * 1024) {
      setError("That file is larger than 10 MB. Upload the résumé on its own.");
      return;
    }

    setError(null);
    setReadingFile(true);

    try {
      const result = await readResume(file);
      setReading(result);
      setChosen(result.items.map((item) => item.id));
      setScope("whole");
    } catch {
      setError("That file could not be read. Try a .txt, .md or PDF copy of your résumé.");
    } finally {
      setReadingFile(false);
    }
  }, []);

  const onFile = (event: ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    event.target.value = "";

    if (file) {
      void load(file);
    }
  };

  const onDrop = (event: DragEvent<HTMLLabelElement>) => {
    event.preventDefault();
    setDragging(false);

    const file = event.dataTransfer.files?.[0];

    if (file) {
      void load(file);
    }
  };

  const picked = reading
    ? reading.items.filter((item) => chosen.includes(item.id))
    : [];

  const ready =
    mode === "resume"
      ? reading !== null && (scope === "whole" || picked.length > 0)
      : role.trim().length > 1;

  const hint =
    mode === "resume"
      ? !reading
        ? "Upload a résumé first."
        : scope === "whole"
          ? `${reading.items.length} items in scope, from the whole résumé.`
          : `${picked.length} of ${reading.items.length} selected.`
      : ready
        ? `${subject} loop for ${role.trim()}.`
        : "Name the role to begin.";

  const start = () => {
    if (!ready) {
      return;
    }

    if (mode === "resume" && reading) {
      setPlan({
        mode: "resume",
        source: reading.source,
        scope,
        items: scope === "whole" ? reading.items : picked,
      });
    } else if (mode === "role") {
      setPlan({ mode: "role", role: role.trim(), subject });
    }

    window.scrollTo(0, 0);
  };

  const end = () => {
    setPlan(null);
    window.scrollTo(0, 0);
  };

  return (
    <div className="grain relative min-h-screen bg-ink text-bone">
      <Nav />

      <main id="main" className="pt-[74px]">
        {plan ? (
          <Shell className="py-8 lg:py-10">
            <LiveInterview plan={plan} onEnd={end} />
          </Shell>
        ) : (
          <>
            <section className="relative border-b border-sand/25">
              <div aria-hidden="true" className="section-edge" />

              <Shell className="pb-12 pt-14 sm:pt-16">
                <Reveal>
                  <SectionLabel index="04">Interview studio</SectionLabel>
                </Reveal>

                <div className="mt-8 grid gap-8 lg:grid-cols-12 lg:items-end">
                  <div className="lg:col-span-8">
                    <Reveal delay={0.06}>
                      <h1 className="max-w-[21ch] font-display text-[clamp(2.4rem,5.2vw,4.4rem)] leading-[1.02] tracking-[-0.01em]">
                        The interview, <span className="italic text-cream">before it counts.</span>
                      </h1>
                    </Reveal>

                    <Reveal delay={0.12}>
                      <p className="mt-6 max-w-[64ch] text-[15px] leading-[1.75] text-taupe">
                        Upload the résumé you actually send, or name the role and subject you are
                        being interviewed for. Metacog builds one loop around that and nothing
                        else, then sits across from you and asks it.
                      </p>
                    </Reveal>
                  </div>

                  <div className="lg:col-span-4 lg:justify-self-end">
                    <Reveal delay={0.18}>
                      <div className="flex flex-wrap items-center gap-x-8 gap-y-3 font-mono text-[10px] uppercase tracking-[0.24em] text-cream">
                        <span>6 questions</span>
                        <span>~20 min</span>
                        <span>camera on</span>
                      </div>
                    </Reveal>
                  </div>
                </div>
              </Shell>
            </section>

            <Shell className="grid gap-10 py-12 lg:grid-cols-12 lg:gap-12 lg:py-14">
              <div className="lg:col-span-7">
                <div
                  role="tablist"
                  aria-label="How to set up the loop"
                  className="flex flex-wrap gap-2"
                >
                  {TABS.map((tab) => (
                    <button
                      key={tab.id}
                      type="button"
                      role="tab"
                      aria-selected={mode === tab.id}
                      onClick={() => setMode(tab.id)}
                      className={`flex items-center gap-3 border px-4 py-3 font-mono text-[10px] uppercase tracking-[0.24em] transition-colors duration-300 ${
                        mode === tab.id
                          ? "border-cream bg-cream text-ink"
                          : "border-sand/35 text-taupe hover:border-cream/60 hover:text-cream"
                      }`}
                    >
                      <span aria-hidden="true" className="text-[9px]">
                        {tab.index}
                      </span>
                      {tab.label}
                    </button>
                  ))}
                </div>

                {mode === "resume" ? (
                  <div className="mt-7">
                    {reading ? (
                      <div className="border border-sand/30 bg-espresso/50 p-5 sm:p-6">
                        <div className="flex flex-wrap items-start justify-between gap-4">
                          <div className="min-w-0">
                            <p className="font-mono text-[9px] uppercase tracking-[0.28em] text-sand">
                              Your résumé
                            </p>
                            <p className="mt-2 truncate font-display text-2xl leading-tight text-bone">
                              {reading.source}
                            </p>
                          </div>
                          <button
                            type="button"
                            onClick={() => {
                              setReading(null);
                              setChosen([]);
                              setError(null);
                            }}
                            className="font-mono text-[9px] uppercase tracking-[0.24em] text-taupe transition-colors duration-300 hover:text-bone"
                          >
                            Replace
                          </button>
                        </div>

                        <p className="mt-4 text-[12.5px] leading-relaxed text-taupe">
                          {reading.note}
                        </p>

                        <div className="mt-6">
                          <p className="font-mono text-[9px] uppercase tracking-[0.28em] text-sand">
                            Scope
                          </p>
                          <div className="mt-3 flex flex-wrap gap-2">
                            <button
                              type="button"
                              aria-pressed={scope === "whole"}
                              onClick={() => setScope("whole")}
                              className={`border px-4 py-2.5 font-mono text-[9px] uppercase tracking-[0.22em] transition-colors duration-300 ${
                                scope === "whole"
                                  ? "border-cream bg-cream text-ink"
                                  : "border-sand/35 text-taupe hover:border-cream/60 hover:text-cream"
                              }`}
                            >
                              Whole résumé
                            </button>
                            <button
                              type="button"
                              aria-pressed={scope === "selected"}
                              onClick={() => setScope("selected")}
                              className={`border px-4 py-2.5 font-mono text-[9px] uppercase tracking-[0.22em] transition-colors duration-300 ${
                                scope === "selected"
                                  ? "border-cream bg-cream text-ink"
                                  : "border-sand/35 text-taupe hover:border-cream/60 hover:text-cream"
                              }`}
                            >
                              Selected only
                            </button>
                          </div>
                        </div>

                        <div className="mt-6">
                          <p className="flex flex-wrap items-baseline gap-3 font-mono text-[9px] uppercase tracking-[0.28em] text-sand">
                            Subjects &amp; skills
                            <span className="normal-case tracking-normal text-taupe">
                              {scope === "whole"
                                ? `${reading.items.length} included`
                                : `${picked.length} of ${reading.items.length} selected`}
                            </span>
                          </p>

                          <ul className="mt-3 flex flex-wrap gap-2">
                            {reading.items.map((item) => {
                              const on = scope === "whole" || chosen.includes(item.id);

                              return (
                                <li key={item.id}>
                                  <button
                                    type="button"
                                    aria-pressed={on}
                                    disabled={scope === "whole"}
                                    onClick={() =>
                                      setChosen((current) =>
                                        current.includes(item.id)
                                          ? current.filter((id) => id !== item.id)
                                          : [...current, item.id],
                                      )
                                    }
                                    className={`flex items-center gap-2 border px-3 py-2 text-left text-[12px] leading-snug transition-colors duration-300 ${
                                      on
                                        ? "border-sand/60 bg-cream/10 text-bone"
                                        : "border-sand/25 text-taupe hover:border-sand/50 hover:text-cream"
                                    }`}
                                  >
                                    <span
                                      aria-hidden="true"
                                      className={`font-mono text-[10px] ${
                                        on ? "text-cream" : "text-slate"
                                      }`}
                                    >
                                      {on ? "✓" : "+"}
                                    </span>
                                    {item.label}
                                    <span className="font-mono text-[8px] uppercase tracking-[0.18em] text-taupe/80">
                                      {item.kind}
                                    </span>
                                  </button>
                                </li>
                              );
                            })}
                          </ul>
                        </div>
                      </div>
                    ) : (
                      <label
                        htmlFor={fileId}
                        onDragOver={(event) => {
                          event.preventDefault();
                          setDragging(true);
                        }}
                        onDragLeave={() => setDragging(false)}
                        onDrop={onDrop}
                        className={`flex cursor-pointer flex-col items-center justify-center gap-4 border border-dashed px-6 py-14 text-center transition-colors duration-300 ${
                          dragging
                            ? "border-cream/70 bg-cream/[0.06]"
                            : "border-sand/35 bg-cream/[0.02] hover:border-sand/60"
                        }`}
                      >
                        <input
                          id={fileId}
                          type="file"
                          accept=".pdf,.doc,.docx,.txt,.md,.rtf"
                          onChange={onFile}
                          className="sr-only"
                        />
                        <span aria-hidden="true" className="font-display text-3xl text-cream">
                          ↑
                        </span>
                        <span className="font-display text-2xl leading-tight text-bone">
                          {readingFile ? "Reading your résumé…" : "Drop your résumé here"}
                        </span>
                        <span className="max-w-[46ch] text-[12.5px] leading-relaxed text-taupe">
                          PDF, Word, .txt or .md. Then take the whole résumé into scope, or tick
                          only the subjects and skills you want to be asked about.
                        </span>
                        <span className="border border-sand/40 px-4 py-2.5 font-mono text-[9px] uppercase tracking-[0.24em] text-cream">
                          Choose a file
                        </span>
                      </label>
                    )}

                    {error ? (
                      <p
                        role="alert"
                        className="mt-4 border border-sand/40 bg-espresso/60 px-4 py-3 text-[12px] leading-relaxed text-cream"
                      >
                        {error}
                      </p>
                    ) : null}
                  </div>
                ) : (
                  <div className="mt-7 border border-sand/30 bg-espresso/50 p-5 sm:p-6">
                    <div className="grid gap-4 sm:grid-cols-2">
                      <label className="flex flex-col gap-2">
                        <span className="font-mono text-[9px] uppercase tracking-[0.24em] text-taupe">
                          Role
                        </span>
                        <input
                          type="text"
                          list="interview-roles"
                          value={role}
                          onChange={(event) => setRole(event.target.value)}
                          placeholder="Backend engineer"
                          className={FIELD_CLASS}
                        />
                        <datalist id="interview-roles">
                          {ROLES.map((option) => (
                            <option key={option} value={option} />
                          ))}
                        </datalist>
                      </label>

                      <label className="flex flex-col gap-2">
                        <span className="font-mono text-[9px] uppercase tracking-[0.24em] text-taupe">
                          Subject
                        </span>
                        <select
                          value={subject}
                          onChange={(event) => setSubject(event.target.value)}
                          className={FIELD_CLASS}
                        >
                          {SUBJECTS.map((option) => (
                            <option key={option} value={option} className="bg-ink text-bone">
                              {option}
                            </option>
                          ))}
                        </select>
                      </label>
                    </div>

                    <p className="mt-4 text-[12.5px] leading-relaxed text-taupe">
                      The loop is built from that role and that subject only. No résumé is read.
                    </p>
                  </div>
                )}

                <div className="mt-7 flex flex-wrap items-center gap-5 border-t border-sand/25 pt-7">
                  <button
                    type="button"
                    onClick={start}
                    disabled={!ready}
                    className="group inline-flex items-center gap-3 bg-cream px-6 py-4 font-mono text-[10px] uppercase tracking-[0.26em] text-ink transition-colors duration-300 hover:bg-linen disabled:cursor-not-allowed disabled:bg-cream/35"
                  >
                    Start interview
                    <span
                      aria-hidden="true"
                      className="transition-transform duration-500 group-hover:translate-x-1"
                    >
                      →
                    </span>
                  </button>

                  <p className="max-w-[38ch] text-[12px] leading-relaxed text-taupe">{hint}</p>
                </div>
              </div>

              <Reveal delay={0.1} className="lg:col-span-5">
                <div className="border border-sand/25 bg-cream/[0.03] p-6 sm:p-7 lg:sticky lg:top-[98px]">
                  <p className="font-mono text-[10px] uppercase tracking-[0.3em] text-sand">
                    The loop
                  </p>

                  <ul className="mt-5 space-y-5">
                    {LOOP.map((step) => (
                      <li key={step.index} className="grid grid-cols-[auto_1fr] gap-4">
                        <span className="font-mono text-[10px] tracking-[0.26em] text-cream">
                          {step.index}
                        </span>
                        <span>
                          <span className="block font-display text-xl leading-tight text-bone">
                            {step.title}
                          </span>
                          <span className="mt-1.5 block text-[12.5px] leading-relaxed text-taupe">
                            {step.body}
                          </span>
                        </span>
                      </li>
                    ))}
                  </ul>

                  <p className="mt-6 border-t border-sand/20 pt-5 text-[12.5px] leading-relaxed text-taupe">
                    This is rehearsal, not scoring. Nothing you say is recorded, and the loop stays
                    on this device.
                  </p>
                </div>
              </Reveal>
            </Shell>
          </>
        )}
      </main>
    </div>
  );
}

type LiveInterviewProps = {
  plan: InterviewPlan;
  onEnd: () => void;
};

function LiveInterview({ plan, onEnd }: LiveInterviewProps) {
  const reduce = useReducedMotion();
  const [questions] = useState(() => buildQuestions(plan));
  const [index, setIndex] = useState(0);
  const [elapsed, setElapsed] = useState(0);
  const question = questions[index]!;
  const last = index === questions.length - 1;

  const [typed, setTyped] = useState("");

  useEffect(() => {
    const id = window.setInterval(() => setElapsed((value) => value + 1), 1000);

    return () => window.clearInterval(id);
  }, []);

  useEffect(() => {
    const full = question.text;
    setTyped("");

    const id = window.setInterval(() => {
      setTyped((current) => {
        if (current.length >= full.length) {
          window.clearInterval(id);
          return current;
        }

        return full.slice(0, current.length + 1);
      });
    }, 26);

    return () => window.clearInterval(id);
  }, [question]);

  const speaking = typed.length < question.text.length;

  return (
    <div className="relative overflow-hidden border border-sand/30 bg-espresso/70">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-sand/20 px-5 py-3">
        <span className="flex items-center gap-2 font-mono text-[9px] uppercase tracking-[0.3em] text-cream">
          <span
            aria-hidden="true"
            className="h-1.5 w-1.5 animate-pulse rounded-full bg-sand"
          />
          Live
        </span>

        <span className="font-mono text-[9px] uppercase tracking-[0.24em] text-taupe">
          {planSummary(plan)}
        </span>

        <span className="font-mono text-[9px] uppercase tracking-[0.24em] text-taupe">
          {String(index + 1).padStart(2, "0")} / {String(questions.length).padStart(2, "0")} ·{" "}
          {clock(elapsed)}
        </span>
      </div>

      <div className="relative flex min-h-[620px] flex-col items-center justify-center px-6 pb-64 pt-16 sm:pb-60">
        <p className="font-mono text-[9px] uppercase tracking-[0.3em] text-sand">
          Metacog · interview loop
        </p>

        <div className="relative mt-8 flex h-36 w-36 items-center justify-center sm:h-44 sm:w-44">
          <span aria-hidden="true" className="absolute inset-0 rounded-full border border-sand/25" />
          <span
            aria-hidden="true"
            className="absolute inset-[13%] rounded-full border border-sand/20"
          />

          {speaking && !reduce ? (
            <motion.span
              key={`wave-${index}`}
              aria-hidden="true"
              className="absolute inset-0 rounded-full border border-cream/40"
              initial={{ scale: 1, opacity: 0.55 }}
              animate={{ scale: 1.55, opacity: 0 }}
              transition={{ duration: 2.4, repeat: Infinity, ease: "easeOut" }}
            />
          ) : null}

          <motion.span
            aria-hidden="true"
            className="absolute inset-[26%] rounded-full bg-cream/10"
            animate={
              reduce || !speaking
                ? undefined
                : { scale: [1, 1.06, 1], opacity: [0.45, 0.9, 0.45] }
            }
            transition={{ duration: 3.4, repeat: Infinity, ease: "easeInOut" }}
          />

          <span className="relative flex h-16 w-16 items-center justify-center rounded-full bg-cream sm:h-[72px] sm:w-[72px]">
            <span className="flex h-6 items-center gap-[3px]">
              {[0, 1, 2, 3, 4].map((bar) => (
                <motion.span
                  key={bar}
                  className="h-full w-[3px] rounded-full bg-ink"
                  style={{ transformOrigin: "center" }}
                  animate={
                    reduce || !speaking
                      ? { scaleY: 0.28 }
                      : { scaleY: [0.3, 1, 0.45, 0.85, 0.3] }
                  }
                  transition={
                    reduce || !speaking
                      ? { duration: 0.3 }
                      : {
                          duration: 1.1,
                          repeat: Infinity,
                          delay: bar * 0.12,
                          ease: "easeInOut",
                        }
                  }
                />
              ))}
            </span>
          </span>
        </div>

        <p className="mt-7 flex items-center gap-2 font-mono text-[9px] uppercase tracking-[0.28em] text-taupe">
          <span
            aria-hidden="true"
            className={`h-1.5 w-1.5 rounded-full ${speaking ? "bg-sand" : "bg-cream"}`}
          />
          {speaking ? "Speaking" : "Your turn"}
        </p>

        <p
          aria-live="polite"
          className="mt-5 max-w-[44ch] text-center font-display text-[clamp(1.4rem,2.6vw,2rem)] leading-[1.3] text-bone"
        >
          {typed}
          {speaking ? (
            <span
              aria-hidden="true"
              className="ml-1 inline-block h-[1.05em] w-[2px] animate-pulse bg-cream align-middle"
            />
          ) : null}
        </p>

        <p className="mt-6 font-mono text-[9px] uppercase tracking-[0.26em] text-cream/80">
          {question.focus}
        </p>
      </div>

      <div className="absolute inset-x-0 bottom-0 flex items-end justify-between gap-4 border-t border-sand/20 bg-ink/60 px-4 pb-4 pt-4 backdrop-blur-sm sm:px-6">
        <SelfView />

        <div className="flex min-w-0 flex-col items-end gap-3">
          <div className="flex flex-wrap items-center justify-end gap-4">
            {last ? null : (
              <button
                type="button"
                onClick={() => setIndex((value) => value + 1)}
                className="group inline-flex items-center gap-3 bg-cream px-4 py-3 font-mono text-[9px] uppercase tracking-[0.24em] text-ink transition-colors duration-300 hover:bg-linen sm:px-5"
              >
                Next question
                <span
                  aria-hidden="true"
                  className="transition-transform duration-500 group-hover:translate-x-1"
                >
                  →
                </span>
              </button>
            )}

            <button
              type="button"
              onClick={onEnd}
              className="border border-sand/45 px-4 py-3 font-mono text-[9px] uppercase tracking-[0.24em] text-cream transition-colors duration-300 hover:border-cream/70 hover:bg-cream/10"
            >
              {last ? "End interview" : "End early"}
            </button>
          </div>

          <p className="max-w-[40ch] text-right text-[11px] leading-relaxed text-taupe">
            Speak your answer out loud, then take the next question. Nothing is recorded.
          </p>
        </div>
      </div>
    </div>
  );
}

function SelfView() {
  const video = useRef<HTMLVideoElement>(null);
  const stream = useRef<MediaStream | null>(null);
  const [status, setStatus] = useState<"starting" | "live" | "blocked">("starting");

  const start = useCallback(async () => {
    const media = navigator.mediaDevices;

    if (!media?.getUserMedia) {
      setStatus("blocked");
      return;
    }

    setStatus("starting");

    try {
      const next = await media.getUserMedia({ video: { width: 640 }, audio: false });
      stream.current = next;

      if (video.current) {
        video.current.srcObject = next;
        await video.current.play().catch(() => undefined);
      }

      setStatus("live");
    } catch {
      setStatus("blocked");
    }
  }, []);

  useEffect(() => {
    void start();

    return () => {
      stream.current?.getTracks().forEach((track) => track.stop());
      stream.current = null;
    };
  }, [start]);

  return (
    <div className="w-[168px] shrink-0 overflow-hidden border border-sand/40 bg-ink sm:w-[224px]">
      <div className="relative aspect-[4/3] w-full bg-espresso">
        <video
          ref={video}
          muted
          playsInline
          autoPlay
          className={`h-full w-full -scale-x-100 object-cover ${
            status === "live" ? "" : "hidden"
          }`}
        />

        {status !== "live" ? (
          <div className="flex h-full w-full flex-col items-center justify-center gap-2 px-3 text-center">
            <span className="font-mono text-[8px] uppercase tracking-[0.24em] text-taupe sm:text-[9px]">
              {status === "starting" ? "Starting camera" : "Camera off"}
            </span>
            {status === "blocked" ? (
              <button
                type="button"
                onClick={() => void start()}
                className="border border-sand/40 px-3 py-1.5 font-mono text-[8px] uppercase tracking-[0.2em] text-cream transition-colors duration-300 hover:bg-cream/10 sm:text-[9px]"
              >
                Enable camera
              </button>
            ) : null}
          </div>
        ) : null}
      </div>

      <p className="flex items-center justify-between border-t border-sand/25 px-2.5 py-1.5 font-mono text-[8px] uppercase tracking-[0.22em] text-taupe">
        <span>You</span>
        <span className={status === "live" ? "text-cream" : "text-slate"}>
          {status === "live" ? "live" : "—"}
        </span>
      </p>
    </div>
  );
}
