import { motion, useReducedMotion } from "framer-motion";
import { useCallback, useEffect, useId, useRef, useState } from "react";
import type { ChangeEvent, DragEvent } from "react";
import { API_URL, apiReachable } from "../lib/api";
import { requestEvaluation, type Evaluation } from "../lib/evaluation";
import {
  buildQuestions,
  DEFAULT_QUESTIONS,
  focusSummary,
  readResume,
  requestQuestions,
  ROLES,
  SUBJECTS,
  type InterviewFocus,
  type InterviewQuestion,
  type ResumeReading,
} from "../lib/interview";
import {
  measureAnswer,
  type AnswerStats,
  type ListenerStatus,
  type MicProblem,
} from "../lib/listening";
import { AnswerRecorder, recordingSupported } from "../lib/recorder";
import { requestTranscription } from "../lib/transcribe";
import { requestFollowup } from "../lib/followup";
import { requestReport, type InterviewReport } from "../lib/report";
import {
  completeInterviewSession,
  createInterviewSession,
  getInterviewSession,
  listInterviewSessions,
  type SavedInterview,
} from "../lib/interviewHistory";
import { recordInterview, useSkillTopics } from "../lib/skills";
import { saveSkillTopics } from "../lib/skillSync";
import {
  readVoiceName,
  readVoicePreference,
  speech,
  writeVoiceName,
  writeVoicePreference,
  type VoiceChoice,
} from "../lib/speech";
import { Nav } from "./Nav";
import { FIELD_CLASS, Reveal, SectionLabel, Shell } from "./primitives";

type Scope = "whole" | "selected";

type AnswerEntry = {
  text: string;
  stats: AnswerStats;
};

const COUNTS = [3, 4, 6, 8];

/**
 * What to say when the API is not running.
 *
 * Transcription, feedback and the follow-up are all API calls, so an API that
 * was never started makes all three fail at once and looks like three bugs.
 * It is one, and this names it: the command, and where to run it from.
 */
const API_DOWN =
  `The interview API is not answering at ${API_URL}. Start it from the ` +
  "repository root — .venv/Scripts/python -m uvicorn app.main:app --port 8000 — " +
  "then try again.";

const MIC_MESSAGES: Record<MicProblem, string> = {
  unsupported: "This browser cannot record audio. Type your answer instead.",
  denied:
    "The microphone is blocked for this site. Allow it in the address bar, then start again.",
  unavailable: "No microphone was available. Type your answer instead.",
  network: "Speech recognition could not reach its service. Type your answer instead.",
};

const LOOP = [
  {
    index: "01",
    title: "Set the scope",
    body: "A résumé, a role, a subject — one of them is enough, and any combination is allowed. Nothing outside it is asked.",
  },
  {
    index: "02",
    title: "The questions",
    body: "As many as you have time for, each built from that scope only, each one level deeper than the last.",
  },
  {
    index: "03",
    title: "The result",
    body: "Every answer is read together at the end: one score, the themes that repeat, and what to practise next.",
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
  const [reading, setReading] = useState<ResumeReading | null>(null);
  const [readingFile, setReadingFile] = useState(false);
  const [dragging, setDragging] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [scope, setScope] = useState<Scope>("whole");
  const [chosen, setChosen] = useState<string[]>([]);
  const [role, setRole] = useState("");
  const [subject, setSubject] = useState("");
  const [count, setCount] = useState(DEFAULT_QUESTIONS);
  const [building, setBuilding] = useState(false);
  const [focus, setFocus] = useState<InterviewFocus | null>(null);
  const [questions, setQuestions] = useState<InterviewQuestion[]>([]);
  const [answers, setAnswers] = useState<Record<string, AnswerEntry>>({});
  const [feedback, setFeedback] = useState<Record<string, Evaluation>>({});
  const [report, setReport] = useState<InterviewReport | null>(null);
  const [reporting, setReporting] = useState(false);
  const [sessionId, setSessionId] = useState<string | null>(null);
  const [savedSessions, setSavedSessions] = useState<SavedInterview[]>([]);
  const [openingSession, setOpeningSession] = useState(false);
  const [reportFailed, setReportFailed] = useState(false);
  const [apiDown, setApiDown] = useState(false);
  const [skillTopics, setSkillTopics] = useSkillTopics();
  const [saved, setSaved] = useState<{ name: string; score: number }[]>([]);
  const savedReport = useRef<InterviewReport | null>(null);

  // Asked once, so the scope screen can say the API is not running before a
  // whole answer is recorded into a request that cannot be answered.
  useEffect(() => {
    let current = true;

    void apiReachable().then((reachable) => {
      if (current) {
        setApiDown(!reachable);
      }
    });

    return () => {
      current = false;
    };
  }, []);

  useEffect(() => {
    let current = true;

    void listInterviewSessions().then((sessions) => {
      if (current) {
        setSavedSessions(sessions);
      }
    });

    return () => {
      current = false;
    };
  }, []);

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
    } catch (failure) {
      setError(
        failure instanceof Error && failure.message
          ? failure.message
          : "That file could not be read. Try a PDF, .docx or .txt copy of your résumé.",
      );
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

  const clearResume = () => {
    setReading(null);
    setChosen([]);
    setError(null);
    setScope("whole");
  };

  const picked = reading
    ? reading.items.filter((item) => chosen.includes(item.id))
    : [];

  const kept = scope === "whole" ? (reading?.items ?? []) : picked;
  const hasResume = reading !== null && kept.length > 0;
  const ready = hasResume || role.trim().length > 1 || subject !== "";

  const parts: string[] = [];

  if (hasResume) {
    parts.push(scope === "whole" ? "whole résumé" : `${kept.length} selected`);
  }

  if (role.trim()) {
    parts.push(role.trim());
  }

  if (subject) {
    parts.push(subject.toLowerCase());
  }

  const hint = ready
    ? `${parts.join(" · ")} — ${count} questions built from that, and nothing else.`
    : "Give a résumé, a role or a subject. One of the three is enough.";

  const start = async () => {
    if (!ready || building) {
      return;
    }

    const next: InterviewFocus = {
      resume: hasResume && reading ? { source: reading.source, items: kept } : null,
      role: role.trim() || null,
      subject: subject || null,
    };

    setBuilding(true);

    const remote = await requestQuestions(next, count);

    setQuestions(remote ?? buildQuestions(next, count));
    setFocus(next);
    setAnswers({});
    setFeedback({});
    setReport(null);
    setReportFailed(false);
    setSaved([]);
    setSessionId(null);
    setBuilding(false);

    // Persist the session so the report survives a reload. The id is kept for
    // the completion call; a failure here leaves the interview running in
    // memory, so nothing is lost.
    void createInterviewSession({
      title: (parts.length ? parts.join(" · ") : "Interview").slice(0, 255),
      role: next.role,
      difficulty: null,
    }).then((id) => {
      if (id) {
        setSessionId(id);
      }
    });
    window.scrollTo(0, 0);
  };

  const finish = async () => {
    const answered = questions.filter((question) => answers[question.id]);

    if (answered.length === 0) {
      setFocus(null);
      setQuestions([]);
      window.scrollTo(0, 0);
      return;
    }

    setReporting(true);
    setReportFailed(false);

    const result = await requestReport({
      role: focus?.role ?? null,
      subject: focus?.subject ?? null,
      minutes: 20,
      answers: answered.map((question) => {
        const entry = answers[question.id]!;

        return {
          question: question.text,
          focus: question.focus,
          answer: entry.text,
          stats: entry.stats,
        };
      }),
    });

    setReporting(false);

    if (!result) {
      setReportFailed(true);
      window.scrollTo(0, 0);
      return;
    }

    setReport(result);

    // The same reading is only recorded once, so a retry cannot double-count.
    if (savedReport.current !== result) {
      savedReport.current = result;
      const outcome = recordInterview(skillTopics, result.questions, focus?.subject ?? null);
      setSkillTopics(outcome.topics);
      void saveSkillTopics(outcome.topics);
      setSaved(outcome.recorded);
    }

    if (sessionId) {
      void completeInterviewSession(sessionId, result).then(() => {
        void listInterviewSessions().then(setSavedSessions);
      });
    }

    window.scrollTo(0, 0);
  };

  const again = () => {
    setAnswers({});
    setFeedback({});
    setReport(null);
    setReportFailed(false);
    setSaved([]);
    window.scrollTo(0, 0);
  };

  /**
   * A follow-up belongs right after the answer that earned it, so the loop
   * reads the way an interview does: the probe comes before moving on.
   */
  const addFollowup = (question: InterviewQuestion, afterId: string) => {
    setQuestions((current) => {
      const at = current.findIndex((row) => row.id === afterId);
      const next = [...current];

      next.splice(at < 0 ? current.length : at + 1, 0, question);

      return next;
    });
  };

  const changeScope = () => {
    setFocus(null);
    setQuestions([]);
    setAnswers({});
    setFeedback({});
    setReport(null);
    setReportFailed(false);
    setSaved([]);
    window.scrollTo(0, 0);
  };

  return (
    <div className="grain relative min-h-screen bg-ink text-bone">
      <Nav />

      <main id="main" className="pt-[74px]">
        {reporting || report || reportFailed ? (
          <Shell className="py-8 lg:py-10">
            <InterviewResult
              focus={focus}
              questions={questions}
              answers={answers}
              feedback={feedback}
              report={report}
              saved={saved}
              failed={reportFailed}
              loading={reporting}
              onRetry={() => void finish()}
              onAgain={again}
              onChangeScope={changeScope}
            />
          </Shell>
        ) : focus && questions.length > 0 ? (
          <Shell className="py-8 lg:py-10">
            <LiveInterview
              focus={focus}
              questions={questions}
              answers={answers}
              feedback={feedback}
              onAnswer={(id, entry) =>
                setAnswers((current) => ({ ...current, [id]: entry }))
              }
              onFeedback={(id, evaluation) =>
                setFeedback((current) => ({ ...current, [id]: evaluation }))
              }
              onFollowup={addFollowup}
              onEnd={() => void finish()}
            />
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
                        Upload the résumé you actually send, name the role you are being
                        interviewed for, name the subject, or give all three. Metacog builds one
                        loop around whatever you give, asks it, then reads the whole interview
                        back to you.
                      </p>
                    </Reveal>
                  </div>

                  <div className="lg:col-span-4 lg:justify-self-end">
                    <Reveal delay={0.18}>
                      <div className="flex flex-wrap items-center gap-x-8 gap-y-3 font-mono text-[10px] uppercase tracking-[0.24em] text-cream">
                        <span>{count} questions</span>
                        <span>~{Math.max(5, Math.round(count * 3.5))} min</span>
                        <span>camera on</span>
                      </div>
                    </Reveal>
                  </div>
                </div>
              </Shell>
            </section>

            <Shell className="grid gap-10 py-12 lg:grid-cols-12 lg:gap-12 lg:py-14">
              {apiDown ? (
                <p
                  role="alert"
                  className="border border-sand/40 bg-espresso/60 px-4 py-3 text-[12px] leading-relaxed text-cream lg:col-span-12"
                >
                  {API_DOWN}
                </p>
              ) : null}

              <div className="lg:col-span-7">
                <p className="font-mono text-[10px] uppercase tracking-[0.28em] text-sand">
                  Build the loop from
                </p>
                <p className="mt-2 max-w-[52ch] text-[12.5px] leading-relaxed text-taupe">
                  Any one of the three, or any combination of them. Only what you give is used,
                  and nothing is assumed for you.
                </p>

                <div className="mt-7 space-y-4">
                  <section className="border border-sand/30 bg-espresso/50 p-5 sm:p-6">
                    <div className="flex flex-wrap items-center justify-between gap-3">
                      <p className="font-mono text-[9px] uppercase tracking-[0.28em] text-sand">
                        01 · Résumé{" "}
                        <span className="normal-case tracking-normal text-taupe">optional</span>
                      </p>

                      {reading ? (
                        <button
                          type="button"
                          onClick={clearResume}
                          className="font-mono text-[9px] uppercase tracking-[0.24em] text-taupe transition-colors duration-300 hover:text-bone"
                        >
                          Remove
                        </button>
                      ) : null}
                    </div>

                    {reading ? (
                      <div className="mt-5">
                        <p className="truncate font-display text-2xl leading-tight text-bone">
                          {reading.source}
                        </p>

                        <p className="mt-3 text-[12.5px] leading-relaxed text-taupe">
                          {reading.note}
                        </p>

                        <div className="mt-5">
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

                        <div className="mt-5">
                          <p className="flex flex-wrap items-baseline gap-3 font-mono text-[9px] uppercase tracking-[0.28em] text-sand">
                            Entries, subjects &amp; skills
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
                                    title={item.detail ?? undefined}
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
                        className={`mt-4 flex cursor-pointer flex-col items-center justify-center gap-3 border border-dashed px-6 py-10 text-center transition-colors duration-300 ${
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
                        <span aria-hidden="true" className="font-display text-2xl text-cream">
                          ↑
                        </span>
                        <span className="font-display text-xl leading-tight text-bone">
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
                  </section>

                  <section className="border border-sand/30 bg-espresso/50 p-5 sm:p-6">
                    <p className="font-mono text-[9px] uppercase tracking-[0.28em] text-sand">
                      02 · Role{" "}
                      <span className="normal-case tracking-normal text-taupe">optional</span>
                    </p>

                    <label className="mt-4 flex flex-col gap-2">
                      <span className="sr-only">Role</span>
                      <input
                        type="text"
                        list="interview-roles"
                        value={role}
                        onChange={(event) => setRole(event.target.value)}
                        placeholder="Backend engineer"
                        className={FIELD_CLASS}
                      />
                    </label>

                    <datalist id="interview-roles">
                      {ROLES.map((option) => (
                        <option key={option} value={option} />
                      ))}
                    </datalist>

                    <p className="mt-3 text-[12px] leading-relaxed text-taupe">
                      The role the loop is being run for. Leave it empty to be asked about the
                      rest only.
                    </p>
                  </section>

                  <section className="border border-sand/30 bg-espresso/50 p-5 sm:p-6">
                    <p className="font-mono text-[9px] uppercase tracking-[0.28em] text-sand">
                      03 · Subject{" "}
                      <span className="normal-case tracking-normal text-taupe">optional</span>
                    </p>

                    <label className="mt-4 flex flex-col gap-2">
                      <span className="sr-only">Subject</span>
                      <select
                        value={subject}
                        onChange={(event) => setSubject(event.target.value)}
                        className={FIELD_CLASS}
                      >
                        <option value="" className="bg-ink text-bone">
                          No particular subject
                        </option>
                        {SUBJECTS.map((option) => (
                          <option key={option} value={option} className="bg-ink text-bone">
                            {option}
                          </option>
                        ))}
                      </select>
                    </label>

                    <p className="mt-3 text-[12px] leading-relaxed text-taupe">
                      The subject the questions should land in. With a résumé, the two are
                      connected rather than asked about separately.
                    </p>
                  </section>
                </div>

                <div className="mt-7 border-t border-sand/25 pt-7">
                  <p className="font-mono text-[9px] uppercase tracking-[0.28em] text-sand">
                    How many questions
                  </p>

                  <div className="mt-3 flex flex-wrap gap-2">
                    {COUNTS.map((value) => (
                      <button
                        key={value}
                        type="button"
                        aria-pressed={count === value}
                        onClick={() => setCount(value)}
                        className={`border px-4 py-2.5 font-mono text-[9px] uppercase tracking-[0.22em] transition-colors duration-300 ${
                          count === value
                            ? "border-cream bg-cream text-ink"
                            : "border-sand/35 text-taupe hover:border-cream/60 hover:text-cream"
                        }`}
                      >
                        {value}
                      </button>
                    ))}
                  </div>

                  <p className="mt-3 text-[12px] leading-relaxed text-taupe">
                    Pick what fits your time. About three and a half minutes an answer, and the
                    whole interview is read once at the end.
                  </p>

                  {savedSessions.length > 0 ? (
                    <div className="mt-7 border-t border-sand/25 pt-7">
                      <p className="font-mono text-[10px] uppercase tracking-[0.28em] text-sand">
                        Past interviews
                      </p>
                      <ul className="mt-3 space-y-2">
                        {savedSessions.map((session) => (
                          <li key={session.id}>
                            <button
                              type="button"
                              disabled={openingSession}
                              onClick={() => {
                                setOpeningSession(true);
                                void getInterviewSession(session.id).then((result) => {
                                  setOpeningSession(false);
                                  if (!result || !result.report) {
                                    return;
                                  }
                                  const report = result.report as InterviewReport;
                                  setReport(report);
                                  setFocus({
                                    resume: null,
                                    role: session.role,
                                    subject: null,
                                  });
                                  setQuestions(
                                    report.questions.map((row, index) => ({
                                      id: `saved-${session.id}-${index}`,
                                      focus: row.focus,
                                      text: row.focus,
                                      followup: false,
                                    })),
                                  );
                                  setAnswers({});
                                  setFeedback({});
                                  setSaved([]);
                                  setSessionId(session.id);
                                  window.scrollTo(0, 0);
                                });
                              }}
                              className="flex w-full items-center justify-between gap-4 border border-sand/20 px-4 py-3 text-left transition-colors duration-300 hover:border-sand/50 hover:bg-cream/[0.05] disabled:opacity-50"
                            >
                              <span className="min-w-0">
                                <span className="block font-mono text-[9px] uppercase tracking-[0.24em] text-taupe">
                                  {new Date(session.created_at).toLocaleDateString()} ·{" "}
                                  {session.status}
                                </span>
                                <span className="mt-1 block truncate font-display text-lg leading-tight text-bone">
                                  {session.title}
                                </span>
                              </span>
                              <span className="font-mono text-[10px] tracking-[0.2em] text-cream">
                                {session.score !== null ? `${Math.round(session.score)}` : "—"}
                              </span>
                            </button>
                          </li>
                        ))}
                      </ul>
                    </div>
                  ) : null}
                </div>

                <div className="mt-7 flex flex-wrap items-center gap-5 border-t border-sand/25 pt-7">
                  <button
                    type="button"
                    onClick={() => void start()}
                    disabled={!ready || building}
                    className="group inline-flex items-center gap-3 bg-cream px-6 py-4 font-mono text-[10px] uppercase tracking-[0.26em] text-ink transition-colors duration-300 hover:bg-linen disabled:cursor-not-allowed disabled:bg-cream/35"
                  >
                    {building ? "Building the loop…" : "Start interview"}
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
                    Your answers stay in this tab. One is only sent when you ask for feedback on
                    it, and the whole interview when you end it.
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
  focus: InterviewFocus;
  questions: InterviewQuestion[];
  answers: Record<string, AnswerEntry>;
  feedback: Record<string, Evaluation>;
  onAnswer: (id: string, entry: AnswerEntry) => void;
  onFeedback: (id: string, evaluation: Evaluation) => void;
  onFollowup: (question: InterviewQuestion, afterId: string) => void;
  onEnd: () => void;
};

function LiveInterview({
  focus,
  questions,
  answers,
  feedback,
  onAnswer,
  onFeedback,
  onFollowup,
  onEnd,
}: LiveInterviewProps) {
  const reduce = useReducedMotion();
  const [index, setIndex] = useState(0);
  const [elapsed, setElapsed] = useState(0);
  const [typed, setTyped] = useState("");
  const [voiceOn, setVoiceOn] = useState(() => readVoicePreference());
  const [narrating, setNarrating] = useState(false);
  const listeningRef = useRef(false);
  const question = questions[index] ?? questions[0]!;
  const voiceReady = speech.supported;
  const spoken = voiceOn && voiceReady;
  const [status, setStatus] = useState<ListenerStatus>("idle");
  const [captureSeconds, setCaptureSeconds] = useState(0);
  const [level, setLevel] = useState(0);
  const [micProblem, setMicProblem] = useState<MicProblem | "">("");
  const [notice, setNotice] = useState("");
  const [typing, setTyping] = useState(false);
  const [grading, setGrading] = useState(false);
  const [gradingFailed, setGradingFailed] = useState(false);
  // One follow-up per answer, written only when the candidate asks for one.
  const [probed, setProbed] = useState<Record<string, true>>({});
  const [writingFollowup, setWritingFollowup] = useState(false);
  const [followupFailed, setFollowupFailed] = useState(false);
  const [followupNone, setFollowupNone] = useState(false);
  const [voiceName, setVoiceName] = useState(() => readVoiceName() ?? "");
  const [voiceList, setVoiceList] = useState<VoiceChoice[]>([]);
  const recorder = useRef<AnswerRecorder | null>(null);
  const micReady = recordingSupported();
  const composing = typing || !micReady;
  const capturing = status === "starting" || status === "listening";
  const listening = capturing || status === "transcribing";
  const entry = answers[question.id] ?? null;
  const verdict = feedback[question.id] ?? null;
  // A follow-up is asked on top of the loop rather than as one of its
  // questions, so the count, the progress and the end all read the questions
  // that were chosen. A follow-up is shown at its parent's number.
  const originals = questions.filter((row) => !row.followup);
  const position = questions
    .slice(0, index + 1)
    .filter((row) => !row.followup).length;
  const answered = originals.filter((row) => answers[row.id]).length;
  const last = position >= originals.length;
  const speaking = spoken ? narrating : typed.length < question.text.length;

  useEffect(() => {
    const id = window.setInterval(() => setElapsed((value) => value + 1), 1000);

    return () => window.clearInterval(id);
  }, []);

  // Muted: the question is revealed as a caption, at reading pace.
  useEffect(() => {
    if (spoken) {
      setTyped(question.text);
      return;
    }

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
  }, [question, spoken]);

  // The browser's voice list fills in asynchronously, so follow it.
  useEffect(() => {
    if (!speech.supported) {
      return;
    }

    return speech.watch(() => {
      setVoiceList(speech.voices());
      setVoiceName((current) => current || speech.currentVoice());
    });
  }, []);

  // Spoken: the audio paces the loop, and the caption is the whole question.
  const narrate = useCallback(() => {
    // Never talk over a live microphone.
    if (listeningRef.current) {
      return;
    }

    speech.prepare();
    speech.speak(question.text, {
      onStart: () => setNarrating(true),
      onEnd: () => setNarrating(false),
      onError: () => setNarrating(false),
    });
  }, [question]);

  useEffect(() => {
    if (!spoken) {
      speech.cancel();
      setNarrating(false);
      return;
    }

    narrate();

    return () => {
      speech.cancel();
      setNarrating(false);
    };
  }, [spoken, narrate]);

  // A hidden tab should not keep talking.
  useEffect(() => {
    if (!spoken) {
      return;
    }

    const onVisibilityChange = () => {
      if (document.hidden) {
        speech.cancel();
        setNarrating(false);
      }
    };

    document.addEventListener("visibilitychange", onVisibilityChange);

    return () =>
      document.removeEventListener("visibilitychange", onVisibilityChange);
  }, [spoken]);

  // The capture clock: proof the microphone is still open.
  useEffect(() => {
    if (status !== "listening") {
      setCaptureSeconds(0);
      return;
    }

    const id = window.setInterval(
      () => setCaptureSeconds((value) => value + 1),
      1000,
    );

    return () => window.clearInterval(id);
  }, [status]);

  const toggleVoice = () => {
    const next = !voiceOn;
    setVoiceOn(next);
    writeVoicePreference(next);

    if (!next) {
      speech.cancel();
      setNarrating(false);
    }
  };

  const chooseVoice = (name: string) => {
    setVoiceName(name);
    writeVoiceName(name || null);
    speech.setVoice(name || null);

    if (spoken) {
      narrate();
    }
  };

  // An answer belongs to its question: moving on keeps it.
  useEffect(() => {
    listeningRef.current = false;
    setStatus("idle");
    setLevel(0);
    setMicProblem("");
    setNotice("");
    setTyping(false);
    setGrading(false);
    setGradingFailed(false);
    setWritingFollowup(false);
    setFollowupFailed(false);
    setFollowupNone(false);

    return () => {
      recorder.current?.dispose();
      recorder.current = null;
    };
  }, [question]);

  const startAnswer = async () => {
    if (status !== "idle") {
      return;
    }

    // The interviewer stops talking the moment the answer starts.
    speech.cancel();
    setNarrating(false);

    setTyping(false);
    setMicProblem("");
    setNotice("");
    setStatus("starting");

    const next = new AnswerRecorder({
      onStatus: (value) => setStatus(value),
      onLevel: (value) => setLevel(value),
      onError: (problem) => setMicProblem(problem),
    });

    recorder.current = next;
    listeningRef.current = true;

    const started = await next.start();

    if (!started) {
      recorder.current = null;
      listeningRef.current = false;
      setLevel(0);
      setStatus("idle");
    }
  };

  /**
   * Close the microphone, transcribe what it recorded, and keep the answer.
   *
   * The recording is sent to the API, which transcribes it with Whisper. The
   * browser's own speech service is not used: on some machines it ended the
   * session the moment it started, while a recording only needs the
   * microphone.
   */
  const stopAnswer = async () => {
    const active = recorder.current;
    const questionId = question.id;

    listeningRef.current = false;
    setLevel(0);

    if (!active) {
      setStatus("idle");
      return;
    }

    recorder.current = null;
    setStatus("transcribing");

    const recording = await active.stop();

    if (!recording) {
      setStatus("idle");
      setNotice("The microphone recorded nothing. Check it, then start again.");
      return;
    }

    const heard = await requestTranscription(recording.blob, recording.seconds);

    setStatus("idle");

    if (!heard) {
      // A recording that came back empty and an API that is not running look
      // the same from here, so the API is asked which one it was.
      setNotice(
        (await apiReachable())
          ? "The recording could not be transcribed. Type the answer instead."
          : API_DOWN,
      );
      return;
    }

    const stats = measureAnswer(heard.text, heard.timing);

    if (stats.empty) {
      setNotice("Nothing was heard. Check the microphone, then start again.");
      return;
    }

    onAnswer(questionId, { text: heard.text, stats });
  };

  const typeAnswer = (text: string) => {
    setGradingFailed(false);
    onAnswer(question.id, {
      text,
      stats: measureAnswer(text, { seconds: 0, pauses: 0, longestPause: 0 }),
    });
  };

  const requestFeedback = async () => {
    if (!entry || grading || entry.stats.empty) {
      return;
    }

    const questionId = question.id;
    const given = entry;

    setGrading(true);
    setGradingFailed(false);

    const result = await requestEvaluation({
      question: question.text,
      focus: question.focus,
      answer: given.text,
      stats: given.stats,
    });

    setGrading(false);

    if (!result) {
      setGradingFailed(true);

      if (!(await apiReachable())) {
        setNotice(API_DOWN);
      }

      return;
    }

    onFeedback(questionId, result);
  };

  /**
   * Ask for the follow-up an answer earns, when the candidate asks for one.
   *
   * The read is an option like feedback: nothing is sent until the button is
   * pressed, and an answer with nothing to probe says so instead of inserting
   * a question. The follow-up it writes is not one of the interview's
   * questions - it is placed after the answer it belongs to, the loop steps
   * into it, and the chosen count does not move.
   */
  const askFollowup = async () => {
    if (!entry || entry.stats.empty || writingFollowup || probed[question.id]) {
      return;
    }

    const questionId = question.id;
    const given = entry;

    setWritingFollowup(true);
    setFollowupFailed(false);
    setFollowupNone(false);
    setNotice("");

    const result = await requestFollowup({
      question: question.text,
      focus: question.focus,
      answer: given.text,
      stats: given.stats,
      role: focus.role,
      subject: focus.subject,
      asked: questions.filter((row) => row.followup).map((row) => row.text),
    });

    setWritingFollowup(false);

    if (result.status === "failed") {
      setFollowupFailed(true);

      if (!(await apiReachable())) {
        setNotice(API_DOWN);
      }

      return;
    }

    if (result.status === "none") {
      setFollowupNone(true);
      return;
    }

    setProbed((current) => ({ ...current, [questionId]: true }));
    onFollowup(
      {
        id: `follow-${questionId}-${Date.now().toString(36)}`,
        focus: `Follow-up · ${result.followup.kind}`,
        text: result.followup.text,
        followup: true,
      },
      questionId,
    );

    // The follow-up is asked next, so the loop steps into it.
    setIndex((value) => value + 1);
  };

  const captureLabel =
    status === "starting"
      ? "Asking for the microphone…"
      : status === "listening"
        ? `Recording · ${clock(captureSeconds)}`
        : status === "transcribing"
          ? "Transcribing your answer…"
          : entry
            ? "Answer captured"
            : "Your answer";

  return (
    <div className="relative overflow-hidden border border-sand/30 bg-espresso/70">
      <div className="fixed bottom-4 left-4 z-40">
        <SelfView />
      </div>

      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-sand/20 px-5 py-3">
        <span className="flex flex-wrap items-center gap-3">
          <span className="flex items-center gap-2 font-mono text-[9px] uppercase tracking-[0.3em] text-cream">
            <span
              aria-hidden="true"
              className="h-1.5 w-1.5 animate-pulse rounded-full bg-sand"
            />
            Live
          </span>

          {voiceReady ? (
            <button
              type="button"
              aria-pressed={voiceOn}
              onClick={toggleVoice}
              title="Read the questions aloud"
              className={`border px-2.5 py-1.5 font-mono text-[8px] uppercase tracking-[0.22em] transition-colors duration-300 ${
                voiceOn
                  ? "border-cream/60 bg-cream/10 text-cream"
                  : "border-sand/35 text-taupe hover:border-cream/50 hover:text-cream"
              }`}
            >
              {voiceOn ? "Voice on" : "Voice off"}
            </button>
          ) : null}

          {spoken && voiceList.length > 0 ? (
            <label className="flex items-center gap-2">
              <span className="sr-only">Question voice</span>
              <select
                value={voiceName}
                onChange={(event) => chooseVoice(event.target.value)}
                className="max-w-[190px] border border-sand/30 bg-ink px-2 py-1.5 font-mono text-[8px] uppercase tracking-[0.18em] text-cream"
              >
                {voiceList.map((voice) => (
                  <option key={voice.name} value={voice.name}>
                    {voice.label}
                  </option>
                ))}
              </select>
            </label>
          ) : null}
        </span>

        <span className="font-mono text-[9px] uppercase tracking-[0.24em] text-taupe">
          {focusSummary(focus)}
        </span>

        <span className="font-mono text-[9px] uppercase tracking-[0.24em] text-taupe">
          {String(position).padStart(2, "0")} / {String(originals.length).padStart(2, "0")} ·{" "}
          {clock(elapsed)}
        </span>
      </div>

      <div className="relative flex min-h-[680px] flex-col items-center justify-center px-6 pb-64 pt-14 sm:pb-60">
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

        {question.followup ? (
          <p className="mt-2 max-w-[42ch] text-center text-[11.5px] leading-relaxed text-taupe">
            A follow-up on the answer you just gave.
          </p>
        ) : null}

        {spoken ? (
          <button
            type="button"
            onClick={narrate}
            disabled={listening}
            className="mt-4 border border-sand/40 px-4 py-2 font-mono text-[9px] uppercase tracking-[0.24em] text-cream transition-colors duration-300 hover:border-cream/70 hover:bg-cream/10 disabled:cursor-not-allowed disabled:border-sand/20 disabled:text-slate"
          >
            {capturing ? "Recording" : narrating ? "Playing" : "Play question"}
          </button>
        ) : null}

        <section className="mt-7 w-full max-w-[56ch] border border-sand/25 bg-ink/40 px-4 py-3.5">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <p className="flex items-center gap-2 font-mono text-[8px] uppercase tracking-[0.28em] text-sand">
              {capturing ? (
                <span
                  aria-hidden="true"
                  className="h-1.5 w-1.5 animate-pulse rounded-full bg-sand"
                />
              ) : null}
              {captureLabel}
              {capturing ? (
                <span
                  aria-hidden="true"
                  title="Microphone level"
                  className="h-1 w-14 overflow-hidden bg-sand/25"
                >
                  <span
                    className="block h-1 bg-cream transition-[width] duration-100"
                    style={{ width: `${Math.round(level * 100)}%` }}
                  />
                </span>
              ) : null}
            </p>

            <div className="flex flex-wrap items-center gap-2">
              {micReady ? (
                <button
                  type="button"
                  onClick={
                    capturing ? () => void stopAnswer() : () => void startAnswer()
                  }
                  disabled={status === "starting" || status === "transcribing"}
                  className={`border px-3 py-2 font-mono text-[8px] uppercase tracking-[0.22em] transition-colors duration-300 ${
                    capturing
                      ? "border-cream bg-cream text-ink"
                      : "border-sand/40 text-cream hover:border-cream/70 hover:bg-cream/10"
                  } disabled:cursor-not-allowed disabled:border-sand/20 disabled:text-slate`}
                >
                  {status === "transcribing"
                    ? "Transcribing"
                    : capturing
                      ? "Stop"
                      : entry
                        ? "Record again"
                        : "Start answering"}
                </button>
              ) : null}

              {micReady ? (
                <button
                  type="button"
                  onClick={() => {
                    void stopAnswer();
                    setTyping((value) => !value);
                  }}
                  className="border border-sand/35 px-3 py-2 font-mono text-[8px] uppercase tracking-[0.22em] text-taupe transition-colors duration-300 hover:border-cream/50 hover:text-cream"
                >
                  {composing ? "Use the mic" : "Type instead"}
                </button>
              ) : null}
            </div>
          </div>

          {composing ? (
            <textarea
              value={entry?.text ?? ""}
              onChange={(event) => typeAnswer(event.target.value)}
              rows={4}
              placeholder="Type your answer."
              className={`${FIELD_CLASS} mt-3 resize-none`}
            />
          ) : entry?.text ? (
            <p className="mt-3 border-l border-sand/40 pl-3 text-[13px] leading-relaxed text-bone/85">
              {entry.text}
            </p>
          ) : capturing ? (
            <p className="mt-3 text-[12px] leading-relaxed text-taupe">
              Recording. Answer out loud, then press stop.
            </p>
          ) : status === "transcribing" ? (
            <p className="mt-3 text-[12px] leading-relaxed text-taupe">
              Turning the recording into text.
            </p>
          ) : (
            <p className="mt-3 text-[12px] leading-relaxed text-taupe">
              Answer out loud, then press stop. The recording is transcribed by the
              API when you stop.
            </p>
          )}

          {entry && !listening && !entry.stats.empty ? (
            <p className="mt-3 flex flex-wrap items-center gap-x-3 gap-y-1 font-mono text-[8px] uppercase tracking-[0.22em] text-taupe">
              <span>{entry.stats.words} words</span>
              {entry.stats.wordsPerMinute > 0 ? (
                <span>{entry.stats.wordsPerMinute} wpm</span>
              ) : null}
              {entry.stats.seconds > 0 ? <span>{entry.stats.seconds}s</span> : null}
              {entry.stats.seconds > 0 ? (
                <span>{entry.stats.pauses} pauses</span>
              ) : null}
              {entry.stats.longestPause > 0 ? (
                <span>longest {entry.stats.longestPause}s</span>
              ) : null}
              {entry.stats.fillers > 0 ? (
                <span>{entry.stats.fillers} fillers</span>
              ) : null}
            </p>
          ) : null}

          {entry && !listening && !verdict ? (
            <button
              type="button"
              onClick={() => void requestFeedback()}
              disabled={grading || entry.stats.empty}
              className="mt-3 border border-sand/40 px-3 py-2 font-mono text-[8px] uppercase tracking-[0.22em] text-cream transition-colors duration-300 hover:border-cream/70 hover:bg-cream/10 disabled:cursor-not-allowed disabled:border-sand/20 disabled:text-slate"
            >
              {grading ? "Reading your answer…" : "Get feedback"}
            </button>
          ) : null}

          {entry && !listening && !question.followup && !probed[question.id] ? (
            <button
              type="button"
              onClick={() => void askFollowup()}
              disabled={writingFollowup || grading || entry.stats.empty}
              className="mt-2 border border-sand/40 px-3 py-2 font-mono text-[8px] uppercase tracking-[0.22em] text-cream transition-colors duration-300 hover:border-cream/70 hover:bg-cream/10 disabled:cursor-not-allowed disabled:border-sand/20 disabled:text-slate"
            >
              {writingFollowup ? "Reading for a follow-up…" : "Ask a follow-up"}
            </button>
          ) : null}

          {followupNone ? (
            <p className="mt-2 text-[11.5px] leading-relaxed text-cream/85">
              That answer holds. There is nothing to probe.
            </p>
          ) : null}

          {followupFailed ? (
            <p className="mt-2 text-[11.5px] leading-relaxed text-cream/85">
              The follow-up is unavailable right now. Your answer is still kept.
            </p>
          ) : null}

          {verdict ? (
            <div className="mt-3 border-t border-sand/20 pt-3">
              <p className="flex flex-wrap items-baseline gap-3 font-mono text-[8px] uppercase tracking-[0.24em]">
                <span className="text-cream">{verdict.verdict}</span>
                <span className="text-taupe">{verdict.score}/100</span>
              </p>

              <ul className="mt-2 space-y-1.5">
                {verdict.rubric.map((point) => (
                  <li key={point.name} className="text-[11.5px] leading-snug">
                    <span className={point.hit ? "text-cream" : "text-slate"}>
                      {point.hit ? "✓" : "·"} {point.name}
                    </span>
                    {point.evidence ? (
                      <span className="mt-0.5 block pl-3 text-[11px] italic leading-snug text-taupe/90">
                        “{point.evidence}”
                      </span>
                    ) : null}
                  </li>
                ))}
              </ul>

              {verdict.strengths.length > 0 ? (
                <p className="mt-2 text-[11.5px] leading-relaxed text-taupe">
                  Held: {verdict.strengths.join(" ")}
                </p>
              ) : null}

              {verdict.gaps.length > 0 ? (
                <p className="mt-1.5 text-[11.5px] leading-relaxed text-cream/85">
                  Next: {verdict.gaps.join(" ")}
                </p>
              ) : null}

              {verdict.modelAnswer ? (
                <p className="mt-2 border-l border-sand/30 pl-3 text-[11.5px] leading-relaxed text-taupe">
                  A strong answer: {verdict.modelAnswer}
                </p>
              ) : null}
            </div>
          ) : null}

          {gradingFailed && !verdict ? (
            <p className="mt-2 text-[11.5px] leading-relaxed text-cream/85">
              Feedback is unavailable right now. Your answer is still kept.
            </p>
          ) : null}

          {notice ? (
            <p className="mt-2 text-[11.5px] leading-relaxed text-cream/85">{notice}</p>
          ) : null}

          {micProblem ? (
            <p className="mt-2 text-[11.5px] leading-relaxed text-cream/85">
              {MIC_MESSAGES[micProblem]}
            </p>
          ) : null}
        </section>
      </div>

      <div className="absolute inset-x-0 bottom-0 flex items-end justify-end gap-4 border-t border-sand/20 bg-ink/60 px-4 pb-4 pt-4 backdrop-blur-sm sm:px-6">
        <div className="flex min-w-0 flex-col items-end gap-3">
          <div className="flex flex-wrap items-center justify-end gap-4">
            {last ? null : (
              <button
                type="button"
                onClick={() =>
                  setIndex((value) => Math.min(value + 1, questions.length - 1))
                }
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
              {last ? "End & read the interview" : "End early"}
            </button>
          </div>

          <p className="max-w-[42ch] text-right text-[11px] leading-relaxed text-taupe">
            {answered} of {originals.length} answered and kept. A follow-up is asked on top
            of the loop, so the count stays as you set it.
          </p>
        </div>
      </div>
    </div>
  );
}

type InterviewResultProps = {
  focus: InterviewFocus | null;
  questions: InterviewQuestion[];
  answers: Record<string, AnswerEntry>;
  feedback: Record<string, Evaluation>;
  report: InterviewReport | null;
  saved: { name: string; score: number }[];
  failed: boolean;
  loading: boolean;
  onRetry: () => void;
  onAgain: () => void;
  onChangeScope: () => void;
};

function InterviewResult({
  focus,
  questions,
  answers,
  feedback,
  report,
  saved,
  failed,
  loading,
  onRetry,
  onAgain,
  onChangeScope,
}: InterviewResultProps) {
  const answered = questions.filter((question) => answers[question.id]);

  return (
    <div className="relative overflow-hidden border border-sand/30 bg-espresso/70">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-sand/20 px-5 py-3">
        <span className="font-mono text-[9px] uppercase tracking-[0.3em] text-cream">
          Result
        </span>

        <span className="font-mono text-[9px] uppercase tracking-[0.24em] text-taupe">
          {focus ? focusSummary(focus) : "Interview"}
        </span>

        <span className="font-mono text-[9px] uppercase tracking-[0.24em] text-taupe">
          {answered.length} / {questions.length} answered
        </span>
      </div>

      {loading ? (
        <div className="flex min-h-[420px] flex-col items-center justify-center gap-4 px-6 text-center">
          <span aria-hidden="true" className="h-2 w-2 animate-pulse rounded-full bg-sand" />
          <p className="font-mono text-[9px] uppercase tracking-[0.3em] text-sand">
            Reading the whole interview
          </p>
          <p className="max-w-[46ch] text-[13px] leading-relaxed text-taupe">
            One call reads every answer together, so the scores can be compared with each
            other rather than judged one at a time.
          </p>
        </div>
      ) : report ? (
        <div className="px-5 py-7 sm:px-8">
          <p className="font-mono text-[9px] uppercase tracking-[0.3em] text-sand">
            Interview result
          </p>

          <p className="mt-3 flex flex-wrap items-baseline gap-4">
            <span className="font-display text-[clamp(2rem,4.4vw,3.2rem)] leading-none text-bone">
              {report.verdict}
            </span>
            <span className="font-mono text-[11px] uppercase tracking-[0.24em] text-cream">
              {report.score}/100
            </span>
          </p>

          {report.summary ? (
            <p className="mt-4 max-w-[62ch] text-[13.5px] leading-relaxed text-taupe">
              {report.summary}
            </p>
          ) : null}

          {saved.length > 0 ? (
            <p className="mt-4 border-l border-sand/40 pl-4 text-[12.5px] leading-relaxed text-taupe">
              <span className="text-cream">Saved to skills.</span>{" "}
              {saved.map((entry) => `${entry.name} ${entry.score}`).join(" · ")}.{" "}
              <a
                href="#/skills"
                className="text-cream underline underline-offset-4 transition-colors duration-300 hover:text-bone"
              >
                Open skill intelligence →
              </a>
            </p>
          ) : null}

          <ul className="mt-7 space-y-3">
            {report.questions.map((row) => (
              <li
                key={row.index}
                className="grid gap-1.5 border-t border-sand/20 pt-3 sm:grid-cols-[auto_1fr_auto] sm:gap-4"
              >
                <span className="font-mono text-[9px] tracking-[0.26em] text-cream">
                  {String(row.index).padStart(2, "0")}
                </span>
                <span>
                  <span className="block font-mono text-[9px] uppercase tracking-[0.22em] text-taupe">
                    {row.focus}
                  </span>
                  {row.gap ? (
                    <span className="mt-1 block max-w-[62ch] text-[12.5px] leading-relaxed text-bone/85">
                      {row.gap}
                    </span>
                  ) : null}
                </span>
                <span className="font-mono text-[10px] tracking-[0.2em] text-cream sm:text-right">
                  {row.score}
                </span>
              </li>
            ))}
          </ul>

          {report.themes.length > 0 ? (
            <div className="mt-7">
              <p className="font-mono text-[9px] uppercase tracking-[0.3em] text-sand">
                Across the answers
              </p>
              <ul className="mt-3 space-y-3">
                {report.themes.map((theme) => (
                  <li key={theme.name}>
                    <span className="block font-display text-xl leading-tight text-bone">
                      {theme.name}
                    </span>
                    {theme.detail ? (
                      <span className="mt-1 block max-w-[62ch] text-[12.5px] leading-relaxed text-taupe">
                        {theme.detail}
                      </span>
                    ) : null}
                  </li>
                ))}
              </ul>
            </div>
          ) : null}

          {report.nextSteps.length > 0 ? (
            <div className="mt-7 border-t border-sand/20 pt-5">
              <p className="font-mono text-[9px] uppercase tracking-[0.3em] text-sand">
                This week
              </p>
              <ul className="mt-3 space-y-2 text-[12.5px] leading-relaxed text-cream/85">
                {report.nextSteps.map((step) => (
                  <li key={step}>{step}</li>
                ))}
              </ul>
            </div>
          ) : null}
        </div>
      ) : (
        <div className="px-5 py-7 sm:px-8">
          <p className="font-mono text-[9px] uppercase tracking-[0.3em] text-sand">
            Report unavailable
          </p>

          <p className="mt-3 max-w-[58ch] text-[13px] leading-relaxed text-taupe">
            {failed
              ? "The whole-interview report could not be generated right now. Every answer is kept below."
              : "No answer was given, so there is nothing to read yet."}
          </p>

          {answered.length > 0 ? (
            <ul className="mt-5 space-y-2">
              {answered.map((question, position) => {
                const entry = answers[question.id];
                const reading = feedback[question.id];

                return (
                  <li
                    key={question.id}
                    className="flex flex-wrap items-baseline gap-3 border-t border-sand/20 pt-2 text-[12px] text-taupe"
                  >
                    <span className="font-mono text-[9px] tracking-[0.26em] text-cream">
                      {String(position + 1).padStart(2, "0")}
                    </span>
                    <span className="font-mono text-[9px] uppercase tracking-[0.22em]">
                      {question.focus}
                    </span>
                    <span>{entry?.stats.words ?? 0} words</span>
                    {reading ? (
                      <span className="text-cream">{reading.score}/100</span>
                    ) : null}
                  </li>
                );
              })}
            </ul>
          ) : null}

          {failed ? (
            <button
              type="button"
              onClick={onRetry}
              className="mt-5 border border-sand/40 px-4 py-2.5 font-mono text-[9px] uppercase tracking-[0.24em] text-cream transition-colors duration-300 hover:border-cream/70 hover:bg-cream/10"
            >
              Try the report again
            </button>
          ) : null}
        </div>
      )}

      <div className="flex flex-wrap items-center gap-4 border-t border-sand/20 px-5 py-4">
        <button
          type="button"
          onClick={onAgain}
          disabled={questions.length === 0}
          className="group inline-flex items-center gap-3 bg-cream px-5 py-3 font-mono text-[9px] uppercase tracking-[0.24em] text-ink transition-colors duration-300 hover:bg-linen disabled:cursor-not-allowed disabled:bg-cream/35"
        >
          Run it again
          <span
            aria-hidden="true"
            className="transition-transform duration-500 group-hover:translate-x-1"
          >
            →
          </span>
        </button>

        <button
          type="button"
          onClick={onChangeScope}
          className="border border-sand/45 px-4 py-3 font-mono text-[9px] uppercase tracking-[0.24em] text-cream transition-colors duration-300 hover:border-cream/70 hover:bg-cream/10"
        >
          Change the scope
        </button>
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
    <div className="w-[132px] shrink-0 overflow-hidden border border-sand/40 bg-ink sm:w-[184px]">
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
