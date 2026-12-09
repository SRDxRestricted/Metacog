import { useEffect, useState } from "react";
import type { FormEvent } from "react";
import {
  appendSession,
  band,
  confidenceGap,
  lastPractised,
  momentum,
  nextAction,
  overdueBy,
  priority,
  rating,
  readability,
  reviewDue,
  sessionsOf,
  subjectSummaries,
  useSkillTopics,
  volatility,
  VIEWS,
  type ScoringView,
  type SessionKind,
  type Topic,
} from "../lib/skills";
import { Nav } from "./Nav";
import { loadSkillTopics, saveSkillTopics } from "../lib/skillSync";
import { FIELD_CLASS, Reveal, SectionLabel, Shell } from "./primitives";

function score(value: number | null) {
  return value === null ? "—" : Math.round(value).toString();
}

function Meter({ value, target }: { value: number; target: number }) {
  return (
    <div className="relative h-1 w-full bg-cream/10">
      <div
        className="absolute inset-y-0 left-0 bg-cream transition-[width] duration-500"
        style={{ width: `${Math.max(0, Math.min(100, value))}%` }}
      />
      <div
        aria-hidden="true"
        className="absolute -bottom-1 -top-1 w-px bg-bone/40"
        style={{ left: `${Math.max(0, Math.min(100, target))}%` }}
      />
    </div>
  );
}

function Trend({ value }: { value: number }) {
  if (Math.abs(value) < 1) {
    return <span className="font-mono text-[10px] uppercase tracking-[0.16em] text-taupe">steady</span>;
  }

  const up = value > 0;

  return (
    <span
      className={`font-mono text-[10px] uppercase tracking-[0.16em] ${up ? "text-cream" : "text-sand"}`}
    >
      <span aria-hidden="true">{up ? "▲" : "▼"}</span> {Math.round(Math.abs(value))}
      <span className="sr-only">{up ? " points up" : " points down"}</span>
    </span>
  );
}

function HistoryBars({ topic }: { topic: Topic }) {
  const sessions = sessionsOf(topic).slice(-10);

  if (sessions.length === 0) {
    return <p className="text-[12px] text-taupe">Nothing logged yet.</p>;
  }

  return (
    <div className="relative flex h-16 items-end gap-1.5 border-b border-sand/25 pb-1">
      <div
        aria-hidden="true"
        className="absolute inset-x-0 border-t border-dashed border-sand/50"
        style={{ bottom: `${topic.target}%` }}
      />
      {sessions.map((session) => (
        <div
          key={session.id}
          className={`flex-1 ${session.kind === "interview" ? "bg-cream" : "bg-sand/70"}`}
          style={{ height: `${Math.max(5, session.score)}%` }}
          title={`${session.kind} · ${session.score} · ${session.date}`}
        />
      ))}
    </div>
  );
}

function Standing({
  label,
  topic,
  value,
  note,
}: {
  label: string;
  topic: Topic | undefined;
  value: number | null;
  note: string;
}) {
  return (
    <div className="border border-sand/25 bg-cream/[0.03] p-6">
      <p className="font-mono text-[9px] uppercase tracking-[0.26em] text-sand">{label}</p>

      <p className="mt-3 font-display text-[21px] leading-tight text-bone">
        {topic ? topic.name : "—"}
      </p>

      <p className="mt-1.5 flex items-baseline gap-2 font-mono text-[13px] tracking-[0.06em] text-cream">
        {score(value)}
        <span className="font-mono text-[9px] uppercase tracking-[0.2em] text-taupe">
          {value !== null ? band(value).label : ""}
        </span>
      </p>

      <p className="mt-3 text-[12px] leading-relaxed text-taupe">{note}</p>
    </div>
  );
}

export function SkillsPage() {
  const [topics, setTopics] = useSkillTopics();

  // Pull a saved copy from the server when this browser has none, so progress
  // survives a cleared browser or a new device.
  useEffect(() => {
    let current = true;

    void loadSkillTopics().then((serverTopics) => {
      if (!current || !serverTopics || serverTopics.length === 0) {
        return;
      }

      setTopics((local) => (local.length === 0 ? (serverTopics as Topic[]) : local));
    });

    return () => {
      current = false;
    };
  }, [setTopics]);

  // Mirror every change to the server so other devices see it.
  useEffect(() => {
    const timer = window.setTimeout(() => {
      void saveSkillTopics(topics);
    }, 600);

    return () => window.clearTimeout(timer);
  }, [topics]);
  const [view, setView] = useState<ScoringView>("blended");
  const [subject, setSubject] = useState("all");
  const [openId, setOpenId] = useState<string | null>(null);
  const [logging, setLogging] = useState(false);
  const [logTopic, setLogTopic] = useState(topics[0]?.id ?? "");
  const [logKind, setLogKind] = useState<SessionKind>("quiz");
  const [logScore, setLogScore] = useState(60);

  const subjects = [...new Set(topics.map((topic) => topic.subject))];
  const readout = readability(topics, view);
  const summaries = subjectSummaries(topics, view);
  const totalSessions = topics.reduce((total, topic) => total + topic.sessions.length, 0);

  const scored = topics
    .map((topic) => ({
      topic,
      value: rating(topic, view),
      move: momentum(topic),
      priority: priority(topic, view),
      last: lastPractised(topic),
    }))
    .sort((a, b) => b.priority - a.priority);

  const ranked = [...scored]
    .filter((entry): entry is typeof entry & { value: number } => entry.value !== null)
    .sort((a, b) => a.value - b.value);

  const weakest = ranked[0];
  const strongest = ranked[ranked.length - 1];
  const rising = [...ranked].sort((a, b) => b.move - a.move)[0];
  const visible = scored.filter((entry) => subject === "all" || entry.topic.subject === subject);

  const submitLog = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();

    if (!logTopic) {
      return;
    }

    setTopics((current) =>
      current.map((topic) =>
        topic.id === logTopic ? appendSession(topic, logKind, logScore) : topic,
      ),
    );
    setOpenId(logTopic);
    setLogging(false);
  };

  return (
    <div className="grain relative min-h-screen bg-ink text-bone">
      <Nav />

      <main id="main" className="pt-[74px]">
        <section className="relative border-b border-sand/25">
          <div aria-hidden="true" className="section-edge" />

          <Shell className="pb-10 pt-14 sm:pt-16">
            <Reveal>
              <SectionLabel index="05">Skill intelligence</SectionLabel>
            </Reveal>

            <div className="mt-8 grid gap-8 lg:grid-cols-12 lg:items-end">
              <div className="lg:col-span-8">
                <Reveal delay={0.06}>
                  <h1 className="max-w-[22ch] font-display text-[clamp(2.4rem,5.2vw,4.4rem)] leading-[1.02] tracking-[-0.01em]">
                    What you know, <span className="italic text-cream">measured.</span>
                  </h1>
                </Reveal>

                <Reveal delay={0.12}>
                  <p className="mt-6 max-w-[58ch] text-[15px] leading-[1.75] text-taupe">
                    Every topic you have been quizzed or interviewed on, rated from
                    your latest result — so you know what to open next.
                  </p>
                </Reveal>
              </div>

              <div className="lg:col-span-4 lg:justify-self-end">
                <Reveal delay={0.18}>
                  <div className="flex flex-wrap items-center gap-x-8 gap-y-3 font-mono text-[10px] uppercase tracking-[0.24em] text-cream">
                    <span>{topics.length} topics</span>
                    <span>{totalSessions} sessions</span>
                    <span>
                      {readout.atTarget}/{readout.scored} at target
                    </span>
                  </div>
                </Reveal>
              </div>
            </div>
          </Shell>
        </section>

        {topics.length === 0 ? (
          <Shell className="pt-12 sm:pt-14">
            <div className="border border-dashed border-sand/40 bg-espresso/40 p-6 sm:p-7">
              <p className="font-mono text-[10px] uppercase tracking-[0.28em] text-sand">
                Nothing rated yet
              </p>

              <p className="mt-3 max-w-[62ch] text-[13px] leading-relaxed text-taupe">
                Every rating on this page comes from your own practice, so with nothing practised
                yet there is nothing to measure. Run an interview in the studio — each topic you
                answer is rated here — or upload notes in the knowledge hub to give the loop
                something to ask about.
              </p>

              <div className="mt-5 flex flex-wrap items-center gap-5">
                <a
                  href="#/interview"
                  className="bg-cream px-5 py-3 font-mono text-[10px] uppercase tracking-[0.26em] text-ink transition-colors duration-300 hover:bg-linen"
                >
                  Run an interview
                </a>
                <a
                  href="#/knowledge"
                  className="font-mono text-[10px] uppercase tracking-[0.24em] text-cream underline decoration-sand/50 underline-offset-4 transition-colors duration-300 hover:decoration-cream"
                >
                  Upload notes →
                </a>
              </div>
            </div>
          </Shell>
        ) : null}

        <Shell className="grid gap-3 pt-12 sm:grid-cols-3 sm:gap-4 sm:pt-14">
          <Standing
            label="Strongest"
            topic={strongest?.topic}
            value={strongest?.value ?? null}
            note={
              strongest
                ? `${strongest.topic.subject} · target ${strongest.topic.target}`
                : "Nothing rated yet."
            }
          />
          <Standing
            label="Weakest"
            topic={weakest?.topic}
            value={weakest?.value ?? null}
            note={
              weakest
                ? `${weakest.topic.subject} · target ${weakest.topic.target}`
                : "Nothing rated yet."
            }
          />
          <Standing
            label="Rising fastest"
            topic={rising?.topic}
            value={rising?.value ?? null}
            note={
              rising
                ? `${Math.round(rising.move)} points over the last two sessions`
                : "Nothing rated yet."
            }
          />
        </Shell>

        {summaries.length > 1 ? (
          <Shell className="grid gap-3 pt-3 sm:grid-cols-2 lg:grid-cols-3">
            {summaries.map((entry) => (
              <button
                key={entry.subject}
                type="button"
                aria-pressed={subject === entry.subject}
                onClick={() => setSubject(entry.subject)}
                title={`${entry.sessions} sessions across ${entry.topics} topics`}
                className={`border p-4 text-left transition-colors duration-300 ${
                  subject === entry.subject
                    ? "border-cream/70 bg-cream/[0.06]"
                    : "border-sand/25 hover:border-sand/60 hover:bg-cream/[0.03]"
                }`}
              >
                <span className="block truncate font-mono text-[8.5px] uppercase tracking-[0.24em] text-sand">
                  {entry.subject}
                </span>

                <span className="mt-2 flex flex-wrap items-baseline gap-2">
                  <span className="font-display text-2xl leading-none text-bone">
                    {entry.rating}
                  </span>
                  <span className="font-mono text-[9px] uppercase tracking-[0.18em] text-taupe">
                    {entry.topics} topics · {entry.sessions} sessions
                  </span>
                </span>

                <span className="mt-2 block text-[11.5px] leading-relaxed text-taupe">
                  Weakest: {entry.weakest.name}
                </span>
              </button>
            ))}
          </Shell>
        ) : null}

        <Shell className="grid gap-10 py-12 lg:grid-cols-12 lg:gap-12 lg:py-14">
          <div className="min-w-0 lg:col-span-8">
            <div className="border border-sand/25 bg-cream/[0.02]">
              <div className="flex flex-wrap items-center justify-between gap-3 border-b border-sand/20 px-5 py-4">
                <p className="font-mono text-[10px] uppercase tracking-[0.3em] text-sand">
                  Ratings
                </p>

                <div className="flex flex-wrap items-center gap-2">
                  <div role="group" aria-label="Scoring view" className="flex gap-1">
                    {VIEWS.map((entry) => (
                      <button
                        key={entry.id}
                        type="button"
                        aria-pressed={view === entry.id}
                        title={entry.note}
                        onClick={() => setView(entry.id)}
                        className={`border px-2.5 py-2 font-mono text-[8px] uppercase tracking-[0.18em] transition-colors duration-300 ${
                          view === entry.id
                            ? "border-cream bg-cream text-ink"
                            : "border-sand/30 text-taupe hover:border-cream/60 hover:text-cream"
                        }`}
                      >
                        {entry.label}
                      </button>
                    ))}
                  </div>

                  <label className="flex items-center gap-2 font-mono text-[9px] uppercase tracking-[0.2em] text-taupe">
                    <span className="sr-only">Filter by subject</span>
                    <select
                      value={subject}
                      onChange={(event) => setSubject(event.target.value)}
                      className="border border-sand/30 bg-ink px-2.5 py-2 font-mono text-[9px] uppercase tracking-[0.2em] text-bone focus:border-cream/60 focus:outline-none"
                    >
                      <option value="all" className="bg-ink text-bone">
                        All subjects
                      </option>
                      {subjects.map((entry) => (
                        <option key={entry} value={entry} className="bg-ink text-bone">
                          {entry}
                        </option>
                      ))}
                    </select>
                  </label>
                </div>
              </div>

              <ul>
                {visible.length === 0 ? (
                  <li className="px-5 py-10 text-[13px] leading-relaxed text-taupe">
                    No topics in this subject yet. Run an interview, and the topics you answer
                    are rated here.
                  </li>
                ) : null}

                {visible.map((entry) => {
                  const open = openId === entry.topic.id;
                  const detailId = `topic-${entry.topic.id}`;

                  return (
                    <li key={entry.topic.id} className="border-b border-sand/15 last:border-b-0">
                      <button
                        type="button"
                        aria-expanded={open}
                        aria-controls={detailId}
                        onClick={() => setOpenId(open ? null : entry.topic.id)}
                        className={`grid w-full grid-cols-[minmax(0,1fr)_auto] items-center gap-x-5 gap-y-3 px-5 py-5 text-left transition-colors duration-300 hover:bg-cream/[0.04] sm:grid-cols-[minmax(0,1fr)_150px_84px_14px] ${
                          open ? "bg-cream/[0.05]" : ""
                        }`}
                      >
                        <span className="min-w-0">
                          <span className="block truncate font-display text-[19px] leading-tight text-bone">
                            {entry.topic.name}
                          </span>
                          <span className="mt-2 block font-mono text-[8.5px] uppercase tracking-[0.22em] text-taupe">
                            {entry.topic.subject} ·{" "}
                            {entry.last ? `${entry.last.days}d ago` : "no sessions"}
                            {reviewDue(entry.topic, view) ? " · review due" : ""}
                          </span>
                        </span>

                        <span className="hidden items-center gap-3 sm:flex">
                          <span className="w-full">
                            <Meter value={entry.value ?? 0} target={entry.topic.target} />
                            <span className="mt-2 flex items-baseline gap-1.5 font-mono text-[10px] tracking-[0.12em] text-bone">
                              {score(entry.value)}
                              <span className="text-[8.5px] uppercase tracking-[0.18em] text-taupe">
                                / {entry.topic.target}
                              </span>
                            </span>
                          </span>
                        </span>

                        <span className="hidden sm:block">
                          <Trend value={entry.move} />
                        </span>

                        <span className="flex items-center justify-end gap-3 sm:justify-start">
                          <span className="font-mono text-[15px] text-bone sm:hidden">
                            {score(entry.value)}
                          </span>
                          <span
                            aria-hidden="true"
                            className={`font-mono text-[10px] text-sand transition-transform duration-300 ${
                              open ? "rotate-90" : ""
                            }`}
                          >
                            ›
                          </span>
                        </span>
                      </button>

                      {open ? (
                        <TopicDetail topic={entry.topic} id={detailId} view={view} />
                      ) : null}
                    </li>
                  );
                })}
              </ul>

              <div className="border-t border-sand/25 px-5 py-4">
                <button
                  type="button"
                  onClick={() => setLogging((current) => !current)}
                  aria-expanded={logging}
                  aria-controls="log-session"
                  disabled={topics.length === 0}
                  title={
                    topics.length === 0
                      ? "There is no topic to log against yet — run an interview first"
                      : undefined
                  }
                  className="flex items-center gap-2 font-mono text-[9px] uppercase tracking-[0.24em] text-cream transition-colors duration-300 hover:text-bone disabled:cursor-not-allowed disabled:text-taupe"
                >
                  <span aria-hidden="true" className="text-sm leading-none">
                    +
                  </span>
                  Log a session
                </button>
              </div>

              {logging && topics.length > 0 ? (
                <form
                  id="log-session"
                  onSubmit={submitLog}
                  className="border-t border-sand/20 bg-espresso/40 px-5 py-6"
                >
                  <div className="grid gap-4 sm:grid-cols-2">
                    <label className="flex flex-col gap-2">
                      <span className="font-mono text-[9px] uppercase tracking-[0.24em] text-taupe">
                        Topic
                      </span>
                      <select
                        value={logTopic}
                        onChange={(event) => setLogTopic(event.target.value)}
                        className={FIELD_CLASS}
                      >
                        {topics.map((topic) => (
                          <option key={topic.id} value={topic.id} className="bg-ink text-bone">
                            {topic.name}
                          </option>
                        ))}
                      </select>
                    </label>

                    <div className="flex flex-col gap-2">
                      <span className="font-mono text-[9px] uppercase tracking-[0.24em] text-taupe">
                        Session
                      </span>
                      <div className="flex gap-1">
                        {(["interview", "quiz"] as SessionKind[]).map((kind) => (
                          <button
                            key={kind}
                            type="button"
                            aria-pressed={logKind === kind}
                            onClick={() => setLogKind(kind)}
                            className={`flex-1 border px-3 py-3 font-mono text-[9px] uppercase tracking-[0.2em] transition-colors duration-300 ${
                              logKind === kind
                                ? "border-cream bg-cream text-ink"
                                : "border-sand/30 text-taupe hover:border-cream/60 hover:text-cream"
                            }`}
                          >
                            {kind}
                          </button>
                        ))}
                      </div>
                    </div>
                  </div>

                  <label className="mt-4 flex flex-col gap-2">
                    <span className="flex items-baseline justify-between font-mono text-[9px] uppercase tracking-[0.24em] text-taupe">
                      Score
                      <span className="text-[13px] tracking-normal text-bone">{logScore}</span>
                    </span>
                    <input
                      type="range"
                      min={0}
                      max={100}
                      step={1}
                      value={logScore}
                      onChange={(event) => setLogScore(Number(event.target.value))}
                      className="w-full accent-cream"
                    />
                  </label>

                  <div className="mt-5 flex flex-wrap items-center gap-5">
                    <button
                      type="submit"
                      className="bg-cream px-5 py-3 font-mono text-[9px] uppercase tracking-[0.24em] text-ink transition-colors duration-300 hover:bg-linen"
                    >
                      Add result
                    </button>
                    <button
                      type="button"
                      onClick={() => setLogging(false)}
                      className="font-mono text-[9px] uppercase tracking-[0.22em] text-taupe transition-colors duration-300 hover:text-bone"
                    >
                      Cancel
                    </button>
                  </div>
                </form>
              ) : null}
            </div>
          </div>

          <div className="min-w-0 lg:col-span-4">
            <div className="border border-sand/25 bg-cream/[0.03] p-6 lg:sticky lg:top-[98px]">
              <p className="font-mono text-[9.5px] uppercase tracking-[0.3em] text-sand">
                Work on next
              </p>

              {scored.length === 0 ? (
                <p className="mt-5 text-[12.5px] leading-relaxed text-taupe">
                  Nothing to order yet. A recorded result gives this list its first entry.
                </p>
              ) : null}

              <ol className="mt-5 space-y-5">
                {scored.slice(0, 3).map((entry, index) => (
                  <li key={entry.topic.id} className="grid grid-cols-[auto_1fr] gap-3">
                    <span className="font-mono text-[9.5px] tracking-[0.22em] text-cream">
                      {String(index + 1).padStart(2, "0")}
                    </span>
                    <span className="min-w-0">
                      <span className="flex flex-wrap items-baseline justify-between gap-2">
                        <span className="font-display text-[17px] leading-tight text-bone">
                          {entry.topic.name}
                        </span>
                        <span className="font-mono text-[10px] tracking-[0.14em] text-sand">
                          {score(entry.value)}
                        </span>
                      </span>
                      <span className="mt-1 block text-[11.5px] leading-relaxed text-taupe">
                        {band(entry.value ?? 0).label} ·{" "}
                        {entry.last ? `${entry.last.days}d since practice` : "no session yet"}
                      </span>
                      <a
                        href="#/interview"
                        className="mt-2 inline-block font-mono text-[8.5px] uppercase tracking-[0.2em] text-cream underline-offset-4 transition-colors duration-300 hover:text-bone hover:underline"
                      >
                        Run a loop
                      </a>
                    </span>
                  </li>
                ))}
              </ol>

              <p className="mt-6 border-t border-sand/20 pt-4 text-[11.5px] leading-relaxed text-taupe">
                Ranked by weakness, time since practice and weight. Interview
                studio results land here on their own.
              </p>
            </div>
          </div>
        </Shell>
      </main>
    </div>
  );
}

function TopicDetail({
  topic,
  id,
  view,
}: {
  topic: Topic;
  id: string;
  view: ScoringView;
}) {
  const value = rating(topic, view);
  const last = lastPractised(topic);
  const gap = confidenceGap(topic);
  const swing = volatility(topic);
  const late = overdueBy(topic, view);

  return (
    <div id={id} className="border-t border-sand/20 bg-espresso/40 px-5 py-5">
      <div className="grid gap-5 sm:grid-cols-2 sm:gap-6">
        <div>
          <p className="font-mono text-[8.5px] uppercase tracking-[0.24em] text-sand">
            Last ten sessions
          </p>
          <div className="mt-3">
            <HistoryBars topic={topic} />
          </div>
          <p className="mt-2 flex flex-wrap items-center gap-x-4 gap-y-1 font-mono text-[8px] uppercase tracking-[0.18em] text-taupe">
            <span className="flex items-center gap-1.5">
              <span aria-hidden="true" className="h-2 w-2 bg-cream" /> interview
            </span>
            <span className="flex items-center gap-1.5">
              <span aria-hidden="true" className="h-2 w-2 bg-sand/70" /> quiz
            </span>
          </p>
        </div>

        <div className="flex flex-col">
          <p className="flex items-baseline justify-between font-mono text-[8.5px] uppercase tracking-[0.24em] text-sand">
            {band(value ?? 0).label}
            <span className="text-[15px] tracking-normal text-bone">
              {score(value)} / {topic.target}
            </span>
          </p>

          <p className="mt-3 text-[12.5px] leading-relaxed text-taupe">
            {nextAction(topic, view)}
          </p>

          <p className="mt-3 font-mono text-[8.5px] uppercase tracking-[0.18em] text-taupe">
            {last ? `Last practised ${last.days} days ago` : "No sessions logged"}
          </p>

          {(() => {
            const missed = topic.sessions
              .filter((session) => session.kind === "quiz")
              .flatMap((session) => session.details ?? [])
              .filter((detail) => !detail.correct);

            if (missed.length === 0) {
              return null;
            }

            const unique = [...new Set(missed.map((detail) => detail.question))];

            return (
              <div className="mt-3 border-t border-sand/20 pt-3">
                <p className="font-mono text-[8.5px] uppercase tracking-[0.24em] text-sand">
                  Missed in quizzes
                </p>
                <ul className="mt-2 space-y-1.5 text-[11.5px] leading-snug text-taupe">
                  {unique.slice(0, 6).map((question) => (
                    <li key={question} className="border-l border-sand/40 pl-3">
                      {question}
                    </li>
                  ))}
                </ul>
              </div>
            );
          })()}

          <dl className="mt-3 space-y-1.5 border-t border-sand/20 pt-3 text-[11.5px] leading-snug">
            {gap !== null ? (
              <div className="flex items-baseline justify-between gap-3">
                <dt className="text-taupe">Interview vs quiz</dt>
                <dd className="font-mono text-[11px] text-cream">
                  {gap > 0 ? "+" : ""}
                  {Math.round(gap)}
                </dd>
              </div>
            ) : null}

            {topic.sessions.length > 1 ? (
              <div className="flex items-baseline justify-between gap-3">
                <dt className="text-taupe">Volatility across the last six</dt>
                <dd className="font-mono text-[11px] text-cream">
                  {Math.round(swing)}
                </dd>
              </div>
            ) : null}

            <div className="flex items-baseline justify-between gap-3">
              <dt className="text-taupe">Review</dt>
              <dd className={late > 0 ? "font-mono text-[11px] text-cream" : "font-mono text-[11px] text-taupe"}>
                {late > 0 ? `${late}d overdue` : "on schedule"}
              </dd>
            </div>
          </dl>

          <a
            href="#/interview"
            className="mt-auto pt-4 font-mono text-[9px] uppercase tracking-[0.22em] text-cream underline-offset-4 transition-colors duration-300 hover:text-bone hover:underline"
          >
            Run a loop →
          </a>
        </div>
      </div>
    </div>
  );
}
