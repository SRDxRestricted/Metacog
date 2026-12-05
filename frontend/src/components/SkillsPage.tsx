import { useState } from "react";
import type { FormEvent, ReactNode } from "react";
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
  reviewInterval,
  sessionsOf,
  subjectSummaries,
  useSkillTopics,
  VIEWS,
  volatility,
  type ScoringView,
  type SessionKind,
  type Topic,
} from "../lib/skills";
import { Nav } from "./Nav";
import { FIELD_CLASS, Reveal, SectionLabel, Shell } from "./primitives";

const SORTS = [
  { id: "priority", label: "Work on next" },
  { id: "rating-asc", label: "Weakest first" },
  { id: "rating-desc", label: "Strongest first" },
  { id: "stale", label: "Longest since practice" },
  { id: "momentum", label: "Falling fastest" },
] as const;

type SortId = (typeof SORTS)[number]["id"];

type Scored = {
  topic: Topic;
  value: number | null;
  move: number;
  priority: number;
  last: ReturnType<typeof lastPractised>;
};

const TONES = {
  strong: "text-cream",
  calm: "text-bone",
  quiet: "text-taupe",
} as const;

function score(value: number | null) {
  return value === null ? "—" : Math.round(value).toString();
}

function Meter({ value, target }: { value: number; target: number }) {
  return (
    <div className="relative h-1.5 w-full bg-cream/10">
      <div
        className="absolute inset-y-0 left-0 bg-cream transition-[width] duration-500"
        style={{ width: `${Math.max(0, Math.min(100, value))}%` }}
      />
      <div
        aria-hidden="true"
        className="absolute -bottom-1 -top-1 w-px bg-bone/50"
        style={{ left: `${Math.max(0, Math.min(100, target))}%` }}
      />
    </div>
  );
}

function Trend({ value }: { value: number }) {
  if (Math.abs(value) < 1) {
    return (
      <span className="font-mono text-[10px] uppercase tracking-[0.18em] text-taupe">
        steady
      </span>
    );
  }

  const up = value > 0;

  return (
    <span
      className={`font-mono text-[10px] uppercase tracking-[0.18em] ${
        up ? "text-cream" : "text-sand"
      }`}
    >
      <span aria-hidden="true">{up ? "▲" : "▼"}</span> {Math.round(Math.abs(value))}
      <span className="sr-only">{up ? " points up" : " points down"}</span>
    </span>
  );
}

function HistoryBars({ topic }: { topic: Topic }) {
  const sessions = sessionsOf(topic).slice(-10);

  if (sessions.length === 0) {
    return <p className="text-[12.5px] text-taupe">Nothing logged yet.</p>;
  }

  return (
    <div className="relative flex h-24 items-end gap-1.5 border-b border-sand/25 pb-1">
      <div
        aria-hidden="true"
        className="absolute inset-x-0 border-t border-dashed border-sand/50"
        style={{ bottom: `${topic.target}%` }}
      />
      {sessions.map((session) => (
        <div
          key={session.id}
          className={`flex-1 transition-colors duration-300 ${
            session.kind === "interview" ? "bg-cream" : "bg-sand/70"
          }`}
          style={{ height: `${Math.max(5, session.score)}%` }}
          title={`${session.kind} · ${session.score} · ${session.date}`}
        />
      ))}
    </div>
  );
}

export function SkillsPage() {
  const [topics, setTopics] = useSkillTopics();
  const [view, setView] = useState<ScoringView>("blended");
  const [subject, setSubject] = useState("all");
  const [sort, setSort] = useState<SortId>("priority");
  const [openId, setOpenId] = useState<string | null>(null);
  const [logging, setLogging] = useState(false);
  const [logTopic, setLogTopic] = useState(topics[0]?.id ?? "");
  const [logKind, setLogKind] = useState<SessionKind>("quiz");
  const [logScore, setLogScore] = useState(60);

  const activeView = VIEWS.find((entry) => entry.id === view) ?? VIEWS[0]!;
  const subjects = [...new Set(topics.map((topic) => topic.subject))];
  const readout = readability(topics, view);
  const summaries = subjectSummaries(topics, view);
  const totalSessions = topics.reduce((total, topic) => total + topic.sessions.length, 0);

  const scored: Scored[] = topics.map((topic) => ({
    topic,
    value: rating(topic, view),
    move: momentum(topic),
    priority: priority(topic, view),
    last: lastPractised(topic),
  }));

  const ranked = scored
    .filter((entry): entry is Scored & { value: number } => entry.value !== null)
    .sort((a, b) => a.value - b.value);

  const weakest = ranked[0];
  const strongest = ranked[ranked.length - 1];
  const rising = [...ranked].sort((a, b) => b.move - a.move)[0];

  const due = scored
    .filter((entry) => reviewDue(entry.topic, view))
    .sort((a, b) => overdueBy(b.topic, view) - overdueBy(a.topic, view));

  const queue = [...scored]
    .filter((entry) => entry.value !== null)
    .sort((a, b) => b.priority - a.priority)
    .slice(0, 4);

  const visible = scored
    .filter((entry) => subject === "all" || entry.topic.subject === subject)
    .sort((a, b) => {
      if (sort === "rating-asc") {
        return (a.value ?? 0) - (b.value ?? 0);
      }

      if (sort === "rating-desc") {
        return (b.value ?? 0) - (a.value ?? 0);
      }

      if (sort === "stale") {
        return (b.last?.days ?? 0) - (a.last?.days ?? 0);
      }

      if (sort === "momentum") {
        return a.move - b.move;
      }

      return b.priority - a.priority;
    });

  const gaps = scored
    .map((entry) => ({ entry, gap: confidenceGap(entry.topic) }))
    .filter((item): item is { entry: Scored; gap: number } => item.gap !== null)
    .sort((a, b) => Math.abs(b.gap) - Math.abs(a.gap));
  const widestGap = gaps[0];
  const leastStable = [...ranked].sort(
    (a, b) => volatility(b.topic) - volatility(a.topic),
  )[0];
  const neglected = [...ranked]
    .filter((entry) => entry.value >= 70 && (entry.last?.days ?? 0) > 30)
    .sort((a, b) => (b.last?.days ?? 0) - (a.last?.days ?? 0))[0];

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

          <Shell className="pb-12 pt-14 sm:pt-16">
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
                  <p className="mt-6 max-w-[64ch] text-[15px] leading-[1.75] text-taupe">
                    Every subject you have been interviewed on or quizzed on, rated from your latest
                    result in each. The page names your strongest ground, your weakest, and the four
                    topics your next week should actually go to.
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

        <Shell className="grid gap-10 py-12 lg:grid-cols-12 lg:gap-12 lg:py-14">
          <div className="min-w-0 lg:col-span-7">
            <div className="grid gap-3 sm:grid-cols-3">
              <Verdict
                label="Strongest"
                topic={strongest?.topic}
                value={strongest?.value ?? null}
                note={
                  strongest
                    ? `${strongest.topic.subject} · target ${strongest.topic.target}`
                    : "Nothing rated yet."
                }
                index="01"
                tone="strong"
              />
              <Verdict
                label="Weakest"
                topic={weakest?.topic}
                value={weakest?.value ?? null}
                note={
                  weakest
                    ? `${weakest.topic.weight === 3 ? "High weight" : "In your plan"} · ${
                        weakest.topic.subject
                      }`
                    : "Nothing rated yet."
                }
                index="02"
                tone="quiet"
              />
              <Verdict
                label="Rising fastest"
                topic={rising?.topic}
                value={rising?.value ?? null}
                note={
                  rising ? `${Math.round(rising.move)} points over the last two sessions` : "—"
                }
                index="03"
                tone="calm"
              />
            </div>

            <div className="mt-10 border border-sand/25 bg-cream/[0.02]">
              <div className="flex flex-wrap items-center justify-between gap-3 border-b border-sand/20 px-4 py-3">
                <p className="font-mono text-[10px] uppercase tracking-[0.3em] text-sand">
                  Ratings
                </p>

                <div
                  role="group"
                  aria-label="How the rating is scored"
                  className="flex flex-wrap gap-1"
                >
                  {VIEWS.map((entry) => (
                    <button
                      key={entry.id}
                      type="button"
                      aria-pressed={view === entry.id}
                      title={entry.note}
                      onClick={() => setView(entry.id)}
                      className={`border px-3 py-2 font-mono text-[9px] uppercase tracking-[0.2em] transition-colors duration-300 ${
                        view === entry.id
                          ? "border-cream bg-cream text-ink"
                          : "border-sand/30 text-taupe hover:border-cream/60 hover:text-cream"
                      }`}
                    >
                      {entry.label}
                    </button>
                  ))}
                </div>
              </div>

              <div className="flex flex-wrap items-center gap-2 border-b border-sand/20 px-4 py-3">
                <button
                  type="button"
                  aria-pressed={subject === "all"}
                  onClick={() => setSubject("all")}
                  className={`border px-3 py-1.5 font-mono text-[9px] uppercase tracking-[0.2em] transition-colors duration-300 ${
                    subject === "all"
                      ? "border-sand/70 bg-cream/10 text-bone"
                      : "border-transparent text-taupe hover:text-cream"
                  }`}
                >
                  All subjects
                </button>
                {subjects.map((entry) => (
                  <button
                    key={entry}
                    type="button"
                    aria-pressed={subject === entry}
                    onClick={() => setSubject(entry)}
                    className={`border px-3 py-1.5 font-mono text-[9px] uppercase tracking-[0.2em] transition-colors duration-300 ${
                      subject === entry
                        ? "border-sand/70 bg-cream/10 text-bone"
                        : "border-transparent text-taupe hover:text-cream"
                    }`}
                  >
                    {entry}
                  </button>
                ))}

                <label className="ml-auto flex items-center gap-2 font-mono text-[9px] uppercase tracking-[0.2em] text-sand">
                  Sort
                  <select
                    value={sort}
                    onChange={(event) => setSort(event.target.value as SortId)}
                    className="border border-sand/30 bg-ink px-2 py-1.5 font-mono text-[9px] uppercase tracking-[0.2em] text-bone focus:border-cream/60 focus:outline-none"
                  >
                    {SORTS.map((entry) => (
                      <option key={entry.id} value={entry.id} className="bg-ink text-bone">
                        {entry.label}
                      </option>
                    ))}
                  </select>
                </label>
              </div>

              <div className="hidden grid-cols-[minmax(0,1fr)_128px_84px_88px_16px] items-center gap-4 border-b border-sand/20 px-4 py-2 font-mono text-[8.5px] uppercase tracking-[0.24em] text-taupe sm:grid">
                <span>Topic</span>
                <span>Rating · target</span>
                <span>Trend</span>
                <span>Practised</span>
                <span />
              </div>

              <ul>
                {visible.length === 0 ? (
                  <li className="px-4 py-10 text-[13px] leading-relaxed text-taupe">
                    No topics in this subject yet. Log a result, or add the subject in the knowledge
                    hub.
                  </li>
                ) : null}

                {visible.map((entry) => {
                  const value = entry.value;
                  const open = openId === entry.topic.id;
                  const detailId = `topic-${entry.topic.id}`;

                  return (
                    <li key={entry.topic.id} className="border-b border-sand/15 last:border-b-0">
                      <button
                        type="button"
                        aria-expanded={open}
                        aria-controls={detailId}
                        onClick={() => setOpenId(open ? null : entry.topic.id)}
                        className={`grid w-full grid-cols-[minmax(0,1fr)_auto] items-center gap-x-4 gap-y-3 px-4 py-4 text-left transition-colors duration-300 hover:bg-cream/[0.04] sm:grid-cols-[minmax(0,1fr)_128px_84px_88px_16px] ${
                          open ? "bg-cream/[0.05]" : ""
                        }`}
                      >
                        <span className="min-w-0">
                          <span className="block truncate font-display text-[19px] leading-tight text-bone">
                            {entry.topic.name}
                          </span>
                          <span className="mt-1 block font-mono text-[8.5px] uppercase tracking-[0.22em] text-taupe">
                            {entry.topic.code} · {entry.topic.subject} ·{" "}
                            {entry.topic.sessions.length} sessions
                          </span>
                        </span>

                        <span className="hidden items-center gap-3 sm:flex">
                          <span className="w-full">
                            <Meter value={value ?? 0} target={entry.topic.target} />
                            <span className="mt-2 flex items-baseline gap-1.5 font-mono text-[10px] tracking-[0.12em] text-bone">
                              {score(value)}
                              <span className="text-[8.5px] uppercase tracking-[0.18em] text-taupe">
                                / {entry.topic.target}
                              </span>
                            </span>
                          </span>
                        </span>

                        <span className="hidden sm:block">
                          <Trend value={entry.move} />
                        </span>

                        <span className="hidden font-mono text-[10px] uppercase tracking-[0.16em] text-taupe sm:block">
                          {entry.last ? `${entry.last.days}d ago` : "—"}
                        </span>

                        <span className="flex items-center justify-end gap-3 sm:justify-start">
                          <span className="font-mono text-[15px] text-bone sm:hidden">
                            {score(value)}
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

                      {open ? <TopicDetail topic={entry.topic} view={view} id={detailId} /> : null}
                    </li>
                  );
                })}
              </ul>

              <div className="flex flex-wrap items-center justify-between gap-3 border-t border-sand/25 px-4 py-3">
                <button
                  type="button"
                  onClick={() => setLogging((current) => !current)}
                  aria-expanded={logging}
                  aria-controls="log-session"
                  className="flex items-center gap-2 font-mono text-[9px] uppercase tracking-[0.24em] text-cream transition-colors duration-300 hover:text-bone"
                >
                  <span aria-hidden="true" className="text-sm leading-none">
                    +
                  </span>
                  Log a session
                </button>

                <p className="font-mono text-[8.5px] uppercase tracking-[0.2em] text-taupe">
                  {activeView.note}
                </p>
              </div>

              {logging ? (
                <form
                  id="log-session"
                  onSubmit={submitLog}
                  className="border-t border-sand/20 bg-espresso/40 px-4 py-5"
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
                            {topic.name} · {topic.code}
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

            <div className="mt-10">
              <div className="flex flex-wrap items-baseline justify-between gap-3">
                <p className="font-mono text-[10px] uppercase tracking-[0.3em] text-sand">
                  By subject
                </p>
                <p className="font-mono text-[8.5px] uppercase tracking-[0.2em] text-taupe">
                  Weighted by session count
                </p>
              </div>

              <ul className="mt-4 border-t border-sand/25">
                {summaries.map((summary) => (
                  <li
                    key={summary.subject}
                    className="grid grid-cols-[minmax(0,1fr)_auto] items-center gap-4 border-b border-sand/15 py-3.5 sm:grid-cols-[150px_minmax(0,1fr)_auto]"
                  >
                    <span className="font-display text-lg leading-tight text-bone">
                      {summary.subject}
                    </span>

                    <span className="hidden sm:block">
                      <Meter value={summary.rating} target={75} />
                      <span className="mt-2 block font-mono text-[8.5px] uppercase tracking-[0.18em] text-taupe">
                        weakest: {summary.weakest.name}
                      </span>
                    </span>

                    <span className="font-mono text-[11px] tracking-[0.14em] text-bone">
                      {summary.rating}
                    </span>
                  </li>
                ))}
              </ul>
            </div>
          </div>

          <div className="min-w-0 lg:col-span-5">
            <div className="space-y-5 lg:sticky lg:top-[98px]">
              <Panel title="Work on next" note="Ranked by weakness, time since practice and weight">
                <ol className="mt-1 space-y-4">
                  {queue.map((entry, index) => (
                    <li key={entry.topic.id} className="grid grid-cols-[auto_1fr] gap-4">
                      <span className="font-mono text-[10px] tracking-[0.24em] text-cream">
                        {String(index + 1).padStart(2, "0")}
                      </span>
                      <span className="min-w-0">
                        <span className="flex flex-wrap items-baseline justify-between gap-2">
                          <span className="font-display text-lg leading-tight text-bone">
                            {entry.topic.name}
                          </span>
                          <span className="font-mono text-[10px] tracking-[0.16em] text-sand">
                            {score(entry.value)}
                          </span>
                        </span>
                        <span className="mt-1 block text-[12px] leading-relaxed text-taupe">
                          {band(entry.value ?? 0).label} ·{" "}
                          {entry.last ? `${entry.last.days} days since practice` : "no session yet"}{" "}
                          · weight {entry.topic.weight}
                        </span>
                        <span className="mt-2 flex flex-wrap gap-4 font-mono text-[8.5px] uppercase tracking-[0.2em]">
                          <a
                            href="#/interview"
                            className="text-cream underline-offset-4 transition-colors duration-300 hover:text-bone hover:underline"
                          >
                            Run a loop
                          </a>
                          <a
                            href="#/knowledge"
                            className="text-taupe underline-offset-4 transition-colors duration-300 hover:text-cream hover:underline"
                          >
                            Revisit sources
                          </a>
                        </span>
                      </span>
                    </li>
                  ))}
                </ol>
              </Panel>

              <Panel
                title="Due for review"
                note="Shorter intervals for weaker topics, longer for strong ones"
              >
                {due.length === 0 ? (
                  <p className="mt-2 text-[12.5px] leading-relaxed text-taupe">
                    Nothing is overdue. The weakest topic comes back in{" "}
                    {reviewInterval(weakest?.value ?? 50)} days.
                  </p>
                ) : (
                  <ul className="mt-1 divide-y divide-sand/15">
                    {due.map((entry) => (
                      <li
                        key={entry.topic.id}
                        className="flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1 py-3 first:pt-1"
                      >
                        <span className="text-[13px] leading-snug text-bone">
                          {entry.topic.name}
                        </span>
                        <span className="font-mono text-[9px] uppercase tracking-[0.18em] text-sand">
                          {entry.last?.days}d since · {reviewInterval(entry.value ?? 0)}d interval
                        </span>
                      </li>
                    ))}
                  </ul>
                )}
              </Panel>

              <Panel title="Patterns" note="What the numbers do not say out loud">
                <ul className="mt-2 space-y-4">
                  {widestGap ? (
                    <Pattern
                      label={`${widestGap.gap >= 0 ? "Talks it better than tests it" : "Knows it better than says it"}`}
                      body={`${widestGap.entry.topic.name} runs ${Math.round(
                        Math.abs(widestGap.gap),
                      )} points ${
                        widestGap.gap >= 0 ? "higher in interviews than on quizzes" : "higher on quizzes than in interviews"
                      }. ${
                        widestGap.gap >= 0
                          ? "The recall is the soft spot, not the explanation."
                          : "The knowledge is there; the delivery needs the practice."
                      }`}
                    />
                  ) : null}

                  {leastStable ? (
                    <Pattern
                      label="Least stable"
                      body={`${leastStable.topic.name} swings ${Math.round(
                        volatility(leastStable.topic),
                      )} points around its own average. Consistency here is worth more than one good session.`}
                    />
                  ) : null}

                  {neglected ? (
                    <Pattern
                      label="Neglected strength"
                      body={`${neglected.topic.name} is at ${Math.round(
                        neglected.value,
                      )} but untouched for ${neglected.last?.days} days. A short loop now keeps it from decaying.`}
                    />
                  ) : (
                    <Pattern
                      label="Everything fresh"
                      body="Every strong topic has been practised in the last month, so nothing is quietly decaying."
                    />
                  )}

                  {summaries.length > 1 ? (
                    <Pattern
                      label="Subject spread"
                      body={`${summaries[0]!.subject} is your strongest ground at ${summaries[0]!.rating}, ${summaries[summaries.length - 1]!.subject} the weakest at ${summaries[summaries.length - 1]!.rating}. The gap is ${summaries[0]!.rating - summaries[summaries.length - 1]!.rating} points.`}
                    />
                  ) : null}
                </ul>
              </Panel>
            </div>
          </div>
        </Shell>
      </main>
    </div>
  );
}

function Verdict({
  label,
  topic,
  value,
  note,
  index,
  tone,
}: {
  label: string;
  topic: Topic | undefined;
  value: number | null;
  note: string;
  index: string;
  tone: keyof typeof TONES;
}) {
  return (
    <div className="border border-sand/25 bg-cream/[0.03] p-4">
      <p className="flex items-center justify-between font-mono text-[8.5px] uppercase tracking-[0.24em] text-sand">
        {label}
        <span className="text-taupe">{index}</span>
      </p>

      <p className="mt-3 font-display text-[22px] leading-tight text-bone">
        {topic ? topic.name : "—"}
      </p>

      <p className={`mt-2 font-mono text-[26px] leading-none tracking-[-0.02em] ${TONES[tone]}`}>
        {score(value)}
        <span className="ml-2 font-mono text-[9px] uppercase tracking-[0.2em] text-taupe">
          {value !== null ? band(value).label : ""}
        </span>
      </p>

      <p className="mt-3 text-[11.5px] leading-relaxed text-taupe">{note}</p>
    </div>
  );
}

function Panel({
  title,
  note,
  children,
}: {
  title: string;
  note: string;
  children: ReactNode;
}) {
  return (
    <div className="border border-sand/25 bg-cream/[0.03] p-5">
      <p className="font-mono text-[9.5px] uppercase tracking-[0.3em] text-sand">{title}</p>
      <p className="mt-1.5 text-[11px] leading-relaxed text-taupe">{note}</p>
      {children}
    </div>
  );
}

function Pattern({ label, body }: { label: string; body: string }) {
  return (
    <li>
      <p className="font-mono text-[8.5px] uppercase tracking-[0.22em] text-cream">{label}</p>
      <p className="mt-1.5 text-[12.5px] leading-relaxed text-taupe">{body}</p>
    </li>
  );
}

function TopicDetail({ topic, view, id }: { topic: Topic; view: ScoringView; id: string }) {
  const value = rating(topic, view);
  const interview = sessionsOf(topic, "interview");
  const quiz = sessionsOf(topic, "quiz");
  const last = lastPractised(topic);
  const scores = topic.sessions.map((session) => session.score);
  const average = scores.length > 0 ? Math.round(scores.reduce((a, b) => a + b, 0) / scores.length) : 0;
  const gap = confidenceGap(topic);

  return (
    <div id={id} className="border-t border-sand/20 bg-espresso/40 px-4 py-5">
      <div className="grid gap-6 sm:grid-cols-2">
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
            <span className="flex items-center gap-1.5">
              <span aria-hidden="true" className="h-px w-3 border-t border-dashed border-sand" />{" "}
              target {topic.target}
            </span>
          </p>

          <dl className="mt-4 grid grid-cols-2 gap-x-4 gap-y-3 border-t border-sand/20 pt-4 sm:grid-cols-4">
            <Stat label="Average" value={scores.length > 0 ? String(average) : "—"} />
            <Stat label="Best" value={scores.length > 0 ? String(Math.max(...scores)) : "—"} />
            <Stat label="Interviews" value={String(interview.length)} />
            <Stat label="Quizzes" value={String(quiz.length)} />
          </dl>
        </div>

        <div className="flex flex-col">
          <p className="flex items-baseline justify-between font-mono text-[8.5px] uppercase tracking-[0.24em] text-sand">
            Rating · {band(value ?? 0).label}
            <span className="text-[18px] tracking-normal text-bone">{score(value)}</span>
          </p>

          <div className="mt-2">
            <Meter value={value ?? 0} target={topic.target} />
          </div>

          <p className="mt-2 font-mono text-[8.5px] uppercase tracking-[0.18em] text-taupe">
            Target {topic.target} · {topic.target - (value ?? 0) > 0
              ? `${topic.target - (value ?? 0)} points short`
              : "at or above target"}
          </p>

          <p className="mt-4 text-[12.5px] leading-relaxed text-taupe">{nextAction(topic, view)}</p>

          <p className="mt-3 font-mono text-[8.5px] uppercase tracking-[0.18em] text-taupe">
            {last ? `Last practised ${last.days} days ago (${last.kind})` : "No sessions logged"}
            {gap !== null
              ? ` · interview ${gap >= 0 ? "+" : ""}${Math.round(gap)} vs quiz`
              : ""}
          </p>

          <div className="mt-auto flex flex-wrap gap-4 pt-5 font-mono text-[9px] uppercase tracking-[0.22em]">
            <a
              href="#/interview"
              className="border border-sand/40 px-3 py-2 text-cream transition-colors duration-300 hover:border-cream/70 hover:bg-cream/10"
            >
              Run a loop →
            </a>
            <a
              href="#/knowledge"
              className="border border-sand/20 px-3 py-2 text-taupe transition-colors duration-300 hover:border-sand/50 hover:text-cream"
            >
              Read the sources
            </a>
          </div>
        </div>
      </div>
    </div>
  );
}

function Stat({ label, value }: { label: string; value: string }) {
  return (
    <div>
      <dt className="font-mono text-[8px] uppercase tracking-[0.2em] text-taupe">{label}</dt>
      <dd className="mt-1 font-mono text-[14px] tracking-[0.06em] text-bone">{value}</dd>
    </div>
  );
}
