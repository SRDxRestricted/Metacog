import { useState } from "react";
import {
  buildStudio,
  DEPTHS,
  sessionLine,
  topicsFor,
  type Depth,
  type Studio,
} from "../lib/assistant";
import { useWorkspaces } from "../lib/workspaces";
import { Nav } from "./Nav";
import { FIELD_CLASS, Reveal, SectionLabel, Shell } from "./primitives";

const RAIL = [
  {
    index: "01",
    title: "Explanations",
    body: "One passage, three depths, the citation kept.",
  },
  {
    index: "02",
    title: "Quizzes",
    body: "Three questions from the same page.",
  },
  {
    index: "03",
    title: "Flashcards",
    body: "Four cards, with the passage on the back.",
  },
  {
    index: "04",
    title: "Adaptation",
    body: "The missed card returns before anything new.",
  },
];

function Waiting() {
  return (
    <p className="mt-4 border-t border-sand/20 pt-4 text-[12.5px] leading-relaxed text-taupe">
      Waiting for a topic — choose a subject and a topic above, then generate.
    </p>
  );
}

export function AssistantPage() {
  const [workspaces] = useWorkspaces();
  const [subjectId, setSubjectId] = useState(workspaces[0]?.id ?? "");
  const [topic, setTopic] = useState("");
  const [studio, setStudio] = useState<Studio | null>(null);
  const [depth, setDepth] = useState<Depth>("plain");
  const [answers, setAnswers] = useState<Record<string, string>>({});
  const [flipped, setFlipped] = useState<Record<string, boolean>>({});

  const subject =
    workspaces.find((workspace) => workspace.id === subjectId) ?? workspaces[0];
  const topics = subject ? topicsFor(subject) : [];
  const explanation = studio
    ? (studio.explanation.find((item) => item.depth === depth) ??
      studio.explanation[0])
    : undefined;
  const answered = studio
    ? studio.quiz.filter((question) => answers[question.id]).length
    : 0;
  const correct = studio
    ? studio.quiz.filter(
        (question) => answers[question.id] === question.answer,
      ).length
    : 0;

  const reset = () => {
    setAnswers({});
    setFlipped({});
    setDepth("plain");
  };

  const pickSubject = (id: string) => {
    setSubjectId(id);
    setTopic("");
    setStudio(null);
    reset();
  };

  const pickTopic = (next: string) => {
    setTopic(next);
    setStudio(null);
    reset();
  };

  const generate = () => {
    if (!subject || !topic) {
      return;
    }

    setStudio(buildStudio(subject, topic));
    reset();
  };

  const choose = (questionId: string, optionId: string) => {
    setAnswers((current) =>
      current[questionId] ? current : { ...current, [questionId]: optionId },
    );
  };

  const flip = (cardId: string) => {
    setFlipped((current) => ({ ...current, [cardId]: !current[cardId] }));
  };

  const hint = !subject
    ? "No subjects yet. Add one in the knowledge hub first."
    : topics.length === 0
      ? "That subject has nothing uploaded, so it has no topics yet."
      : !topic
        ? "Choose a topic — the explanation, quiz, cards and order are all built from it."
        : studio
          ? `${studio.topic} · ${studio.citation.source}, page ${studio.citation.page}.`
          : "Ready when you are.";

  return (
    <div className="grain relative min-h-screen bg-ink text-bone">
      <Nav />

      <main id="main" className="pt-[74px]">
        <section className="relative border-b border-sand/25">
          <div aria-hidden="true" className="section-edge" />

          <Shell className="pb-12 pt-14 sm:pt-16">
            <Reveal>
              <SectionLabel index="03">AI learning assistant</SectionLabel>
            </Reveal>

            <div className="mt-8 grid gap-8 lg:grid-cols-12 lg:items-end">
              <div className="lg:col-span-8">
                <Reveal delay={0.06}>
                  <h1 className="max-w-[20ch] font-display text-[clamp(2.4rem,5.2vw,4.4rem)] leading-[1.02] tracking-[-0.01em]">
                    Choose a subject.{" "}
                    <span className="italic text-cream">Choose the topic.</span>
                  </h1>
                </Reveal>

                <Reveal delay={0.12}>
                  <p className="mt-6 max-w-[64ch] text-[15px] leading-[1.75] text-taupe">
                    The assistant takes the subjects and notes already in your
                    workspaces. Pick a subject, pick a topic inside it, and it
                    generates the explanation at three depths, a quiz from the same
                    passage, the cards you will miss, and the order they come
                    back in.
                  </p>
                </Reveal>
              </div>

              <div className="lg:col-span-4 lg:justify-self-end">
                <Reveal delay={0.18}>
                  <div className="flex flex-wrap items-center gap-x-8 gap-y-3 font-mono text-[10px] uppercase tracking-[0.24em] text-cream">
                    <span>from your workspaces</span>
                    <span>same passages</span>
                    <span>per topic</span>
                  </div>
                </Reveal>
              </div>
            </div>
          </Shell>
        </section>

        <Shell className="grid gap-10 py-12 lg:grid-cols-12 lg:gap-12 lg:py-14">
          <div className="lg:col-span-7">
            <div className="border border-sand/30 bg-espresso/50 p-5 sm:p-6">
              <div className="grid gap-5 sm:grid-cols-2">
                <label className="flex flex-col gap-2">
                  <span className="font-mono text-[9px] uppercase tracking-[0.24em] text-taupe">
                    Subject · from your workspaces
                  </span>
                  <select
                    value={subject ? subject.id : ""}
                    onChange={(event) => pickSubject(event.target.value)}
                    className={FIELD_CLASS}
                  >
                    {workspaces.map((workspace) => (
                      <option
                        key={workspace.id}
                        value={workspace.id}
                        className="bg-ink text-bone"
                      >
                        {workspace.code} · {workspace.title}
                      </option>
                    ))}
                  </select>
                </label>

                <div className="flex flex-col gap-2">
                  <span className="font-mono text-[9px] uppercase tracking-[0.24em] text-taupe">
                    Topic · inside {subject ? subject.code : "the subject"}
                  </span>

                  {topics.length > 0 ? (
                    <ul className="flex flex-wrap gap-2">
                      {topics.map((option) => {
                        const on = topic === option;

                        return (
                          <li key={option}>
                            <button
                              type="button"
                              aria-pressed={on}
                              onClick={() => pickTopic(option)}
                              className={`border px-3 py-2 text-left text-[12px] leading-snug transition-colors duration-300 ${
                                on
                                  ? "border-cream bg-cream text-ink"
                                  : "border-sand/30 text-taupe hover:border-sand/60 hover:text-cream"
                              }`}
                            >
                              {option}
                            </button>
                          </li>
                        );
                      })}
                    </ul>
                  ) : (
                    <p className="border border-dashed border-sand/30 px-3 py-3 text-[12px] leading-relaxed text-taupe">
                      Nothing is uploaded to this subject yet, so there are no
                      topics to generate from. Add a document in the knowledge
                      hub first.
                    </p>
                  )}
                </div>
              </div>

              <div className="mt-5 flex flex-wrap items-center gap-5 border-t border-sand/25 pt-5">
                <button
                  type="button"
                  onClick={generate}
                  disabled={!subject || !topic}
                  className="group inline-flex items-center gap-3 bg-cream px-5 py-3.5 font-mono text-[10px] uppercase tracking-[0.26em] text-ink transition-colors duration-300 hover:bg-linen disabled:cursor-not-allowed disabled:bg-cream/35"
                >
                  {studio ? "Generate again" : "Generate all four"}
                  <span
                    aria-hidden="true"
                    className="transition-transform duration-500 group-hover:translate-x-1"
                  >
                    →
                  </span>
                </button>

                <p className="max-w-[42ch] text-[12px] leading-relaxed text-taupe">
                  {hint}
                </p>
              </div>
            </div>

            <section className="mt-10" aria-labelledby="explanations">
              <div className="flex flex-wrap items-baseline justify-between gap-4">
                <h2
                  id="explanations"
                  className="flex items-baseline gap-4 font-display text-2xl leading-tight text-bone"
                >
                  <span className="font-mono text-[10px] tracking-[0.28em] text-cream">
                    01
                  </span>
                  Explanations
                </h2>

                <div
                  role="tablist"
                  aria-label="Explanation depth"
                  className="flex flex-wrap gap-2"
                >
                  {DEPTHS.map((item) => (
                    <button
                      key={item.id}
                      type="button"
                      role="tab"
                      aria-selected={depth === item.id}
                      onClick={() => setDepth(item.id)}
                      disabled={!studio}
                      className={`border px-3 py-2 font-mono text-[9px] uppercase tracking-[0.24em] transition-colors duration-300 ${
                        depth === item.id
                          ? "border-cream bg-cream text-ink"
                          : "border-sand/35 text-taupe hover:border-cream/60 hover:text-cream"
                      } disabled:cursor-not-allowed`}
                    >
                      {item.label}
                    </button>
                  ))}
                </div>
              </div>

              {explanation ? (
                <div className="mt-4 border-t border-sand/25 pt-5">
                  <p className="max-w-[56ch] text-[14px] leading-[1.75] text-bone/90">
                    {explanation.body}
                  </p>

                  <p className="mt-4 font-mono text-[11px] leading-relaxed text-cream/85">
                    [Source: {explanation.citation.source}, Page:{" "}
                    {explanation.citation.page}]
                  </p>

                  <p className="mt-4 text-[12px] leading-relaxed text-taupe">
                    The depth stays on the same passage. Ask for the deeper
                    version and it goes one level down, not to a new source.
                  </p>
                </div>
              ) : (
                <Waiting />
              )}
            </section>

            <section className="mt-10" aria-labelledby="quizzes">
              <h2
                id="quizzes"
                className="flex items-baseline gap-4 font-display text-2xl leading-tight text-bone"
              >
                <span className="font-mono text-[10px] tracking-[0.28em] text-cream">
                  02
                </span>
                Quizzes
              </h2>

              {studio ? (
                <ol className="mt-4 border-t border-sand/25">
                  {studio.quiz.map((question, index) => {
                    const picked = answers[question.id];

                    return (
                      <li
                        key={question.id}
                        className="border-b border-sand/20 py-6"
                      >
                        <p className="font-mono text-[9px] uppercase tracking-[0.26em] text-taupe">
                          Question {index + 1} of {studio.quiz.length}
                        </p>

                        <p className="mt-2.5 max-w-[54ch] font-display text-xl leading-snug text-bone">
                          {question.prompt}
                        </p>

                        <ul className="mt-4 space-y-2">
                          {question.options.map((option) => {
                            const state = !picked
                              ? "idle"
                              : option.id === question.answer
                                ? "answer"
                                : option.id === picked
                                  ? "wrong"
                                  : "dead";

                            return (
                              <li key={option.id}>
                                <button
                                  type="button"
                                  aria-pressed={picked === option.id}
                                  onClick={() => choose(question.id, option.id)}
                                  disabled={Boolean(picked)}
                                  className={`flex w-full items-start gap-3 border px-4 py-3 text-left text-[12.5px] leading-relaxed transition-colors duration-300 ${
                                    state === "answer"
                                      ? "border-cream/60 bg-cream/[0.07] text-bone"
                                      : state === "wrong"
                                        ? "border-sand/40 text-taupe"
                                        : state === "dead"
                                          ? "border-sand/15 text-slate"
                                          : "border-sand/25 text-taupe hover:border-sand/60 hover:text-cream"
                                  } disabled:cursor-default`}
                                >
                                  <span
                                    aria-hidden="true"
                                    className={`font-mono text-[10px] ${
                                      state === "answer"
                                        ? "text-cream"
                                        : "text-slate"
                                    }`}
                                  >
                                    {state === "answer"
                                      ? "✓"
                                      : state === "wrong"
                                        ? "×"
                                        : "—"}
                                  </span>
                                  {option.text}
                                </button>
                              </li>
                            );
                          })}
                        </ul>

                        {picked ? (
                          <p className="mt-4 max-w-[56ch] border-l border-sand/40 pl-4 text-[12.5px] leading-relaxed text-taupe">
                            <span className="text-cream">
                              {picked === question.answer
                                ? "Right. "
                                : "Not this one. "}
                            </span>
                            {question.note}{" "}
                            <span className="font-mono text-[11px] text-cream/85">
                              [Source: {question.citation.source}, Page:{" "}
                              {question.citation.page}]
                            </span>
                          </p>
                        ) : null}
                      </li>
                    );
                  })}
                </ol>
              ) : (
                <Waiting />
              )}
            </section>

            <section className="mt-10" aria-labelledby="flashcards">
              <h2
                id="flashcards"
                className="flex items-baseline gap-4 font-display text-2xl leading-tight text-bone"
              >
                <span className="font-mono text-[10px] tracking-[0.28em] text-cream">
                  03
                </span>
                Flashcards
              </h2>

              {studio ? (
                <ul className="mt-4 grid gap-3 border-t border-sand/25 pt-5 sm:grid-cols-2">
                  {studio.cards.map((card) => {
                    const back = flipped[card.id];

                    return (
                      <li key={card.id}>
                        <button
                          type="button"
                          aria-pressed={Boolean(back)}
                          onClick={() => flip(card.id)}
                          className="flex h-full w-full flex-col items-start gap-3 border border-sand/25 bg-cream/[0.02] p-5 text-left transition-colors duration-300 hover:border-sand/50 hover:bg-cream/[0.05]"
                        >
                          <span className="font-mono text-[9px] uppercase tracking-[0.26em] text-sand">
                            {back ? "Back" : "Front"}
                          </span>

                          <span className="font-display text-lg leading-snug text-bone">
                            {back ? card.back : card.front}
                          </span>

                          <span className="mt-auto font-mono text-[10px] leading-relaxed text-taupe">
                            {back
                              ? `[Source: ${card.citation.source}, Page: ${card.citation.page}]`
                              : "Tap to turn it over"}
                          </span>
                        </button>
                      </li>
                    );
                  })}
                </ul>
              ) : (
                <Waiting />
              )}
            </section>

            <section className="mt-10" aria-labelledby="adaptation">
              <h2
                id="adaptation"
                className="flex items-baseline gap-4 font-display text-2xl leading-tight text-bone"
              >
                <span className="font-mono text-[10px] tracking-[0.28em] text-cream">
                  04
                </span>
                Adaptation
              </h2>

              {studio ? (
                <>
                  <dl className="mt-4 border-t border-sand/25">
                    {studio.adaptation.map((row) => (
                      <div
                        key={row.label}
                        className="grid gap-2 border-b border-sand/20 py-5 sm:grid-cols-12 sm:gap-5"
                      >
                        <dt className="font-mono text-[9px] uppercase tracking-[0.26em] text-sand sm:col-span-4">
                          {row.label}
                        </dt>
                        <dd className="sm:col-span-8">
                          <span className="block font-display text-xl leading-tight text-bone">
                            {row.value}
                          </span>
                          <span className="mt-1.5 block max-w-[52ch] text-[12.5px] leading-relaxed text-taupe">
                            {row.note}
                          </span>
                        </dd>
                      </div>
                    ))}
                  </dl>

                  <p
                    aria-live="polite"
                    className="mt-5 text-[12.5px] leading-relaxed text-cream/85"
                  >
                    {sessionLine(answered, correct)}
                  </p>
                </>
              ) : (
                <Waiting />
              )}
            </section>
          </div>

          <div className="lg:col-span-5">
            <div className="lg:sticky lg:top-[98px]">
              <Reveal delay={0.1}>
                <div className="border border-sand/25 bg-cream/[0.03] p-6 sm:p-7">
                  <p className="font-mono text-[10px] uppercase tracking-[0.3em] text-sand">
                    Generated from one topic
                  </p>

                  <ul className="mt-5 space-y-5">
                    {RAIL.map((entry) => (
                      <li
                        key={entry.index}
                        className="grid grid-cols-[auto_1fr] gap-4"
                      >
                        <span className="font-mono text-[10px] tracking-[0.26em] text-cream">
                          {entry.index}
                        </span>
                        <span>
                          <span className="block font-display text-xl leading-tight text-bone">
                            {entry.title}
                          </span>
                          <span className="mt-1.5 block text-[12.5px] leading-relaxed text-taupe">
                            {entry.body}
                          </span>
                        </span>
                      </li>
                    ))}
                  </ul>

                  <figure className="mt-6 border-t border-sand/20 pt-5">
                    <figcaption className="font-mono text-[9px] uppercase tracking-[0.3em] text-sand">
                      {studio
                        ? `Generated · ${studio.topic}`
                        : "Waiting for a topic"}
                    </figcaption>
                    <p className="mt-3 font-mono text-[11px] leading-relaxed text-cream/85">
                      {studio
                        ? `[Source: ${studio.citation.source}, Page: ${studio.citation.page}]`
                        : "[Source: —]"}
                    </p>
                  </figure>

                  <p className="mt-6 border-t border-sand/20 pt-5 text-[12.5px] leading-relaxed text-taupe">
                    Every mode reads the topic you chose and the passage behind
                    it. Nothing is fetched from the internet, and nothing leaves
                    this device.
                  </p>
                </div>
              </Reveal>
            </div>
          </div>
        </Shell>

        <Shell className="pb-20">
          <div className="grid gap-8 border-t border-sand/25 pt-10 lg:grid-cols-12 lg:gap-12">
            <Reveal className="lg:col-span-5">
              <p className="max-w-[34ch] font-display text-2xl leading-tight text-bone sm:text-3xl">
                You answer, you miss, and the material comes back — that is the
                whole method.
              </p>
            </Reveal>

            <Reveal delay={0.08} className="lg:col-span-6 lg:col-start-7">
              <p className="max-w-[58ch] text-sm leading-relaxed text-taupe">
                Every explanation, question and card on this page is generated from
                the topic you choose, and each one points back to a page in that
                subject. Change the topic and all four are rebuilt from it.
              </p>

              <a
                href="#/knowledge"
                className="mt-6 inline-flex items-center gap-3 font-mono text-[10px] uppercase tracking-[0.26em] text-cream transition-colors duration-300 hover:text-bone"
              >
                Open knowledge hub
                <span aria-hidden="true">→</span>
              </a>
            </Reveal>
          </div>
        </Shell>
      </main>
    </div>
  );
}
