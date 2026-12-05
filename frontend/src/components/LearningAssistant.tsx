import { useState } from "react";
import {
  buildStudio,
  DEPTHS,
  topicsFor,
  type Depth,
  type Studio,
} from "../lib/assistant";
import { useWorkspaces } from "../lib/workspaces";
import { FIELD_CLASS, ParallaxPhoto, Reveal, SectionLabel, Shell } from "./primitives";

export function LearningAssistant() {
  const [workspaces] = useWorkspaces();
  const [subjectId, setSubjectId] = useState(workspaces[0]?.id ?? "");
  const [topic, setTopic] = useState("");
  const [studio, setStudio] = useState<Studio | null>(null);
  const [depth, setDepth] = useState<Depth>("plain");
  const [answer, setAnswer] = useState<string | null>(null);
  const [flipped, setFlipped] = useState<Record<string, boolean>>({});

  const subject =
    workspaces.find((workspace) => workspace.id === subjectId) ?? workspaces[0];
  const topics = subject ? topicsFor(subject) : [];
  const explanation = studio
    ? (studio.explanation.find((item) => item.depth === depth) ??
      studio.explanation[0])
    : undefined;
  const question = studio?.quiz[0];
  const cards = studio ? studio.cards.slice(0, 2) : [];
  const returns = studio?.adaptation.find((row) => row.label === "Returns first");

  const pickSubject = (id: string) => {
    setSubjectId(id);
    setTopic("");
    setStudio(null);
    setAnswer(null);
    setFlipped({});
    setDepth("plain");
  };

  const pickTopic = (next: string) => {
    setTopic(next);
    setStudio(null);
    setAnswer(null);
    setFlipped({});
    setDepth("plain");
  };

  const generate = () => {
    if (!subject || !topic) {
      return;
    }

    setStudio(buildStudio(subject, topic));
    setAnswer(null);
    setFlipped({});
    setDepth("plain");
  };

  const flip = (cardId: string) => {
    setFlipped((current) => ({ ...current, [cardId]: !current[cardId] }));
  };

  const hint = !subject
    ? "No subjects yet — add one in the knowledge hub."
    : topics.length === 0
      ? "That subject has nothing uploaded yet, so there is no topic to read."
      : !topic
        ? "Pick a topic and all four are built from it."
        : studio
          ? `Generated from ${studio.citation.source}, page ${studio.citation.page}.`
          : "Ready when you are.";

  return (
    <section
      id="assistant"
      aria-labelledby="assistant-title"
      className="relative bg-espresso py-24 sm:py-32 lg:py-40"
    >
      <div aria-hidden="true" className="section-edge" />

      <Shell>
        <div className="grid gap-14 lg:grid-cols-12 lg:gap-12">
          <div className="lg:col-span-6">
            <Reveal>
              <SectionLabel index="03">AI learning assistant</SectionLabel>
            </Reveal>

            <Reveal delay={0.06}>
              <h2
                id="assistant-title"
                className="mt-8 max-w-[18ch] font-display text-[clamp(2.1rem,4.6vw,3.9rem)] leading-[1.03] tracking-[-0.01em]"
              >
                A tutor that has read{" "}
                <span className="italic text-cream">what you have read.</span>
              </h2>
            </Reveal>

            <Reveal delay={0.12}>
              <p className="mt-7 max-w-[54ch] text-[15px] leading-[1.75] text-taupe">
                Take a subject and a topic out of your workspaces and Metacog
                builds the explanation, the quiz, the cards and the order they
                come back in from that topic alone — not from the open internet.
              </p>
            </Reveal>

            <Reveal delay={0.18}>
              <p className="mt-9 max-w-[32ch] border-l border-sand/60 pl-6 font-display text-xl italic leading-snug text-cream sm:text-2xl">
                You answer, you miss, and the material comes back — that is the
                whole method.
              </p>
            </Reveal>
          </div>

          <div className="lg:col-span-5 lg:col-start-8">
            <Reveal delay={0.08}>
              <ParallaxPhoto
                src="/images/assistant-seminar.jpg"
                alt="A speaker presenting to a seated room of people taking notes on laptops"
                className="aspect-[4/5] w-full"
              />
            </Reveal>
          </div>
        </div>

        <div className="mt-14 border-t border-sand/25 pt-10">
          <div className="grid gap-5 lg:grid-cols-12 lg:items-start">
            <label className="flex flex-col gap-2 lg:col-span-4">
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

            <div className="flex flex-col gap-2 lg:col-span-5">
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
                  Nothing is uploaded to this subject yet, so there are no topics
                  to generate from. Add a document in the knowledge hub first.
                </p>
              )}
            </div>

            <div className="flex flex-col items-start gap-3 lg:col-span-3">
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

              <p className="max-w-[34ch] text-[12px] leading-relaxed text-taupe">
                {hint}
              </p>
            </div>
          </div>

          {studio && explanation ? (
            <div className="mt-10 grid gap-x-10 gap-y-9 border-t border-sand/25 pt-8 lg:grid-cols-2">
              <div className="flex flex-wrap items-baseline justify-between gap-3 lg:col-span-2">
                <p className="font-mono text-[9px] uppercase tracking-[0.3em] text-sand">
                  Generated · {studio.topic}
                </p>
                <p className="font-mono text-[11px] leading-relaxed text-cream/85">
                  [Source: {studio.citation.source}, Page:{" "}
                  {studio.citation.page}]
                </p>
              </div>

              <div>
                <div className="flex flex-wrap items-baseline justify-between gap-3">
                  <h3 className="flex items-baseline gap-3 font-display text-xl leading-tight text-bone">
                    <span className="font-mono text-[9px] tracking-[0.26em] text-cream">
                      01
                    </span>
                    Explanations
                  </h3>

                  <div
                    role="tablist"
                    aria-label="Explanation depth"
                    className="flex flex-wrap gap-1.5"
                  >
                    {DEPTHS.map((item) => (
                      <button
                        key={item.id}
                        type="button"
                        role="tab"
                        aria-selected={depth === item.id}
                        onClick={() => setDepth(item.id)}
                        className={`border px-2.5 py-1.5 font-mono text-[8.5px] uppercase tracking-[0.2em] transition-colors duration-300 ${
                          depth === item.id
                            ? "border-cream bg-cream text-ink"
                            : "border-sand/35 text-taupe hover:border-cream/60 hover:text-cream"
                        }`}
                      >
                        {item.label}
                      </button>
                    ))}
                  </div>
                </div>

                <p className="mt-3 text-[13px] leading-relaxed text-bone/90">
                  {explanation.body}
                </p>

                <p className="mt-2 font-mono text-[10px] leading-relaxed text-cream/85">
                  [Source: {explanation.citation.source}, Page:{" "}
                  {explanation.citation.page}]
                </p>
              </div>

              {question ? (
                <div>
                  <h3 className="flex items-baseline gap-3 font-display text-xl leading-tight text-bone">
                    <span className="font-mono text-[9px] tracking-[0.26em] text-cream">
                      02
                    </span>
                    Quizzes
                  </h3>

                  <p className="mt-3 max-w-[52ch] text-[13px] leading-relaxed text-bone/90">
                    {question.prompt}
                  </p>

                  <ul className="mt-3 space-y-2">
                    {question.options.map((option) => {
                      const picked = answer === option.id;
                      const state = !answer
                        ? "idle"
                        : option.id === question.answer
                          ? "answer"
                          : picked
                            ? "wrong"
                            : "dead";

                      return (
                        <li key={option.id}>
                          <button
                            type="button"
                            aria-pressed={picked}
                            onClick={() => setAnswer((current) => current ?? option.id)}
                            disabled={Boolean(answer)}
                            className={`flex w-full items-start gap-2.5 border px-3 py-2.5 text-left text-[12px] leading-relaxed transition-colors duration-300 ${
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
                              className="font-mono text-[9px] text-slate"
                            >
                              —
                            </span>
                            {option.text}
                          </button>
                        </li>
                      );
                    })}
                  </ul>

                  {answer ? (
                    <p className="mt-3 border-l border-sand/40 pl-3 text-[12px] leading-relaxed text-taupe">
                      <span className="text-cream">
                        {answer === question.answer
                          ? "Right. "
                          : "Not this one. "}
                      </span>
                      {question.note}
                    </p>
                  ) : null}
                </div>
              ) : null}

              <div>
                <h3 className="flex items-baseline gap-3 font-display text-xl leading-tight text-bone">
                  <span className="font-mono text-[9px] tracking-[0.26em] text-cream">
                    03
                  </span>
                  Flashcards
                </h3>

                <ul className="mt-3 grid gap-2 sm:grid-cols-2 lg:grid-cols-1 xl:grid-cols-2">
                  {cards.map((card) => {
                    const back = flipped[card.id];

                    return (
                      <li key={card.id}>
                        <button
                          type="button"
                          aria-pressed={Boolean(back)}
                          onClick={() => flip(card.id)}
                          className="flex h-full w-full flex-col items-start gap-2 border border-sand/25 bg-cream/[0.02] p-4 text-left transition-colors duration-300 hover:border-sand/50 hover:bg-cream/[0.05]"
                        >
                          <span className="font-mono text-[8.5px] uppercase tracking-[0.24em] text-sand">
                            {back ? "Back" : "Front"}
                          </span>
                          <span className="font-display text-base leading-snug text-bone">
                            {back ? card.back : card.front}
                          </span>
                        </button>
                      </li>
                    );
                  })}
                </ul>
              </div>

              <div>
                <h3 className="flex items-baseline gap-3 font-display text-xl leading-tight text-bone">
                  <span className="font-mono text-[9px] tracking-[0.26em] text-cream">
                    04
                  </span>
                  Adaptation
                </h3>

                {returns ? (
                  <div className="mt-3 border-l border-sand/40 pl-4">
                    <p className="font-mono text-[9px] uppercase tracking-[0.24em] text-sand">
                      {returns.label}
                    </p>
                    <p className="mt-1.5 font-display text-lg leading-tight text-bone">
                      {returns.value}
                    </p>
                    <p className="mt-1.5 max-w-[44ch] text-[12px] leading-relaxed text-taupe">
                      {returns.note}
                    </p>
                  </div>
                ) : null}
              </div>

              <div className="lg:col-span-2">
                <a
                  href="#/assistant"
                  className="group inline-flex items-center gap-3 font-mono text-[10px] uppercase tracking-[0.26em] text-cream transition-colors duration-300 hover:text-bone"
                >
                  Work through all of them
                  <span
                    aria-hidden="true"
                    className="transition-transform duration-500 group-hover:translate-x-1"
                  >
                    →
                  </span>
                </a>
              </div>
            </div>
          ) : null}
        </div>
      </Shell>
    </section>
  );
}
