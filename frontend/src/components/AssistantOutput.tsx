import { useEffect, useRef, useState } from "react";
import { saveCards } from "../lib/cards";
import { DEPTHS, MODES, type Depth, type ModeId, type Studio } from "../lib/assistant";
import { Reveal, Shell } from "./primitives";

type Props = {
  mode: ModeId;
  studio: Studio;
  remote: boolean;
  loading: boolean;
  onClose: () => void;
  /** Called once, when the last quiz question is answered. */
  onQuizScore?: (
    correct: number,
    answered: number,
    details: { question: string; correct: boolean }[],
  ) => void;
};

function Loading({ entry, topic }: { entry: string; topic: string }) {
  return (
    <div
      aria-live="polite"
      className="mt-2 flex items-center gap-4 border border-sand/25 bg-cream/[0.03] px-6 py-12"
    >
      <span aria-hidden="true" className="h-2 w-2 animate-pulse bg-cream" />
      <p className="font-mono text-[10px] uppercase tracking-[0.26em] text-cream">
        Generating {entry.toLowerCase()} · {topic}
      </p>
    </div>
  );
}

function Explanations({ studio }: { studio: Studio }) {
  const [depth, setDepth] = useState<Depth>("plain");
  const current =
    studio.explanation.find((item) => item.depth === depth) ??
    studio.explanation[0];

  return (
    <section aria-labelledby="explanation-depth">
      <div className="flex flex-wrap items-baseline justify-between gap-4">
        <h2
          id="explanation-depth"
          className="font-display text-2xl leading-tight text-bone"
        >
          One passage, three depths
        </h2>

        <div role="tablist" aria-label="Explanation depth" className="flex flex-wrap gap-2">
          {DEPTHS.map((item) => (
            <button
              key={item.id}
              type="button"
              role="tab"
              aria-selected={depth === item.id}
              onClick={() => setDepth(item.id)}
              className={`border px-3 py-2 font-mono text-[9px] uppercase tracking-[0.24em] transition-colors duration-300 ${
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

      {current ? (
        <div className="mt-5 border-t border-sand/25 pt-6">
          <p className="max-w-[62ch] text-[15px] leading-[1.8] text-bone/90">
            {current.body}
          </p>

          <p className="mt-5 font-mono text-[11px] leading-relaxed text-cream/85">
            [Source: {current.citation.source}, Page: {current.citation.page}]
          </p>

          <p className="mt-5 max-w-[56ch] text-[12.5px] leading-relaxed text-taupe">
            The depth stays on the same passage. Ask for the deeper version and
            it goes one level down, not to a new source.
          </p>
        </div>
      ) : null}
    </section>
  );
}

function Quiz({
  studio,
  onScore,
}: {
  studio: Studio;
  onScore?: (
    correct: number,
    answered: number,
    details: { question: string; correct: boolean }[],
  ) => void;
}) {
  const [answers, setAnswers] = useState<Record<string, string>>({});
  const answered = studio.quiz.filter((question) => answers[question.id]).length;
  const correct = studio.quiz.filter(
    (question) => answers[question.id] === question.answer,
  ).length;

  // The score is recorded once the whole quiz is answered, and only once per
  // set of questions, so going back over a question cannot double-count it.
  const reported = useRef<string | null>(null);

  useEffect(() => {
    if (answered === 0 || answered < studio.quiz.length) {
      return;
    }

    const fingerprint = `${studio.subject.id}:${studio.topic}:${answered}:${correct}`;

    if (reported.current === fingerprint) {
      return;
    }

    reported.current = fingerprint;
    const details = studio.quiz.map((question) => ({
      question: question.prompt,
      correct: answers[question.id] === question.answer,
    }));
    onScore?.(correct, answered, details);
  }, [answered, correct, onScore, studio]);

  return (
    <section aria-labelledby="quiz-heading">
      <div className="flex flex-wrap items-baseline justify-between gap-4">
        <h2 id="quiz-heading" className="font-display text-2xl leading-tight text-bone">
          {studio.quiz.length} questions from the same page
        </h2>
        <p aria-live="polite" className="font-mono text-[10px] uppercase tracking-[0.24em] text-taupe">
          {answered > 0 ? `${correct} of ${answered} right` : "Pick one per question"}
        </p>
      </div>

      <ol className="mt-5 border-t border-sand/25">
        {studio.quiz.map((question, index) => {
          const picked = answers[question.id];

          return (
            <li key={question.id} className="border-b border-sand/20 py-7">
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
                        onClick={() =>
                          setAnswers((current) =>
                            current[question.id]
                              ? current
                              : { ...current, [question.id]: option.id },
                          )
                        }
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
                            state === "answer" ? "text-cream" : "text-slate"
                          }`}
                        >
                          {state === "answer" ? "✓" : state === "wrong" ? "×" : "—"}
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
                    {picked === question.answer ? "Right. " : "Not this one. "}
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
    </section>
  );
}

function Cards({ studio }: { studio: Studio }) {
  const [flipped, setFlipped] = useState<Record<string, boolean>>({});
  const [saved, setSaved] = useState(false);

  function handleSave() {
    saveCards(
      studio.cards.map((card) => ({
        front: card.front,
        back: card.back,
        source: card.citation.source,
        page: card.citation.page,
      })),
    );
    setSaved(true);
  }

  return (
    <section aria-labelledby="cards-heading">
      <h2 id="cards-heading" className="font-display text-2xl leading-tight text-bone">
        {studio.cards.length} cards, passage on the back
      </h2>

      <ul className="mt-5 grid gap-3 border-t border-sand/25 pt-6 sm:grid-cols-2">
        {studio.cards.map((card) => {
          const back = flipped[card.id];

          return (
            <li key={card.id}>
              <button
                type="button"
                aria-pressed={Boolean(back)}
                onClick={() =>
                  setFlipped((current) => ({ ...current, [card.id]: !current[card.id] }))
                }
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

      <div className="mt-6 flex items-center gap-4">
        <button
          type="button"
          onClick={handleSave}
          className="inline-flex items-center gap-3 bg-cream px-5 py-3 font-mono text-[10px] uppercase tracking-[0.24em] text-ink transition-colors duration-300 hover:bg-linen"
        >
          Save for review
          <span aria-hidden="true">→</span>
        </button>
        {saved ? (
          <span className="font-mono text-[9px] uppercase tracking-[0.22em] text-taupe">
            Saved · open Review to practise
          </span>
        ) : null}
      </div>
    </section>
  );
}

function Adaptation({ studio }: { studio: Studio }) {
  return (
    <section aria-labelledby="adaptation-heading">
      <h2
        id="adaptation-heading"
        className="font-display text-2xl leading-tight text-bone"
      >
        A suggested study order
      </h2>

      <dl className="mt-5 border-t border-sand/25">
        {studio.adaptation.map((row) => (
          <div
            key={row.label}
            className="grid gap-2 border-b border-sand/20 py-6 sm:grid-cols-12 sm:gap-5"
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

      <p className="mt-6 max-w-[58ch] text-[12.5px] leading-relaxed text-taupe">
        These are suggestions drawn from the passage, not a measured schedule.
        Nothing is scored, and the order belongs to {studio.topic}.
      </p>
    </section>
  );
}

export function AssistantOutput({
  mode,
  studio,
  remote,
  loading,
  onClose,
  onQuizScore,
}: Props) {
  const entry = MODES.find((item) => item.id === mode) ?? MODES[0]!;
  const closeButton = useRef<HTMLButtonElement>(null);
  const close = useRef(onClose);
  close.current = onClose;

  useEffect(() => {
    const previous = document.body.style.overflow;
    document.body.style.overflow = "hidden";

    const onKey = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        close.current();
      }
    };

    window.addEventListener("keydown", onKey);
    closeButton.current?.focus();

    return () => {
      document.body.style.overflow = previous;
      window.removeEventListener("keydown", onKey);
    };
  }, []);

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label={`${entry.title} for ${studio.topic}`}
      className="fixed inset-0 z-50 overflow-y-auto bg-ink"
    >
      <header className="sticky top-0 z-10 border-b border-sand/25 bg-ink/95 backdrop-blur">
        <Shell className="flex items-center justify-between gap-6 py-4">
          <div className="min-w-0">
            <p className="font-mono text-[9px] uppercase tracking-[0.3em] text-sand">
              <span className="text-cream">{entry.index}</span> · {entry.title}
            </p>
            <p className="mt-1 truncate font-display text-xl leading-tight text-bone">
              {studio.topic}
            </p>
          </div>

          <button
            ref={closeButton}
            type="button"
            onClick={onClose}
            className="inline-flex shrink-0 items-center gap-3 border border-sand/40 px-4 py-2.5 font-mono text-[10px] uppercase tracking-[0.26em] text-bone transition-colors duration-300 hover:border-cream/70 hover:bg-cream/10"
          >
            Close
            <span aria-hidden="true" className="text-cream">
              ✕
            </span>
          </button>
        </Shell>
      </header>

      <Shell className="pb-24 pt-10 sm:pt-12">
        <div className="max-w-[76ch]">
          <Reveal>
            <p className="font-mono text-[10px] uppercase tracking-[0.3em] text-sand">
              {studio.subject.code} · {studio.subject.title}
            </p>
          </Reveal>

          {loading ? (
            <Loading entry={entry.title} topic={studio.topic} />
          ) : mode === "explanation" ? (
            <div className="mt-8">
              <Explanations studio={studio} />
            </div>
          ) : mode === "quiz" ? (
            <div className="mt-8">
              <Quiz studio={studio} onScore={onQuizScore} />
            </div>
          ) : mode === "cards" ? (
            <div className="mt-8">
              <Cards studio={studio} />
            </div>
          ) : (
            <div className="mt-8">
              <Adaptation studio={studio} />
            </div>
          )}

          <div className="mt-10 flex flex-wrap items-center justify-between gap-5 border-t border-sand/25 pt-6">
            <p className="max-w-[52ch] text-[12px] leading-relaxed text-taupe">
              {remote
                ? `Written from ${studio.subject.source}, page ${studio.citation.page}.`
                : `Drafted on this device from ${studio.subject.source} — the model could not be reached, so this is the offline version.`}
            </p>

            <button
              type="button"
              onClick={onClose}
              className="inline-flex items-center gap-3 font-mono text-[10px] uppercase tracking-[0.26em] text-cream transition-colors duration-300 hover:text-bone"
            >
              Back to the assistant
              <span aria-hidden="true">→</span>
            </button>
          </div>
        </div>
      </Shell>
    </div>
  );
}
