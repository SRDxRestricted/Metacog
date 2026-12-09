import { useState } from "react";
import { Nav } from "./Nav";
import { Reveal, SectionLabel, Shell } from "./primitives";
import {
  dueCards,
  reviewCard,
  useSavedCards,
} from "../lib/cards";

export function ReviewPage() {
  const [cards, setCards] = useSavedCards();
  const [index, setIndex] = useState(0);
  const [flipped, setFlipped] = useState(false);

  const due = dueCards(cards);
  const current = due[index] ?? null;
  const retiredCount = cards.filter((card) => card.retired).length;

  function answer(knew: boolean) {
    if (!current) {
      return;
    }

    setCards((currentCards) =>
      currentCards.map((card) =>
        card.id === current.id ? reviewCard(card, knew) : card,
      ),
    );
    setFlipped(false);
    setIndex(0);
  }

  return (
    <div className="grain relative min-h-screen bg-ink text-bone">
      <Nav />

      <main id="main" className="pt-[74px]">
        <section className="relative border-b border-sand/25">
          <div aria-hidden="true" className="section-edge" />

          <Shell className="pb-10 pt-14 sm:pt-16">
            <Reveal>
              <SectionLabel index="06">Card review</SectionLabel>
            </Reveal>

            <Reveal delay={0.06}>
              <h1 className="mt-8 max-w-[22ch] font-display text-[clamp(2.2rem,4.8vw,4rem)] leading-[1.04] tracking-[-0.01em]">
                Review what you <span className="italic text-cream">missed.</span>
              </h1>
            </Reveal>

            <Reveal delay={0.12}>
              <p className="mt-6 max-w-[62ch] text-[15px] leading-[1.75] text-taupe">
                {due.length} due · {retiredCount} retired · {cards.length} saved.
                Missed cards come back first. Two correct answers in a row retire
                a card.
              </p>
            </Reveal>
          </Shell>
        </section>

        <Shell className="py-14">
          {current ? (
            <div className="mx-auto max-w-[48ch]">
              <p className="font-mono text-[9px] uppercase tracking-[0.26em] text-sand">
                {current.source} · page {current.page}
              </p>

              <button
                type="button"
                onClick={() => setFlipped((value) => !value)}
                className="mt-4 block w-full border border-sand/25 bg-cream/[0.03] p-8 text-left transition-colors duration-300 hover:border-cream/50"
              >
                <span className="block font-display text-xl leading-snug text-bone">
                  {flipped ? current.back : current.front}
                </span>
                <span className="mt-4 block font-mono text-[9px] uppercase tracking-[0.22em] text-taupe">
                  {flipped ? "Back · tap to flip" : "Front · tap to reveal"}
                </span>
              </button>

              <div className="mt-6 flex gap-3">
                <button
                  type="button"
                  onClick={() => answer(false)}
                  className="flex-1 border border-sand/40 px-5 py-3 font-mono text-[10px] uppercase tracking-[0.24em] text-bone transition-colors duration-300 hover:border-cream/70 hover:bg-cream/10"
                >
                  I missed it
                </button>
                <button
                  type="button"
                  onClick={() => answer(true)}
                  className="flex-1 bg-cream px-5 py-3 font-mono text-[10px] uppercase tracking-[0.24em] text-ink transition-colors duration-300 hover:bg-linen"
                >
                  I knew it
                </button>
              </div>
            </div>
          ) : (
            <p className="text-[13px] leading-relaxed text-taupe">
              Nothing due right now. Save cards from the assistant to build a
              review queue.
            </p>
          )}
        </Shell>
      </main>
    </div>
  );
}
