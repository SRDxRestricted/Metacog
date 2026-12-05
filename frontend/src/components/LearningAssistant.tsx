import { ParallaxPhoto, Reveal, SectionLabel, Shell } from "./primitives";

const CAPABILITIES = [
  {
    index: "01",
    title: "Explanations",
    body: "The same idea at the depth you ask for, anchored in the passages you uploaded rather than a generic answer from the internet.",
  },
  {
    index: "02",
    title: "Quizzes",
    body: "Questions generated from your own material, so what you are tested on is what you are actually studying.",
  },
  {
    index: "03",
    title: "Flashcards",
    body: "Built from the passages you keep getting wrong, not from a deck someone else made for a different course.",
  },
  {
    index: "04",
    title: "Adaptation",
    body: "Difficulty follows your results: what has landed stops appearing, and what has not comes back sooner.",
  },
];

export function LearningAssistant() {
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
                className="mt-8 max-w-[16ch] font-display text-[clamp(2.1rem,4.6vw,3.9rem)] leading-[1.03] tracking-[-0.01em]"
              >
                A tutor that has read{" "}
                <span className="italic text-cream">what you have read.</span>
              </h2>
            </Reveal>

            <Reveal delay={0.12}>
              <p className="mt-7 max-w-[54ch] text-[15px] leading-[1.75] text-taupe">
                Once your documents are in, Metacog can teach from them. It explains a passage more
                simply, asks you questions about it and turns what you keep missing into the next
                thing you study — always inside the material you gave it.
              </p>
            </Reveal>

            <Reveal delay={0.18}>
              <p className="mt-9 max-w-[32ch] border-l border-sand/60 pl-6 font-display text-xl italic leading-snug text-cream sm:text-2xl">
                You answer, you miss, and the material comes back — that is the whole method.
              </p>
            </Reveal>

            <div className="mt-11 border-t border-sand/25">
              {CAPABILITIES.map((capability, index) => (
                <Reveal key={capability.title} delay={index * 0.05}>
                  <div className="grid gap-2 border-b border-sand/20 py-6 transition-colors duration-300 hover:bg-cream/5 sm:grid-cols-12 sm:gap-5">
                    <span className="font-mono text-[10px] tracking-[0.28em] text-cream sm:col-span-1">
                      {capability.index}
                    </span>
                    <h3 className="font-display text-xl leading-tight text-bone sm:col-span-4">
                      {capability.title}
                    </h3>
                    <p className="text-sm leading-relaxed text-taupe sm:col-span-7">
                      {capability.body}
                    </p>
                  </div>
                </Reveal>
              ))}
            </div>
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
      </Shell>
    </section>
  );
}
