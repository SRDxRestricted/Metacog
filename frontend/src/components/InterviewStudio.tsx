import { ParallaxPhoto, Reveal, SectionLabel, Shell } from "./primitives";

const DETAILS = [
  {
    index: "01",
    title: "From your résumé",
    body: "Questions are drawn from what you have actually done: the projects, the stack and the decisions you chose to describe.",
  },
  {
    index: "02",
    title: "Technical depth",
    body: "Follow-ups go one level deeper each time, the way a real loop does, until the answer either holds or gives way.",
  },
  {
    index: "03",
    title: "Evaluation",
    body: "Each answer is read for accuracy, structure and the trade-offs it names — not for how confident it sounded.",
  },
  {
    index: "04",
    title: "Feedback",
    body: "What to change next time, tied to the answer you gave and the source behind it, never a generic checklist.",
  },
];

export function InterviewStudio() {
  return (
    <section
      id="interview"
      aria-labelledby="interview-title"
      className="relative py-24 sm:py-32 lg:py-40"
    >
      <div aria-hidden="true" className="section-edge" />

      <Shell>
        <div className="grid gap-14 lg:grid-cols-12 lg:gap-12">
          <div className="lg:col-span-5">
            <Reveal>
              <ParallaxPhoto
                src="/images/interview-focus.jpg"
                alt="A person in headphones leaning toward a laptop, concentrating"
                className="aspect-[4/5] w-full"
              />
            </Reveal>
          </div>

          <div className="lg:col-span-6 lg:col-start-7">
            <Reveal>
              <SectionLabel index="04">Interview studio</SectionLabel>
            </Reveal>

            <Reveal delay={0.06}>
              <h2
                id="interview-title"
                className="mt-8 max-w-[19ch] font-display text-[clamp(2.1rem,4.6vw,3.9rem)] leading-[1.03] tracking-[-0.01em]"
              >
                Rehearse the interview you will{" "}
                <span className="italic text-cream">actually have.</span>
              </h2>
            </Reveal>

            <Reveal delay={0.12}>
              <p className="mt-7 max-w-[56ch] text-[15px] leading-[1.75] text-taupe">
                Metacog reads your résumé and builds a mock interview around it. The questions are
                yours — the work you listed, the systems you claim, the gaps between the two — and
                each answer comes back evaluated with what to say differently.
              </p>
            </Reveal>

            <div className="mt-11 border-t border-sand/25">
              {DETAILS.map((detail, index) => (
                <Reveal key={detail.title} delay={index * 0.05}>
                  <div className="grid gap-2 border-b border-sand/20 py-6 transition-colors duration-300 hover:bg-cream/5 sm:grid-cols-12 sm:gap-5">
                    <span className="font-mono text-[10px] tracking-[0.28em] text-cream sm:col-span-1">
                      {detail.index}
                    </span>
                    <h3 className="font-display text-xl leading-tight text-bone sm:col-span-4">
                      {detail.title}
                    </h3>
                    <p className="text-sm leading-relaxed text-taupe sm:col-span-7">
                      {detail.body}
                    </p>
                  </div>
                </Reveal>
              ))}
            </div>
          </div>
        </div>

        <div className="mt-16 grid gap-10 border-t border-sand/25 pt-12 lg:grid-cols-12 lg:gap-12">
          <Reveal className="lg:col-span-5">
            <p className="max-w-[40ch] font-display text-2xl leading-tight text-bone sm:text-3xl">
              The feedback is the product. An interview you cannot learn from is only an audition.
            </p>
          </Reveal>

          <Reveal delay={0.08} className="lg:col-span-6 lg:col-start-7">
            <figure className="border border-sand/30 bg-cream/5 p-6 sm:p-8">
              <figcaption className="font-mono text-[10px] uppercase tracking-[0.3em] text-sand">
                Feedback · after answer three
              </figcaption>
              <p className="mt-4 text-sm leading-relaxed text-bone/90">
                You reached the right trade-off, but you described the implementation before the
                constraint it was serving. Lead with the constraint, then justify it — the
                interviewer is testing judgement, not recall.
              </p>
              <p className="mt-5 font-mono text-[11px] leading-relaxed text-cream/85">
                [Source: your-résumé.pdf, Page: 2]
              </p>
            </figure>
          </Reveal>
        </div>
      </Shell>
    </section>
  );
}
