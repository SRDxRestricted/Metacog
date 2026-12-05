import { ParallaxPhoto, Reveal, SectionLabel, Shell } from "./primitives";

const GAPS = [
  {
    index: "01",
    title: "Your library is a folder",
    body: "Papers, PDFs and saved notes sit in a directory your computer can search by filename but never by meaning.",
  },
  {
    index: "02",
    title: "Your skills are a résumé",
    body: "What you can actually do is written down once a year and never measured against the role you want next.",
  },
  {
    index: "03",
    title: "Your preparation is scattered",
    body: "Interview advice lives in open tabs, threads and videos that know nothing about your background or the documents you have read.",
  },
];

export function Problem() {
  return (
    <section
      id="problem"
      aria-labelledby="problem-title"
      className="relative bg-espresso py-24 sm:py-32 lg:py-40"
    >
      <div aria-hidden="true" className="section-edge" />

      <Shell>
        <Reveal>
          <SectionLabel index="01">The problem</SectionLabel>
        </Reveal>

        <div className="mt-12 grid gap-14 lg:grid-cols-12 lg:gap-12">
          <div className="lg:col-span-7">
            <Reveal delay={0.04}>
              <h2
                id="problem-title"
                className="max-w-[19ch] font-display text-[clamp(2.1rem,5vw,4.1rem)] leading-[1.02] tracking-[-0.01em]"
              >
                Everything you learn is stored in pieces that{" "}
                <span className="italic text-cream">never meet.</span>
              </h2>
            </Reveal>

            <Reveal delay={0.1}>
              <p className="mt-8 max-w-[56ch] text-[15px] leading-[1.75] text-taupe">
                You have read a great deal, worked for years and started preparing for what comes
                next. Each of those is kept somewhere different: a folder of documents, a résumé
                updated in a rush, a browser full of advice. None of them can read the others, so
                none of them can help you the way a single system would.
              </p>
            </Reveal>

            <Reveal delay={0.16}>
              <p className="mt-10 max-w-[34ch] border-l border-sand/60 pl-6 font-display text-xl italic leading-snug text-cream sm:text-2xl">
                Three systems, one person — and no bridge between them.
              </p>
            </Reveal>
          </div>

          <div className="lg:col-span-5">
            <Reveal delay={0.08}>
              <ParallaxPhoto
                src="/images/problem-desk.jpg"
                alt="A laptop, notebook, phone and pen spread across a wooden desk"
                className="aspect-[4/5] w-full"
              />
            </Reveal>
          </div>
        </div>

        <div className="mt-16 border-t border-sand/25">
          {GAPS.map((gap, index) => (
            <Reveal key={gap.index} delay={index * 0.06}>
              <div className="grid gap-3 border-b border-sand/20 py-8 transition-colors duration-300 hover:bg-cream/5 sm:grid-cols-12 sm:items-baseline sm:gap-6">
                <span className="font-mono text-[10px] tracking-[0.28em] text-cream sm:col-span-1">
                  {gap.index}
                </span>
                <h3 className="font-display text-2xl leading-tight text-bone sm:col-span-4">
                  {gap.title}
                </h3>
                <p className="max-w-[58ch] text-sm leading-relaxed text-taupe sm:col-span-7">
                  {gap.body}
                </p>
              </div>
            </Reveal>
          ))}
        </div>
      </Shell>
    </section>
  );
}
