import { ParallaxPhoto, Reveal, SectionLabel, Shell } from "./primitives";

const FEATURES = [
  {
    index: "01",
    title: "Upload",
    body: "PDF and DOCX documents, read in order and kept whole, with their page numbers preserved for citation.",
  },
  {
    index: "02",
    title: "Search",
    body: "Meaning and exact wording are searched together and their rankings fused, so a paraphrase and a rare term both find their passage.",
  },
  {
    index: "03",
    title: "Understand",
    body: "Only the passages worth reading are kept and ranked against your question — never the whole document, never a guess.",
  },
  {
    index: "04",
    title: "Cite",
    body: "Every answer names its document and page, and a citation that points at nothing you uploaded is removed before you see it.",
  },
];

export function KnowledgeHub() {
  return (
    <section
      id="knowledge"
      aria-labelledby="knowledge-title"
      className="relative py-24 sm:py-32 lg:py-40"
    >
      <div aria-hidden="true" className="section-edge" />

      <Shell>
        <div className="grid gap-14 lg:grid-cols-12 lg:gap-12">
          <div className="lg:col-span-5">
            <Reveal>
              <ParallaxPhoto
                src="/images/knowledge-shelves.jpg"
                alt="Floor-to-ceiling shelves of old books in low light"
                className="aspect-[4/5] w-full"
              />
            </Reveal>

            <Reveal delay={0.12}>
              <figure className="mt-6 border border-sand/30 bg-cream/5 p-6">
                <figcaption className="font-mono text-[10px] uppercase tracking-[0.3em] text-sand">
                  Answer · cited
                </figcaption>
                <p className="mt-4 text-sm leading-relaxed text-bone/90">
                  Hybrid retrieval ranks both lists, the reranker keeps only the passages that
                  survive it, and the answer is written from those alone.
                </p>
                <p className="mt-5 font-mono text-[11px] leading-relaxed text-cream/85">
                  [Source: retrieval-notes.pdf, Page: 12]
                </p>
              </figure>
            </Reveal>
          </div>

          <div className="lg:col-span-6 lg:col-start-7">
            <Reveal>
              <SectionLabel index="02">Knowledge hub</SectionLabel>
            </Reveal>

            <Reveal delay={0.06}>
              <h2
                id="knowledge-title"
                className="mt-8 max-w-[18ch] font-display text-[clamp(2.1rem,4.6vw,3.9rem)] leading-[1.03] tracking-[-0.01em]"
              >
                A library that answers, and{" "}
                <span className="italic text-cream">shows its work.</span>
              </h2>
            </Reveal>

            <Reveal delay={0.12}>
              <p className="mt-7 max-w-[56ch] text-[15px] leading-[1.75] text-taupe">
                Upload the documents you already study from. Metacog reads them page by page and
                keeps their structure, so what comes back is the passage that answers your question
                rather than the chapter that merely mentions it.
              </p>
            </Reveal>

            <div className="mt-11 border-t border-sand/25">
              {FEATURES.map((feature, index) => (
                <Reveal key={feature.title} delay={index * 0.05}>
                  <div className="grid gap-2 border-b border-sand/20 py-6 transition-colors duration-300 hover:bg-cream/5 sm:grid-cols-12 sm:gap-5">
                    <span className="font-mono text-[10px] tracking-[0.28em] text-cream sm:col-span-1">
                      {feature.index}
                    </span>
                    <h3 className="font-display text-xl leading-tight text-bone sm:col-span-4">
                      {feature.title}
                    </h3>
                    <p className="text-sm leading-relaxed text-taupe sm:col-span-7">
                      {feature.body}
                    </p>
                  </div>
                </Reveal>
              ))}
            </div>
          </div>
        </div>
      </Shell>
    </section>
  );
}
