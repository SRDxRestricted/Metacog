import { Action, ParallaxPhoto, Reveal, SectionLabel, Shell } from "./primitives";

const PILLARS = [
  {
    index: "01",
    title: "Skill extraction",
    body: "The skills your résumé and your documents already evidence, read as a list you can check rather than a claim you have to trust.",
  },
  {
    index: "02",
    title: "Gap analysis",
    body: "The requirements of the role you are aiming at that you cannot yet evidence — named specifically, not summarised as a percentage.",
  },
  {
    index: "03",
    title: "Roadmap",
    body: "An ordered set of next steps, each one tied to a passage you can read or a practice session you can start here.",
  },
];

export function SkillIntelligence() {
  return (
    <section
      id="skills"
      aria-labelledby="skills-title"
      className="relative bg-espresso py-24 sm:py-32 lg:py-40"
    >
      <div aria-hidden="true" className="section-edge" />

      <Shell>
        <div className="grid gap-14 lg:grid-cols-12 lg:gap-12">
          <div className="lg:col-span-6">
            <Reveal>
              <SectionLabel index="05">Skill intelligence</SectionLabel>
            </Reveal>

            <Reveal delay={0.06}>
              <h2
                id="skills-title"
                className="mt-8 max-w-[17ch] font-display text-[clamp(2.1rem,4.6vw,3.9rem)] leading-[1.03] tracking-[-0.01em]"
              >
                See the distance to the role{" "}
                <span className="italic text-cream">you want.</span>
              </h2>
            </Reveal>

            <Reveal delay={0.12}>
              <p className="mt-7 max-w-[54ch] text-[15px] leading-[1.75] text-taupe">
                Metacog reads the skills your work already shows, compares them with what the role
                you are aiming at requires, and turns the difference into an ordered plan instead of
                a vague sense that you should learn more.
              </p>
            </Reveal>

            <div className="mt-10 border-t border-sand/25">
              {PILLARS.map((pillar, index) => (
                <Reveal key={pillar.title} delay={index * 0.06}>
                  <div className="grid gap-2 border-b border-sand/20 py-7 transition-colors duration-300 hover:bg-cream/5 sm:grid-cols-12 sm:gap-5">
                    <span className="font-mono text-[10px] tracking-[0.28em] text-cream sm:col-span-1">
                      {pillar.index}
                    </span>
                    <h3 className="font-display text-xl leading-tight text-bone sm:col-span-4">
                      {pillar.title}
                    </h3>
                    <p className="text-sm leading-relaxed text-taupe sm:col-span-7">
                      {pillar.body}
                    </p>
                  </div>
                </Reveal>
              ))}
            </div>

            <Reveal delay={0.2}>
              <p className="mt-8 font-mono text-[11px] uppercase leading-relaxed tracking-[0.2em] text-sand">
                Nothing here is inferred from a job title alone.
              </p>
            </Reveal>

            <Reveal delay={0.24}>
              <div className="mt-8">
                <Action href="#/skills" variant="outline">
                  Open the skill view
                </Action>
              </div>
            </Reveal>
          </div>

          <div className="lg:col-span-5 lg:col-start-8">
            <Reveal delay={0.08}>
              <ParallaxPhoto
                src="/images/skills-architecture.jpg"
                alt="An angular glass and stone building against a pale sky"
                className="aspect-[4/5] w-full"
              />
            </Reveal>
          </div>
        </div>
      </Shell>
    </section>
  );
}
