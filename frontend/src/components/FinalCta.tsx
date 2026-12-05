import { Action, Reveal, Shell } from "./primitives";

export function FinalCta() {
  return (
    <section
      id="get-started"
      aria-labelledby="cta-title"
      className="relative isolate overflow-hidden"
    >
      <div aria-hidden="true" className="section-edge" />

      <div className="absolute inset-0 -z-20">
        <img
          src="/images/cta-graduation.jpg"
          alt="Graduates throwing their caps into a bright evening sky above a city skyline"
          loading="lazy"
          decoding="async"
          className="photo h-full w-full object-cover"
        />
      </div>
      <div aria-hidden="true" className="absolute inset-0 -z-10 bg-ink/80" />
      <div
        aria-hidden="true"
        className="absolute inset-0 -z-10"
        style={{
          backgroundImage:
            "radial-gradient(ellipse at center, rgba(0,0,0,0) 0%, rgba(0,0,0,0.94) 78%)",
        }}
      />
      <div
        aria-hidden="true"
        className="pointer-events-none absolute inset-4 hidden border border-cream/20 lg:block"
      />

      <Shell className="relative py-28 text-center sm:py-36 lg:py-44">
        <Reveal>
          <p className="font-mono text-[10px] uppercase tracking-[0.32em] text-sand sm:text-[11px]">
            Get started
          </p>
        </Reveal>

        <Reveal delay={0.06}>
          <h2
            id="cta-title"
            className="mx-auto mt-8 max-w-[16ch] font-display text-[clamp(2.5rem,6.6vw,5.6rem)] leading-[1.01] tracking-[-0.015em] text-bone"
          >
            Start with a document. <span className="italic text-cream">Finish with a skill.</span>
          </h2>
        </Reveal>

        <Reveal delay={0.12}>
          <p className="mx-auto mt-8 max-w-[52ch] text-[15px] leading-[1.75] text-taupe">
            Nothing you upload is shared, and nothing is answered from outside your own sources.
            Bring the material you already study from, and let it work toward the interview you are
            preparing for.
          </p>
        </Reveal>

        <Reveal delay={0.18}>
          <div className="mt-11 flex flex-wrap items-center justify-center gap-3">
            <Action href="#knowledge">Start with a document</Action>
            <Action href="#how-it-works" variant="outline">
              See how it works
            </Action>
          </div>
        </Reveal>
      </Shell>
    </section>
  );
}
