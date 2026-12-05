import { motion, useReducedMotion } from "framer-motion";
import { EASE, Reveal, SectionLabel, Shell } from "./primitives";

const STEPS = [
  {
    index: "01",
    title: "Upload",
    body: "Bring the documents you already study from. They stay yours, and nothing leaves your library.",
  },
  {
    index: "02",
    title: "Understand",
    body: "Metacog maps what the material contains: its sections, its passages and the parts that answer questions.",
  },
  {
    index: "03",
    title: "Learn",
    body: "Explanations, quizzes and flashcards are built from that map, at the depth you ask for.",
  },
  {
    index: "04",
    title: "Practice",
    body: "Mock interviews and retrieval practice, judged against the work you have done and the material you have read.",
  },
  {
    index: "05",
    title: "Improve",
    body: "Gaps close into a roadmap, and the next round starts from a better baseline than the last.",
  },
];

type Step = (typeof STEPS)[number];

function Step({ step, position }: { step: Step; position: number }) {
  const reduce = useReducedMotion();

  return (
    <motion.li
      className="border-t border-sand/25 pt-6"
      initial={reduce ? undefined : { opacity: 0, y: 24 }}
      whileInView={reduce ? undefined : { opacity: 1, y: 0 }}
      viewport={{ once: true, margin: "0px 0px -8% 0px" }}
      transition={{ duration: 0.8, delay: position * 0.07, ease: EASE }}
    >
      <span className="block font-display text-[30px] leading-none text-cream">
        {step.index}
      </span>
      <h3 className="mt-4 font-display text-2xl leading-tight text-bone sm:text-[26px]">
        {step.title}
      </h3>
      <p className="mt-3 text-sm leading-relaxed text-taupe">{step.body}</p>
    </motion.li>
  );
}

export function HowItWorks() {
  return (
    <section
      id="how-it-works"
      aria-labelledby="how-title"
      className="relative py-24 sm:py-32 lg:py-40"
    >
      <div aria-hidden="true" className="section-edge" />

      <Shell>
        <div className="grid gap-8 lg:grid-cols-12 lg:items-end">
          <div className="lg:col-span-7">
            <Reveal>
              <SectionLabel index="06">How it works</SectionLabel>
            </Reveal>
            <Reveal delay={0.06}>
              <h2
                id="how-title"
                className="mt-8 max-w-[16ch] font-display text-[clamp(2.1rem,5vw,4rem)] leading-[1.02] tracking-[-0.01em]"
              >
                Five steps, <span className="italic text-cream">one library.</span>
              </h2>
            </Reveal>
          </div>
          <Reveal delay={0.1} className="lg:col-span-5">
            <p className="max-w-[44ch] text-[15px] leading-[1.75] text-taupe lg:ml-auto">
              The same material follows you through the whole loop: what you upload is what teaches
              you, what questions you and what tells you where you still stand.
            </p>
          </Reveal>
        </div>

        <ol className="mt-16 grid gap-10 sm:grid-cols-2 sm:gap-x-10 lg:grid-cols-5 lg:gap-x-8">
          {STEPS.map((step, index) => (
            <Step key={step.title} step={step} position={index} />
          ))}
        </ol>
      </Shell>
    </section>
  );
}
