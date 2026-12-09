import { useEffect, useRef, useState } from "react";
import {
  buildStudio,
  MODES,
  type ModeId,
  type Studio,
} from "../lib/assistant";
import { generateMode, listTopics } from "../lib/llm";
import { recordQuiz, useSkillTopics } from "../lib/skills";
import { saveSkillTopics } from "../lib/skillSync";
import { useWorkspaces } from "../lib/workspaces";
import { AssistantOutput } from "./AssistantOutput";
import { Nav } from "./Nav";
import { FIELD_CLASS, Reveal, SectionLabel, Shell } from "./primitives";

export function AssistantPage() {
  const [workspaces] = useWorkspaces();
  const [, setSkillTopics] = useSkillTopics();
  const [recorded, setRecorded] = useState<string | null>(null);
  const [subjectId, setSubjectId] = useState(workspaces[0]?.id ?? "");
  const [topic, setTopic] = useState("");
  const [mode, setMode] = useState<ModeId | null>(null);
  const [studio, setStudio] = useState<Studio | null>(null);
  const [remote, setRemote] = useState(false);
  const [open, setOpen] = useState<{ mode: ModeId; loading: boolean } | null>(
    null,
  );
  const run = useRef(0);

  const subject =
    workspaces.find((workspace) => workspace.id === subjectId) ?? workspaces[0];
  const chosen = MODES.find((entry) => entry.id === mode);

  // Topics come from the subject's own notes, through the API, so a subject
  // uploaded in the hub names its own topics.
  const [topics, setTopics] = useState<string[]>([]);
  const [topicsState, setTopicsState] = useState<"idle" | "loading" | "failed">(
    "idle",
  );
  const topicsRun = useRef(0);
  const subjectKey = subject ? subject.id : "";

  useEffect(() => {
    const token = ++topicsRun.current;

    if (!subjectKey) {
      setTopics([]);
      setTopicsState("idle");
      return;
    }

    setTopicsState("loading");

    listTopics(subjectKey)
      .then((list) => {
        if (topicsRun.current === token) {
          setTopics(list);
          setTopicsState("idle");
        }
      })
      .catch(() => {
        if (topicsRun.current === token) {
          setTopics([]);
          setTopicsState("failed");
        }
      });
  }, [subjectKey]);

  const close = () => {
    run.current += 1;
    setOpen(null);
  };

  const pickSubject = (id: string) => {
    run.current += 1;
    setSubjectId(id);
    setTopic("");
    setMode(null);
    setStudio(null);
    setRemote(false);
    setOpen(null);
  };

  const pickTopic = (next: string) => {
    run.current += 1;
    setTopic(next);
    setMode(null);
    setStudio(null);
    setRemote(false);
    setOpen(null);
  };

  // A finished quiz is a practice session, so it is rated on the skills page
  // against the interviews already there.
  const recordQuizScore = (
    correct: number,
    answered: number,
    details: { question: string; correct: boolean }[],
  ) => {
    if (!subject || !topic || answered === 0) {
      return;
    }

    const score = Math.round((correct / answered) * 100);

    setSkillTopics((current) => {
      const next = recordQuiz(current, {
        name: topic,
        // The plain name, so a quiz joins the subject the interview already
        // made instead of starting a second card beside it.
        subject: subject.title,
        score,
        details,
      });
      void saveSkillTopics(next);
      return next;
    });
    setRecorded(
      `${score}% on ${topic} saved to skill intelligence, as a quiz session.`,
    );
  };

  const generate = async () => {
    if (!subject || !topic || !mode) {
      return;
    }

    const token = ++run.current;
    const draft = buildStudio(subject, topic);

    setStudio(draft);
    setRemote(false);
    setOpen({ mode, loading: true });

    const result = await generateMode(subject, topic, mode);

    if (run.current !== token) {
      return;
    }

    setStudio(result.studio);
    setRemote(result.remote);
    setOpen({ mode, loading: false });
  };

  const hint = !subject
    ? "No subjects yet. Add one in the knowledge hub first."
    : topics.length === 0
      ? "That subject has nothing uploaded, so it has no topics yet."
      : !topic
        ? "Choose a topic first — everything is built from it."
        : !mode
          ? "Now pick what to generate: an explanation, a quiz, flashcards or an adaptation."
          : `${chosen?.title} for ${topic}, from ${subject.code}.`;

  return (
    <div className="grain relative min-h-screen bg-ink text-bone">
      <Nav />

      <main id="main" className="pt-[74px]">
        <section className="relative border-b border-sand/25">
          <div aria-hidden="true" className="section-edge" />

          <Shell className="pb-12 pt-14 sm:pt-16">
            <Reveal>
              <SectionLabel index="03">AI learning assistant</SectionLabel>
            </Reveal>

            <div className="mt-8 grid gap-8 lg:grid-cols-12 lg:items-end">
              <div className="lg:col-span-8">
                <Reveal delay={0.06}>
                  <h1 className="max-w-[22ch] font-display text-[clamp(2.4rem,5.2vw,4.4rem)] leading-[1.02] tracking-[-0.01em]">
                    Choose a subject.{" "}
                    <span className="italic text-cream">Choose what to make.</span>
                  </h1>
                </Reveal>

                <Reveal delay={0.12}>
                  <p className="mt-6 max-w-[64ch] text-[15px] leading-[1.75] text-taupe">
                    The assistant reads the subjects and notes already in your
                    workspaces. Pick a subject, pick a topic inside it, then ask
                    for one of four things: an explanation at three depths, a
                    quiz from the same passage, the cards, or the order they come
                    back in. What it makes opens on its own page.
                  </p>
                </Reveal>
              </div>

              <div className="lg:col-span-4 lg:justify-self-end">
                <Reveal delay={0.18}>
                  <div className="flex flex-wrap items-center gap-x-8 gap-y-3 font-mono text-[10px] uppercase tracking-[0.24em] text-cream">
                    <span>from your workspaces</span>
                    <span>one mode at a time</span>
                    <span>per topic</span>
                  </div>
                </Reveal>
              </div>
            </div>
          </Shell>
        </section>

        <Shell className="grid gap-10 py-12 lg:grid-cols-12 lg:gap-12 lg:py-14">
          <div className="lg:col-span-7">
            <div className="border border-sand/30 bg-espresso/50 p-5 sm:p-6">
              <div className="grid gap-5 sm:grid-cols-2">
                <label className="flex flex-col gap-2">
                  <span className="font-mono text-[9px] uppercase tracking-[0.24em] text-taupe">
                    Subject · from your workspaces
                  </span>
                  <select
                    value={subject ? subject.id : ""}
                    onChange={(event) => pickSubject(event.target.value)}
                    className={FIELD_CLASS}
                  >
                    {workspaces.length === 0 ? (
                      <option value="" className="bg-ink text-bone">
                        No subjects yet — upload notes first
                      </option>
                    ) : null}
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

                <div className="flex flex-col gap-2">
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
                      {topicsState === "loading"
                        ? "Reading the notes in this subject…"
                        : topicsState === "failed"
                          ? "The assistant could not read this subject's topics. Check that the API is running, then reload."
                          : "Nothing is indexed for this subject yet, so there are no topics to generate from. Add a document in the knowledge hub first."}
                    </p>
                  )}
                </div>
              </div>

              <div
                role="group"
                aria-labelledby="mode-question"
                className="mt-5 border-t border-sand/25 pt-5"
              >
                <p
                  id="mode-question"
                  className="font-mono text-[9px] uppercase tracking-[0.24em] text-taupe"
                >
                  What should the assistant generate?
                </p>

                <div className="mt-3 grid gap-2 sm:grid-cols-2">
                  {MODES.map((entry) => {
                    const on = mode === entry.id;

                    return (
                      <button
                        key={entry.id}
                        type="button"
                        aria-pressed={on}
                        onClick={() => setMode(entry.id)}
                        className={`flex h-full flex-col items-start gap-2 border p-4 text-left transition-colors duration-300 ${
                          on
                            ? "border-cream bg-cream/[0.08]"
                            : "border-sand/25 hover:border-sand/60 hover:bg-cream/[0.03]"
                        }`}
                      >
                        <span
                          className={`font-mono text-[9px] uppercase tracking-[0.26em] ${
                            on ? "text-cream" : "text-sand"
                          }`}
                        >
                          {entry.index}
                        </span>

                        <span className="font-display text-lg leading-tight text-bone">
                          {entry.title}
                        </span>

                        <span className="text-[12px] leading-relaxed text-taupe">
                          {entry.body}
                        </span>
                      </button>
                    );
                  })}
                </div>
              </div>

              <div className="mt-5 flex flex-wrap items-center gap-5 border-t border-sand/25 pt-5">
                <button
                  type="button"
                  onClick={generate}
                  disabled={!subject || !topic || !mode}
                  className="group inline-flex items-center gap-3 bg-cream px-5 py-3.5 font-mono text-[10px] uppercase tracking-[0.26em] text-ink transition-colors duration-300 hover:bg-linen disabled:cursor-not-allowed disabled:bg-cream/35"
                >
                  {chosen ? chosen.verb : "Generate"}
                  <span
                    aria-hidden="true"
                    className="transition-transform duration-500 group-hover:translate-x-1"
                  >
                    →
                  </span>
                </button>

                <p className="max-w-[42ch] text-[12px] leading-relaxed text-taupe">
                  {hint}
                </p>

                {recorded ? (
                  <p role="status" className="max-w-[42ch] text-[12px] leading-relaxed text-cream">
                    {recorded}{" "}
                    <a
                      href="#/skills"
                      className="underline decoration-sand/50 underline-offset-4 transition-colors duration-300 hover:decoration-cream"
                    >
                      Open skills →
                    </a>
                  </p>
                ) : null}
              </div>
            </div>

            <div className="mt-10 border-t border-sand/25 pt-8">
              <p className="max-w-[58ch] text-[12.5px] leading-relaxed text-taupe">
                It generates the one thing you asked for, opens it on a full
                page, and puts the assistant back underneath when you close it.
                Change the subject, the topic or the mode and nothing carries
                over from the last run.
              </p>
            </div>
          </div>

          <div className="lg:col-span-5">
            <div className="lg:sticky lg:top-[98px]">
              <Reveal delay={0.1}>
                <div className="border border-sand/25 bg-cream/[0.03] p-6 sm:p-7">
                  <p className="font-mono text-[10px] uppercase tracking-[0.3em] text-sand">
                    Four things it can make
                  </p>

                  <ul className="mt-5 space-y-5">
                    {MODES.map((entry) => (
                      <li
                        key={entry.id}
                        className="grid grid-cols-[auto_1fr] gap-4"
                      >
                        <span className="font-mono text-[10px] tracking-[0.26em] text-cream">
                          {entry.index}
                        </span>
                        <span>
                          <span className="block font-display text-xl leading-tight text-bone">
                            {entry.title}
                          </span>
                          <span className="mt-1.5 block text-[12.5px] leading-relaxed text-taupe">
                            {entry.body}
                          </span>
                        </span>
                      </li>
                    ))}
                  </ul>

                  <figure className="mt-6 border-t border-sand/20 pt-5">
                    <figcaption className="font-mono text-[9px] uppercase tracking-[0.3em] text-sand">
                      {studio
                        ? `Last generated · ${studio.topic}`
                        : "Waiting for a topic"}
                    </figcaption>
                    <p className="mt-3 font-mono text-[11px] leading-relaxed text-cream/85">
                      {studio
                        ? `[Source: ${studio.citation.source}, Page: ${studio.citation.page}]`
                        : "[Source: —]"}
                    </p>
                  </figure>

                  <p className="mt-6 border-t border-sand/20 pt-5 text-[12.5px] leading-relaxed text-taupe">
                    Every mode reads the topic you chose and the passage behind
                    it. Pick one at a time — the other three stay on the
                    assistant page until you ask for them.
                  </p>
                </div>
              </Reveal>
            </div>
          </div>
        </Shell>

        <Shell className="pb-20">
          <div className="grid gap-8 border-t border-sand/25 pt-10 lg:grid-cols-12 lg:gap-12">
            <Reveal className="lg:col-span-5">
              <p className="max-w-[34ch] font-display text-2xl leading-tight text-bone sm:text-3xl">
                You answer, you miss, and the material comes back — that is the
                whole method.
              </p>
            </Reveal>

            <Reveal delay={0.08} className="lg:col-span-6 lg:col-start-7">
              <p className="max-w-[58ch] text-sm leading-relaxed text-taupe">
                Every explanation, question and card here is generated from the
                topic you choose, and each one points back to a page in that
                subject. Change the topic and the assistant rebuilds from it.
              </p>

              <a
                href="#/knowledge"
                className="mt-6 inline-flex items-center gap-3 font-mono text-[10px] uppercase tracking-[0.26em] text-cream transition-colors duration-300 hover:text-bone"
              >
                Open knowledge hub
                <span aria-hidden="true">→</span>
              </a>
            </Reveal>
          </div>
        </Shell>
      </main>

      {open && studio ? (
        <AssistantOutput
          mode={open.mode}
          studio={studio}
          remote={remote}
          loading={open.loading}
          onClose={close}
          onQuizScore={recordQuizScore}
        />
      ) : null}
    </div>
  );
}
