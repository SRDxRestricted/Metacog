import { useState } from "react";
import type { FormEvent } from "react";
import {
  createWorkspace,
  hubGreeting,
  hubReply,
  useChat,
  useWorkspaces,
} from "../lib/workspaces";
import { ChatPanel } from "./ChatPanel";
import { Nav } from "./Nav";
import { FIELD_CLASS, Reveal, SectionLabel, Shell } from "./primitives";

export function KnowledgeHubPage() {
  const [workspaces, setWorkspaces] = useWorkspaces();
  const [adding, setAdding] = useState(false);
  const [title, setTitle] = useState("");
  const [code, setCode] = useState("");
  const [summary, setSummary] = useState("");

  const documents = workspaces.reduce((total, workspace) => total + workspace.documents, 0);
  const pages = workspaces.reduce((total, workspace) => total + workspace.pages, 0);
  const chat = useChat("hub", hubGreeting(workspaces), (question) =>
    hubReply(workspaces, question),
  );

  const lead = workspaces[0];
  const suggestions = [
    "Where do my workspaces overlap?",
    lead ? `Summarise what I last read in ${lead.title}` : "Summarise what I last uploaded",
    "Where do my sources disagree?",
  ];

  const openForm = () => setAdding(true);

  const closeForm = () => {
    setAdding(false);
    setTitle("");
    setCode("");
    setSummary("");
  };

  const submit = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();

    if (!title.trim() || !code.trim()) {
      return;
    }

    setWorkspaces((current) => [
      ...current,
      createWorkspace({
        title: title.trim(),
        code: code.trim().toUpperCase(),
        summary: summary.trim(),
      }),
    ]);
    closeForm();
  };

  return (
    <div className="grain relative min-h-screen bg-ink text-bone">
      <Nav />

      <main id="main" className="pt-[74px]">
        <section className="relative border-b border-sand/25">
          <div aria-hidden="true" className="section-edge" />

          <Shell className="pb-12 pt-14 sm:pt-16">
            <Reveal>
              <SectionLabel index="02">Knowledge hub</SectionLabel>
            </Reveal>

            <div className="mt-8 grid gap-8 lg:grid-cols-12 lg:items-end">
              <div className="lg:col-span-8">
                <Reveal delay={0.06}>
                  <h1 className="max-w-[20ch] font-display text-[clamp(2.4rem,5.2vw,4.4rem)] leading-[1.02] tracking-[-0.01em]">
                    Every subject, <span className="italic text-cream">one mind.</span>
                  </h1>
                </Reveal>

                <Reveal delay={0.12}>
                  <p className="mt-6 max-w-[64ch] text-[15px] leading-[1.75] text-taupe">
                    Each workspace keeps its own documents, its own answers and its own chat. Ask on
                    the right and Metacog reads across all of them together, then tells you which
                    subject said what.
                  </p>
                </Reveal>
              </div>

              <div className="lg:col-span-4 lg:justify-self-end">
                <Reveal delay={0.18}>
                  <div className="flex flex-wrap items-center gap-x-8 gap-y-3 font-mono text-[10px] uppercase tracking-[0.24em] text-cream">
                    <span>
                      {workspaces.length} {workspaces.length === 1 ? "workspace" : "workspaces"}
                    </span>
                    <span>{documents} documents</span>
                    <span>{pages} pages</span>
                  </div>
                </Reveal>
              </div>
            </div>
          </Shell>
        </section>

        <Shell className="grid gap-10 py-12 lg:grid-cols-12 lg:gap-12 lg:py-14">
          <div className="lg:col-span-7">
            <div className="flex flex-wrap items-center justify-between gap-4">
              <p className="font-mono text-[10px] uppercase tracking-[0.3em] text-sand">
                Workspaces
              </p>
              <button
                type="button"
                onClick={openForm}
                aria-expanded={adding}
                className="group flex items-center gap-2 border border-sand/40 px-4 py-2.5 font-mono text-[10px] uppercase tracking-[0.24em] text-cream transition-colors duration-300 hover:border-cream/70 hover:bg-cream/10"
              >
                <span aria-hidden="true" className="text-sm leading-none">
                  +
                </span>
                New subject
              </button>
            </div>

            {adding ? (
              <form onSubmit={submit} className="mt-5 border border-sand/40 bg-espresso/60 p-5">
                <p className="font-mono text-[10px] uppercase tracking-[0.28em] text-sand">
                  New workspace
                </p>

                <div className="mt-4 grid gap-3 sm:grid-cols-2">
                  <label className="flex flex-col gap-2">
                    <span className="font-mono text-[9px] uppercase tracking-[0.24em] text-taupe">
                      Subject
                    </span>
                    <input
                      autoFocus
                      type="text"
                      value={title}
                      onChange={(event) => setTitle(event.target.value)}
                      placeholder="Modernist literature"
                      className={FIELD_CLASS}
                    />
                  </label>

                  <label className="flex flex-col gap-2">
                    <span className="font-mono text-[9px] uppercase tracking-[0.24em] text-taupe">
                      Code
                    </span>
                    <input
                      type="text"
                      value={code}
                      onChange={(event) => setCode(event.target.value)}
                      placeholder="ENG 205"
                      className={FIELD_CLASS}
                    />
                  </label>
                </div>

                <label className="mt-3 flex flex-col gap-2">
                  <span className="font-mono text-[9px] uppercase tracking-[0.24em] text-taupe">
                    Description <span className="normal-case tracking-normal">(optional)</span>
                  </span>
                  <input
                    type="text"
                    value={summary}
                    onChange={(event) => setSummary(event.target.value)}
                    placeholder="What this subject covers"
                    className={FIELD_CLASS}
                  />
                </label>

                <div className="mt-5 flex flex-wrap items-center gap-5">
                  <button
                    type="submit"
                    disabled={!title.trim() || !code.trim()}
                    className="bg-cream px-5 py-3 font-mono text-[10px] uppercase tracking-[0.26em] text-ink transition-colors duration-300 hover:bg-linen disabled:cursor-not-allowed disabled:bg-cream/40"
                  >
                    Create workspace
                  </button>
                  <button
                    type="button"
                    onClick={closeForm}
                    className="font-mono text-[10px] uppercase tracking-[0.24em] text-taupe transition-colors duration-300 hover:text-bone"
                  >
                    Cancel
                  </button>
                </div>
              </form>
            ) : null}

            <ul className="mt-5 space-y-3">
              {workspaces.map((workspace, index) => (
                <li key={workspace.id}>
                  <a
                    href={`#/knowledge/${workspace.id}`}
                    className="group grid grid-cols-[auto_1fr_auto] items-center gap-5 border border-sand/20 bg-cream/[0.02] px-5 py-5 transition-colors duration-300 hover:border-sand/50 hover:bg-cream/[0.06]"
                  >
                    <span className="font-mono text-[10px] tracking-[0.28em] text-sand">
                      {String(index + 1).padStart(2, "0")}
                    </span>

                    <span className="min-w-0">
                      <span className="block font-mono text-[9px] uppercase tracking-[0.26em] text-taupe">
                        {workspace.code} · {workspace.documents} documents · {workspace.pages} pages
                      </span>
                      <span className="mt-2 block font-display text-2xl leading-tight text-bone">
                        {workspace.title}
                      </span>
                      <span className="mt-1.5 block truncate text-[13px] leading-relaxed text-taupe">
                        {workspace.summary}
                      </span>
                    </span>

                    <span className="flex items-center gap-4">
                      <span className="hidden font-mono text-[9px] uppercase tracking-[0.22em] text-taupe sm:inline">
                        {workspace.opened}
                      </span>
                      <span
                        aria-hidden="true"
                        className="text-cream transition-transform duration-500 group-hover:translate-x-1"
                      >
                        →
                      </span>
                    </span>
                  </a>
                </li>
              ))}

              <li>
                <button
                  type="button"
                  onClick={openForm}
                  className="flex w-full items-center justify-center gap-3 border border-dashed border-sand/30 px-5 py-6 font-mono text-[10px] uppercase tracking-[0.26em] text-taupe transition-colors duration-300 hover:border-cream/50 hover:text-cream"
                >
                  <span aria-hidden="true" className="text-base leading-none">
                    +
                  </span>
                  Add a subject
                </button>
              </li>
            </ul>
          </div>

          <div className="lg:col-span-5">
            <div className="lg:sticky lg:top-[98px]">
              <Reveal delay={0.1}>
                <ChatPanel
                  eyebrow="Metacog AI"
                  title="All workspaces"
                  scope={`Reading across ${
                    workspaces.length === 1 ? "your workspace" : "all workspaces"
                  } at once, then naming the subject behind every citation.`}
                  messages={chat.messages}
                  pending={chat.pending}
                  suggestions={suggestions}
                  onSend={chat.send}
                  className="h-[620px] lg:h-[calc(100vh-150px)] lg:min-h-[560px]"
                />
              </Reveal>
            </div>
          </div>
        </Shell>
      </main>
    </div>
  );
}
