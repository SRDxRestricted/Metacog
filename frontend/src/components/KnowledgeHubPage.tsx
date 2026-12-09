import { useCallback, useEffect, useId, useState } from "react";
import type { ChangeEvent, FormEvent } from "react";
import type { Note } from "../lib/workspaces";
import {
  addNote,
  askKnowledge,
  countWords,
  createWorkspace,
  createWorkspaceFromKey,
  estimatePages,
  formatBytes,
  hubGreeting,
  listNotes,
  missingWorkspaceKeys,
  uploadNote,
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
  const [uploading, setUploading] = useState(false);
  const [noteTarget, setNoteTarget] = useState("");
  const [noteSource, setNoteSource] = useState("");
  const [noteText, setNoteText] = useState("");
  const [noteFile, setNoteFile] = useState<File | null>(null);
  const [noteSaving, setNoteSaving] = useState(false);
  const [noteError, setNoteError] = useState<string | null>(null);
  const [noteSaved, setNoteSaved] = useState<{
    id: string;
    source: string;
    title: string;
    pages: number;
  } | null>(null);
  const noteInputId = useId();

  // Counted from the index, not from what this browser remembers: a note
  // deleted in a workspace must stop being counted here too, and a re-upload
  // that replaced a note must not add a second one.
  const [notes, setNotes] = useState<Note[] | null>(null);
  const [restored, setRestored] = useState(0);

  const loadNotes = useCallback(async () => {
    let found: Note[] = [];

    try {
      found = await listNotes();
    } catch {
      found = [];
    }

    setNotes(found);

    // Subjects live in this browser, but their notes live in the database. When
    // a note's subject is missing here (cleared storage, another device),
    // restore it from the index so the note stays reachable and deletable.
    setWorkspaces((current) => {
      const missing = missingWorkspaceKeys(found, current);

      if (missing.length === 0) {
        // Keep stored counts in step with the index for subjects that were
        // restored earlier, so the greeting and cards agree with the notes.
        return current.map((workspace) => {
          const mine = found.filter((note) => note.workspace === workspace.id);

          if (mine.length === 0) {
            return workspace;
          }

          return {
            ...workspace,
            documents: mine.length,
            pages: mine.reduce((total, note) => total + note.pages, 0),
          };
        });
      }

      setRestored((value) => value + missing.length);

      return [
        ...current,
        ...missing.map((key) => {
          const workspace = createWorkspaceFromKey(key);
          const mine = found.filter((note) => note.workspace === key);
          workspace.documents = mine.length;
          workspace.pages = mine.reduce((total, note) => total + note.pages, 0);
          return workspace;
        }),
      ];
    });
  }, []);

  useEffect(() => {
    void loadNotes();
  }, [loadNotes]);

  const countsFor = (workspaceId: string) => {
    const stored = workspaces.find((workspace) => workspace.id === workspaceId);

    if (!notes) {
      return { documents: stored?.documents ?? 0, pages: stored?.pages ?? 0 };
    }

    const mine = notes.filter((note) => note.workspace === workspaceId);

    return {
      documents: mine.length,
      pages: mine.reduce((total, note) => total + note.pages, 0),
    };
  };

  const documents = notes
    ? notes.length
    : workspaces.reduce((total, workspace) => total + workspace.documents, 0);
  const pages = notes
    ? notes.reduce((total, note) => total + note.pages, 0)
    : workspaces.reduce((total, workspace) => total + workspace.pages, 0);
  const bytes = notes ? notes.reduce((total, note) => total + note.bytes, 0) : 0;
  const chat = useChat("hub", hubGreeting(workspaces), (question) => askKnowledge(question));

  const lead = workspaces[0];
  const suggestions =
    workspaces.length === 0
      ? []
      : [
          "Where do my workspaces overlap?",
          lead ? `Summarise what I last read in ${lead.title}` : "Summarise what I last uploaded",
          "Where do my sources disagree?",
        ];

  const noteWords = countWords(noteText);
  const notePages = estimatePages(noteWords);

  const openForm = () => {
    setUploading(false);
    setAdding(true);
  };

  const closeForm = () => {
    setAdding(false);
    setTitle("");
    setCode("");
    setSummary("");
  };

  const openUpload = () => {
    setAdding(false);
    setNoteError(null);
    setNoteTarget((current) => current || workspaces[0]?.id || "");
    setUploading(true);
  };

  const closeUpload = () => {
    setUploading(false);
    setNoteSource("");
    setNoteText("");
    setNoteFile(null);
    setNoteSaving(false);
    setNoteError(null);
  };

  const onNoteFile = (event: ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    event.target.value = "";

    if (!file) {
      return;
    }

    setNoteError(null);
    setNoteFile(file);
    setNoteSource(file.name);
  };

  const submitNote = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();

    const target = workspaces.find((workspace) => workspace.id === noteTarget);
    const text = noteText.trim();

    if (!target || (!text && !noteFile) || noteSaving) {
      return;
    }

    setNoteError(null);
    setNoteSaving(true);

    try {
      const saved = await uploadNote({ workspaceId: target.id, file: noteFile, text });

      setWorkspaces((current) =>
        current.map((workspace) =>
          workspace.id === target.id
            ? addNote(workspace, {
                source: saved.source,
                words: saved.words,
                pages: saved.pages,
              })
            : workspace,
        ),
      );
      setNoteSaved({
        id: target.id,
        source: saved.source,
        title: target.title,
        pages: saved.pages,
      });
      closeUpload();
      void loadNotes();
    } catch (error) {
      setNoteError(
        error instanceof Error
          ? error.message
          : "That note could not be added. The knowledge API may not be running.",
      );
    } finally {
      setNoteSaving(false);
    }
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
                    {notes && notes.length > 0 ? <span>{formatBytes(bytes)}</span> : null}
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
              <div className="flex flex-wrap items-center gap-3">
                <button
                  type="button"
                  onClick={openUpload}
                  aria-expanded={uploading}
                  disabled={workspaces.length === 0}
                  title={workspaces.length === 0 ? "Add a subject first" : undefined}
                  className="group flex items-center gap-2 border border-sand/40 px-4 py-2.5 font-mono text-[10px] uppercase tracking-[0.24em] text-cream transition-colors duration-300 hover:border-cream/70 hover:bg-cream/10 disabled:cursor-not-allowed disabled:border-sand/20 disabled:text-taupe"
                >
                  <span aria-hidden="true" className="text-sm leading-none">
                    ↑
                  </span>
                  Upload notes
                </button>

                <button
                  type="button"
                  onClick={() => void loadNotes()}
                  className="group flex items-center gap-2 border border-sand/40 px-4 py-2.5 font-mono text-[10px] uppercase tracking-[0.24em] text-cream transition-colors duration-300 hover:border-cream/70 hover:bg-cream/10"
                >
                  Sync from index
                </button>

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
            </div>

            {noteSaved ? (
              <p className="mt-4 border-l border-sand/50 pl-4 font-mono text-[10px] uppercase tracking-[0.22em] text-taupe">
                Added {noteSaved.source} to {noteSaved.title} · {noteSaved.pages}{" "}
                {noteSaved.pages === 1 ? "page" : "pages"}.{" "}
                <a
                  href={`#/knowledge/${noteSaved.id}`}
                  className="text-cream underline decoration-sand/50 underline-offset-4 transition-colors duration-300 hover:decoration-cream"
                >
                  Open workspace →
                </a>
              </p>
            ) : null}

            {restored > 0 ? (
              <p className="mt-4 border-l border-sand/50 pl-4 font-mono text-[10px] uppercase tracking-[0.22em] text-taupe">
                Restored {restored} subject{restored === 1 ? "" : "s"} from the index — open each to read or delete its notes.
              </p>
            ) : null}

            {uploading ? (
              <form
                onSubmit={submitNote}
                className="mt-5 border border-sand/40 bg-espresso/60 p-5"
              >
                <p className="font-mono text-[10px] uppercase tracking-[0.28em] text-sand">
                  Upload notes
                </p>

                <p className="mt-3 max-w-[58ch] text-[13px] leading-relaxed text-taupe">
                  Notes go into one subject and are counted with its documents. A .txt, .md or
                  .pdf file is read and indexed by the API — a PDF's pages are counted as the
                  file has them — or paste the text in below.
                </p>

                <label className="mt-4 flex flex-col gap-2">
                  <span className="font-mono text-[9px] uppercase tracking-[0.24em] text-taupe">
                    Subject
                  </span>
                  <select
                    value={noteTarget}
                    onChange={(event) => setNoteTarget(event.target.value)}
                    className={FIELD_CLASS}
                  >
                    {workspaces.map((workspace) => (
                      <option key={workspace.id} value={workspace.id}>
                        {workspace.code} — {workspace.title}
                      </option>
                    ))}
                  </select>
                </label>

                <div className="mt-3 flex flex-wrap items-center gap-4">
                  <label
                    htmlFor={noteInputId}
                    className="cursor-pointer border border-dashed border-sand/40 px-4 py-2.5 font-mono text-[10px] uppercase tracking-[0.24em] text-cream transition-colors duration-300 hover:border-cream/70 hover:bg-cream/10"
                  >
                    Choose a note
                  </label>
                  <input
                    id={noteInputId}
                    type="file"
                    accept=".txt,.md,.markdown,.pdf,text/plain,text/markdown,application/pdf"
                    onChange={(event) => void onNoteFile(event)}
                    className="sr-only"
                  />
                  <span className="min-w-0 truncate font-mono text-[9px] uppercase tracking-[0.2em] text-taupe">
                    {noteSource || "no file chosen — paste below"}
                  </span>
                </div>

                <label className="mt-3 flex flex-col gap-2">
                  <span className="font-mono text-[9px] uppercase tracking-[0.24em] text-taupe">
                    The note
                  </span>
                  <textarea
                    value={noteText}
                    onChange={(event) => {
                      setNoteText(event.target.value);
                      setNoteSource("");
                      setNoteFile(null);
                    }}
                    rows={6}
                    placeholder="Paste the notes you want this subject to answer from…"
                    className={`${FIELD_CLASS} resize-y leading-relaxed`}
                  />
                </label>

                {noteError ? (
                  <p className="mt-3 max-w-[58ch] font-mono text-[10px] uppercase tracking-[0.16em] leading-relaxed text-cream">
                    {noteError}
                  </p>
                ) : null}

                <div className="mt-5 flex flex-wrap items-center gap-x-6 gap-y-3">
                  <button
                    type="submit"
                    disabled={(!noteText.trim() && !noteFile) || !noteTarget || noteSaving}
                    className="bg-cream px-5 py-3 font-mono text-[10px] uppercase tracking-[0.26em] text-ink transition-colors duration-300 hover:bg-linen disabled:cursor-not-allowed disabled:bg-cream/40"
                  >
                    Add to subject
                  </button>

                  <span className="font-mono text-[9px] uppercase tracking-[0.22em] text-taupe">
                    {noteSaving ? (
                      "indexing the note…"
                    ) : (
                      <>
                        {noteWords} {noteWords === 1 ? "word" : "words"} · about {notePages}{" "}
                        {notePages === 1 ? "page" : "pages"}
                      </>
                    )}
                  </span>

                  <button
                    type="button"
                    onClick={closeUpload}
                    className="font-mono text-[10px] uppercase tracking-[0.24em] text-taupe transition-colors duration-300 hover:text-bone"
                  >
                    Cancel
                  </button>
                </div>
              </form>
            ) : null}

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

            {workspaces.length === 0 ? (
              <div className="mt-5 border border-dashed border-sand/40 bg-espresso/40 p-6">
                <p className="font-mono text-[10px] uppercase tracking-[0.28em] text-sand">
                  Nothing uploaded yet
                </p>

                <p className="mt-3 max-w-[58ch] text-[13px] leading-relaxed text-taupe">
                  The hub is empty. No notes have been uploaded, so there is nothing to list and
                  nothing for the chat to read — nothing here is filled in for you. Add a subject
                  first, then upload your notes to it: a .txt, .md or .pdf file, or text you paste.
                </p>

                <button
                  type="button"
                  onClick={openForm}
                  className="mt-5 bg-cream px-5 py-3 font-mono text-[10px] uppercase tracking-[0.26em] text-ink transition-colors duration-300 hover:bg-linen"
                >
                  Add your first subject
                </button>
              </div>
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
                        {workspace.code} · {countsFor(workspace.id).documents} documents ·{" "}
                        {countsFor(workspace.id).pages} pages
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
