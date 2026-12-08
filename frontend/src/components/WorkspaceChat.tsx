import { useEffect, useState } from "react";
import type { Note, Workspace } from "../lib/workspaces";
import {
  askKnowledge,
  deleteNote,
  deleteWorkspace,
  formatBytes,
  listNotes,
  saveWorkspaces,
  useChat,
  useWorkspaces,
  workspaceGreeting,
} from "../lib/workspaces";
import { ChatPanel } from "./ChatPanel";
import { Nav } from "./Nav";
import { Reveal, Shell } from "./primitives";

type WorkspaceViewProps = {
  workspace: Workspace;
  others: Workspace[];
  onNoteDeleted: (note: Note) => void;
  onWorkspaceDeleted: () => void;
};

function WorkspaceView({
  workspace,
  others,
  onNoteDeleted,
  onWorkspaceDeleted,
}: WorkspaceViewProps) {
  const chat = useChat(workspace.id, workspaceGreeting(workspace), (question) =>
    askKnowledge(question, workspace.id),
  );
  const [notes, setNotes] = useState<Note[] | null>(null);
  const [noteError, setNoteError] = useState<string | null>(null);
  const [deleting, setDeleting] = useState<string | null>(null);
  const [confirming, setConfirming] = useState<string | null>(null);
  const [deletingWorkspace, setDeletingWorkspace] = useState(false);
  const [confirmingWorkspace, setConfirmingWorkspace] = useState(false);
  const [workspaceError, setWorkspaceError] = useState<string | null>(null);

  useEffect(() => {
    let live = true;

    setNotes(null);
    setNoteError(null);

    listNotes(workspace.id)
      .then((found) => {
        if (live) {
          setNotes(found);
        }
      })
      .catch((error: unknown) => {
        if (live) {
          setNotes([]);
          setNoteError(
            error instanceof Error ? error.message : "The notes could not be read.",
          );
        }
      });

    return () => {
      live = false;
    };
  }, [workspace.id]);

  const remove = async (note: Note) => {
    if (confirming !== note.document) {
      setConfirming(note.document);
      return;
    }

    setDeleting(note.document);
    setNoteError(null);

    try {
      await deleteNote(note.document);
      setNotes((current) => (current ?? []).filter((item) => item.document !== note.document));
      onNoteDeleted(note);
    } catch (error) {
      setNoteError(
        error instanceof Error ? error.message : "That note could not be deleted.",
      );
    } finally {
      setDeleting(null);
      setConfirming(null);
    }
  };

  const removeWorkspace = async () => {
    if (!confirmingWorkspace) {
      setConfirmingWorkspace(true);
      return;
    }

    setDeletingWorkspace(true);
    setWorkspaceError(null);

    try {
      await deleteWorkspace(workspace.id);
      onWorkspaceDeleted();
    } catch (error) {
      setWorkspaceError(
        error instanceof Error ? error.message : "That workspace could not be deleted.",
      );
      setConfirmingWorkspace(false);
    } finally {
      setDeletingWorkspace(false);
    }
  };

  const totalBytes = (notes ?? []).reduce((total, note) => total + note.bytes, 0);

  // Counted from the index once it has answered, so the numbers on this page
  // are the notes that are actually stored, not what this browser remembers.
  const documentCount = notes ? notes.length : workspace.documents;
  const pageCount = notes
    ? notes.reduce((total, note) => total + note.pages, 0)
    : workspace.pages;

  const facts = [
    { label: "Documents", value: String(documentCount) },
    { label: "Pages kept", value: String(pageCount) },
    { label: "Last opened", value: workspace.opened },
    { label: "Scope", value: "This workspace only" },
  ];

  const suggestions = [
    `Summarise the argument in ${workspace.code}`,
    "Which pages cover this most directly?",
    "Give me a quiz from this workspace",
  ];

  return (
    <div className="grain relative min-h-screen bg-ink text-bone">
      <Nav />

      <main id="main" className="pt-[74px]">
        <section className="relative border-b border-sand/25">
          <div aria-hidden="true" className="section-edge" />

          <Shell className="py-12">
            <a
              href="#/knowledge"
              className="group inline-flex items-center gap-3 font-mono text-[10px] uppercase tracking-[0.26em] text-taupe transition-colors duration-300 hover:text-cream"
            >
              <span
                aria-hidden="true"
                className="inline-block transition-transform duration-500 group-hover:-translate-x-1"
              >
                ←
              </span>
              All workspaces
            </a>

            <p className="mt-6 flex flex-wrap items-center gap-4 font-mono text-[10px] uppercase tracking-[0.26em] text-sand">
              <span>02 / Workspaces</span>
              <span aria-hidden="true" className="h-px w-8 bg-umber" />
              <span>{workspace.code}</span>
            </p>

            <h1 className="mt-6 max-w-[22ch] font-display text-[clamp(2.2rem,4.8vw,3.8rem)] leading-[1.03] tracking-[-0.01em]">
              {workspace.title}
            </h1>

            <p className="mt-5 max-w-[64ch] text-[15px] leading-[1.75] text-taupe">
              {workspace.summary}
            </p>
          </Shell>
        </section>

        <Shell className="grid gap-10 py-12 lg:grid-cols-12 lg:gap-12">
          <aside className="lg:col-span-4">
            <dl className="border-t border-sand/25">
              {facts.map((fact) => (
                <div
                  key={fact.label}
                  className="flex items-baseline justify-between gap-4 border-b border-sand/20 py-4"
                >
                  <dt className="font-mono text-[9px] uppercase tracking-[0.24em] text-taupe">
                    {fact.label}
                  </dt>
                  <dd className="font-display text-lg leading-none text-bone">{fact.value}</dd>
                </div>
              ))}
            </dl>

            <div className="mt-8">
              <div className="flex items-baseline justify-between gap-3">
                <p className="font-mono text-[10px] uppercase tracking-[0.3em] text-sand">
                  Notes
                </p>
                <p className="font-mono text-[9px] uppercase tracking-[0.2em] text-taupe">
                  {notes === null ? "reading…" : `${notes.length} · ${formatBytes(totalBytes)}`}
                </p>
              </div>

              {noteError ? (
                <p className="mt-3 font-mono text-[10px] uppercase leading-relaxed tracking-[0.16em] text-cream/85">
                  {noteError}
                </p>
              ) : null}

              {notes === null ? (
                <p className="mt-3 text-[13px] leading-relaxed text-taupe">Reading the index…</p>
              ) : notes.length === 0 ? (
                <p className="mt-3 text-[13px] leading-relaxed text-taupe">
                  No notes are stored for this workspace yet.
                </p>
              ) : (
                <ul className="mt-3 divide-y divide-sand/20 border-y border-sand/25">
                  {notes.map((note) => (
                    <li
                      key={note.document}
                      className="flex items-start justify-between gap-3 py-3"
                    >
                      <div className="min-w-0">
                        <p className="truncate text-[13px] leading-snug text-bone">
                          {note.label}
                        </p>
                        <p className="mt-1 font-mono text-[9px] uppercase tracking-[0.18em] text-taupe">
                          {note.pages} {note.pages === 1 ? "page" : "pages"} · {note.chunks}{" "}
                          chunks · {formatBytes(note.bytes)}
                        </p>
                      </div>
                      <button
                        type="button"
                        onClick={() => void remove(note)}
                        disabled={deleting === note.document}
                        className="shrink-0 font-mono text-[9px] uppercase tracking-[0.2em] text-taupe transition-colors duration-300 hover:text-cream disabled:cursor-not-allowed disabled:opacity-50"
                      >
                        {deleting === note.document
                          ? "Deleting…"
                          : confirming === note.document
                            ? "Confirm"
                            : "Delete"}
                      </button>
                    </li>
                  ))}
                </ul>
              )}
            </div>

            <div className="mt-6 border-t border-sand/25 pt-5">
              <button
                type="button"
                onClick={() => void removeWorkspace()}
                disabled={deletingWorkspace}
                className="font-mono text-[9px] uppercase tracking-[0.22em] text-taupe transition-colors duration-300 hover:text-cream disabled:cursor-not-allowed disabled:opacity-50"
              >
                {deletingWorkspace
                  ? "Deleting…"
                  : confirmingWorkspace
                    ? "Confirm: delete this workspace"
                    : "Delete this workspace"}
              </button>
              <p className="mt-2 max-w-[44ch] font-mono text-[9px] uppercase leading-relaxed tracking-[0.16em] text-taupe/80">
                {workspaceError ??
                  "Removes every note in it from the database, and the workspace from this browser."}
              </p>
            </div>

            <p className="mt-6 border-l border-sand/50 pl-5 text-[13px] leading-relaxed text-taupe">
              Every answer on this page is read from {documentCount} documents inside{" "}
              {workspace.title}. Nothing outside this workspace is searched, and the hub chat is
              where the subjects are read together.
            </p>

            {others.length > 0 ? (
              <div className="mt-10">
                <p className="font-mono text-[10px] uppercase tracking-[0.3em] text-sand">
                  Other workspaces
                </p>
                <ul className="mt-4 space-y-2">
                  {others.map((item) => (
                    <li key={item.id}>
                      <a
                        href={`#/knowledge/${item.id}`}
                        className="group flex items-center justify-between gap-4 border border-sand/20 px-4 py-3 transition-colors duration-300 hover:border-sand/50 hover:bg-cream/[0.05]"
                      >
                        <span className="min-w-0">
                          <span className="block font-mono text-[9px] uppercase tracking-[0.24em] text-taupe">
                            {item.code}
                          </span>
                          <span className="mt-1 block font-display text-lg leading-tight text-bone">
                            {item.title}
                          </span>
                        </span>
                        <span
                          aria-hidden="true"
                          className="text-cream transition-transform duration-500 group-hover:translate-x-1"
                        >
                          →
                        </span>
                      </a>
                    </li>
                  ))}
                </ul>
              </div>
            ) : null}
          </aside>

          <div className="lg:col-span-8">
            <Reveal delay={0.08}>
              <ChatPanel
                eyebrow="Metacog AI"
                title={workspace.title}
                scope={`Reading only ${workspace.code}, ${documentCount} documents inside this workspace.`}
                messages={chat.messages}
                pending={chat.pending}
                suggestions={suggestions}
                onSend={chat.send}
                className="h-[640px] lg:h-[calc(100vh-120px)] lg:min-h-[560px]"
              />
            </Reveal>
          </div>
        </Shell>
      </main>
    </div>
  );
}

function WorkspaceNotFound() {
  return (
    <div className="grain relative min-h-screen bg-ink text-bone">
      <Nav />

      <main id="main" className="pt-[74px]">
        <Shell className="flex min-h-[60vh] max-w-[720px] flex-col justify-center py-24">
          <p className="font-mono text-[10px] uppercase tracking-[0.3em] text-sand">
            02 / Workspaces
          </p>
          <h1 className="mt-6 font-display text-[clamp(2.2rem,4.6vw,3.6rem)] leading-[1.03]">
            This workspace is not on this browser.
          </h1>
          <p className="mt-6 max-w-[54ch] text-[15px] leading-[1.75] text-taupe">
            Workspaces are kept in this browser, so it may have been created in another one. Return
            to the hub to open a workspace that is here, or add a new subject.
          </p>
          <div className="mt-10">
            <a
              href="#/knowledge"
              className="group inline-flex items-center gap-3 bg-cream px-6 py-3.5 font-mono text-[10px] uppercase tracking-[0.26em] text-ink transition-colors duration-300 hover:bg-linen"
            >
              <span
                aria-hidden="true"
                className="inline-block transition-transform duration-500 group-hover:-translate-x-1"
              >
                ←
              </span>
              All workspaces
            </a>
          </div>
        </Shell>
      </main>
    </div>
  );
}

export function WorkspaceChat({ workspaceId }: { workspaceId: string }) {
  const [workspaces, setWorkspaces] = useWorkspaces();
  const workspace = workspaces.find((item) => item.id === workspaceId);

  if (!workspace) {
    return <WorkspaceNotFound />;
  }

  return (
    <WorkspaceView
      workspace={workspace}
      others={workspaces.filter((item) => item.id !== workspace.id).slice(0, 4)}
      onWorkspaceDeleted={() => {
        const remaining = workspaces.filter((item) => item.id !== workspace.id);
        saveWorkspaces(remaining);
        setWorkspaces(remaining);
        window.location.hash = "#/knowledge";
      }}
      onNoteDeleted={(note) =>
        setWorkspaces((current) =>
          current.map((item) =>
            item.id === workspace.id
              ? {
                  ...item,
                  documents: Math.max(0, item.documents - 1),
                  pages: Math.max(0, item.pages - note.pages),
                }
              : item,
          ),
        )
      }
    />
  );
}
