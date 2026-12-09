import { useEffect, useRef, useState } from "react";
import type { Dispatch, SetStateAction } from "react";
import { API_URL } from "./api";

export type Workspace = {
  id: string;
  title: string;
  code: string;
  summary: string;
  documents: number;
  pages: number;
  opened: string;
  source: string;
};

export type Source = { label: string; page: number };

export type ChatMessage = {
  id: string;
  role: "user" | "ai";
  text: string;
  sources?: Source[];
  /** `false` when the API answered "the notes do not cover this". */
  answered?: boolean;
};

const WORKSPACES_KEY = "metacog.workspaces.v2";

// The v1 key held a sample subject ("Historiography of Empire") that this app
// never reads or migrates. Clear it once so it stops lingering in browsers.
try {
  window.localStorage.removeItem("metacog.workspaces.v1");
} catch {
  // Storage can be unavailable; nothing to do.
}
const CHATS_KEY = "metacog.chats.v2";

function uniqueId() {
  return `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 7)}`;
}

export function slugify(value: string) {
  const slug = value
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "");

  return slug || "workspace";
}

function useStoredState<T>(key: string, initial: T): [T, Dispatch<SetStateAction<T>>] {
  const [value, setValue] = useState<T>(() => {
    try {
      const raw = window.localStorage.getItem(key);
      return raw ? (JSON.parse(raw) as T) : initial;
    } catch {
      return initial;
    }
  });

  useEffect(() => {
    try {
      window.localStorage.setItem(key, JSON.stringify(value));
    } catch {
      // Storage can be unavailable (private mode, quota); the page still works in memory.
    }
  }, [key, value]);

  return [value, setValue];
}

/**
 * The workspace keys that appear in the indexed notes but not in the browser's
 * subject list. These are subjects whose notes survived (in Postgres) but whose
 * title and code this browser has lost, so they can be restored as subjects.
 */
export function missingWorkspaceKeys(notes: Note[], workspaces: Workspace[]): string[] {
  const existing = new Set(workspaces.map((workspace) => workspace.id));
  const keys = new Set<string>();

  for (const note of notes) {
    if (note.workspace) {
      keys.add(note.workspace);
    }
  }

  return [...keys].filter((key) => !existing.has(key));
}

/** Turn a stored workspace key back into a readable subject title. */
export function workspaceKeyTitle(key: string) {
  const tokens = key.split("-").filter(Boolean);

  // The key ends in a short random suffix added when the subject was created;
  // drop it when there is at least one real word before it.
  if (tokens.length > 1) {
    const last = tokens[tokens.length - 1];

    if (last.length >= 4 && last.length <= 6 && /^[a-z0-9]+$/.test(last)) {
      tokens.pop();
    }
  }

  const words = tokens.map((token) => token.charAt(0).toUpperCase() + token.slice(1));

  return words.join(" ") || key;
}

/** Build a subject from an index key, for restoring a lost subject list. */
export function useWorkspaces() {
  return useStoredState<Workspace[]>(WORKSPACES_KEY, []);
}

export function createWorkspaceFromKey(key: string): Workspace {
  const title = workspaceKeyTitle(key);
  const code = title.replace(/\s+/g, "").toUpperCase().slice(0, 12) || key.toUpperCase();

  return {
    id: key,
    title,
    code,
    summary: "Restored from your indexed notes.",
    documents: 0,
    pages: 0,
    opened: "Restored from index",
    source: "restored from index",
  };
}


/**
 * Write the workspace list now, rather than on the next effect.
 *
 * Navigating away in the same tick unmounts the page before ``useStoredState``
 * has flushed, which would leave a just-deleted workspace in storage.
 */
export function saveWorkspaces(workspaces: Workspace[]) {
  try {
    window.localStorage.setItem(WORKSPACES_KEY, JSON.stringify(workspaces));
  } catch {
    // Storage can be unavailable (private mode, quota); the page still works.
  }
}

export function createWorkspace(input: { title: string; code: string; summary: string }): Workspace {
  return {
    id: `${slugify(input.title)}-${Math.random().toString(36).slice(2, 6)}`,
    title: input.title,
    code: input.code,
    summary: input.summary || `A new workspace for ${input.code}. Upload a document to start its index.`,
    documents: 0,
    pages: 0,
    opened: "Just now",
    source: "nothing uploaded yet",
  };
}

/** Words per page used when the note does not say how many pages it has. */
const WORDS_PER_PAGE = 500;

/** How many words a note holds, counted the same way the estimate is. */
export function countWords(text: string) {
  return text.trim().split(/\s+/).filter(Boolean).length;
}

/** Pages a note of this length is worth, never zero for a note that has words. */
export function estimatePages(words: number) {
  return words === 0 ? 0 : Math.max(1, Math.ceil(words / WORDS_PER_PAGE));
}

/**
 * The message to show when the knowledge API answered with something that is
 * not an answer: FastAPI puts a readable sentence in `detail`, and a proxy or a
 * sleeping host may answer with none at all.
 */
async function readError(response: Response) {
  try {
    const body = (await response.json()) as { detail?: unknown };

    if (typeof body.detail === "string" && body.detail.trim()) {
      return body.detail;
    }
  } catch {
    // Not JSON: the status is all we have.
  }

  return `The knowledge API answered ${response.status}. It may not be running.`;
}

export type UploadResult = {
  workspace: string;
  document: string;
  source: string;
  chunks: number;
  pages: number;
  words: number;
  replaced: number;
};

/**
 * Send one note to the API, which reads, chunks and embeds it.
 *
 * A file is uploaded as its own bytes so the server can read a PDF page by
 * page; pasted text is sent as UTF-8 with `kind=text`. Nothing is extracted in
 * the browser: the index the chat answers from is the server's, so the text
 * that is searched is the text that was stored.
 */
export async function uploadNote(input: {
  workspaceId: string;
  file?: File | null;
  text?: string;
}): Promise<UploadResult> {
  const { workspaceId, file } = input;
  const text = input.text ?? "";

  if (!file && !text.trim()) {
    throw new Error("Paste the note or choose a file first.");
  }

  const query = new URLSearchParams({
    filename: file ? file.name : "pasted note.txt",
    workspace: workspaceId,
    kind: file ? "file" : "text",
  });

  const response = await fetch(`${API_URL}/knowledge/upload?${query.toString()}`, {
    method: "POST",
    headers: { "content-type": file?.type || "text/plain; charset=utf-8" },
    body: file ?? new Blob([text], { type: "text/plain; charset=utf-8" }),
  });

  if (!response.ok) {
    throw new Error(await readError(response));
  }

  return (await response.json()) as UploadResult;
}

/**
 * Ask the hub a question, optionally inside one workspace.
 *
 * The answer comes from the notes that were uploaded and indexed; the sources
 * are the ones the API actually cited, so the page numbers are the note's own.
 * A non-2xx response becomes an error the caller shows, never a made-up answer.
 */
export async function askKnowledge(
  question: string,
  workspaceId?: string,
): Promise<{ text: string; sources: Source[]; answered: boolean }> {
  const response = await fetch(`${API_URL}/knowledge/ask`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ question, workspace: workspaceId ?? null }),
  });

  if (!response.ok) {
    throw new Error(await readError(response));
  }

  const answer = (await response.json()) as {
    answer: string;
    answered_from_context: boolean;
    sources?: { label: string; page: number }[];
  };

  return {
    text: answer.answer,
    sources: (answer.sources ?? []).map((source) => ({
      label: source.label,
      page: source.page,
    })),
    answered: answer.answered_from_context,
  };
}

/** One note stored in the index, as the API reports it. */
export type Note = {
  document: string;
  label: string;
  workspace: string | null;
  pages: number;
  chunks: number;
  bytes: number;
  uploaded: string;
};

/** A byte count as a short human string, e.g. `2.1 MB`. */
export function formatBytes(bytes: number) {
  if (bytes < 1024) {
    return `${bytes} B`;
  }

  const kb = bytes / 1024;

  if (kb < 1024) {
    return `${kb < 10 ? kb.toFixed(1) : Math.round(kb)} KB`;
  }

  const mb = kb / 1024;

  return `${mb < 10 ? mb.toFixed(1) : Math.round(mb)} MB`;
}

/**
 * The notes one workspace holds, or every note in the hub when no workspace is
 * given, with the space each one occupies.
 */
export async function listNotes(workspaceId?: string): Promise<Note[]> {
  const query = new URLSearchParams(
    workspaceId ? { workspace: workspaceId } : {},
  );
  const path = query.size > 0 ? `?${query.toString()}` : "";
  const response = await fetch(`${API_URL}/knowledge/documents${path}`);

  if (!response.ok) {
    throw new Error(await readError(response));
  }

  return (await response.json()) as Note[];
}

/** Remove one note from the index; resolves with how many chunks went with it. */
export async function deleteNote(document: string) {
  const query = new URLSearchParams({ document });
  const response = await fetch(
    `${API_URL}/knowledge/documents/delete?${query.toString()}`,
    { method: "POST" },
  );

  if (!response.ok) {
    throw new Error(await readError(response));
  }

  return (await response.json()) as { document: string; chunks: number };
}

/** Remove a whole workspace from the index: its notes, their chunks and the row. */
export async function deleteWorkspace(workspaceId: string) {
  const query = new URLSearchParams({ workspace: workspaceId });
  const response = await fetch(
    `${API_URL}/knowledge/workspaces/delete?${query.toString()}`,
    { method: "POST" },
  );

  if (!response.ok) {
    throw new Error(await readError(response));
  }

  return (await response.json()) as {
    workspace: string;
    documents: number;
    chunks: number;
    bytes: number;
  };
}

/** One workspace with a note added to its index: one more document, its pages counted. */
export function addNote(
  workspace: Workspace,
  note: { source: string; words: number; pages?: number },
): Workspace {
  return {
    ...workspace,
    documents: workspace.documents + 1,
    pages: workspace.pages + (note.pages ?? estimatePages(note.words)),
    opened: "Just now",
    source: note.source,
  };
}

export function hubGreeting(workspaces: Workspace[]): ChatMessage {
  const documents = workspaces.reduce((total, workspace) => total + workspace.documents, 0);

  if (workspaces.length === 0) {
    return {
      id: "greeting",
      role: "ai",
      text: "No workspaces yet. Add a subject on the left, upload a document to it, and this chat will read across everything at once.",
    };
  }

  return {
    id: "greeting",
    role: "ai",
    text: `Everything you have uploaded is indexed: ${workspaces.length} ${
      workspaces.length === 1 ? "workspace" : "workspaces"
    }, ${documents} documents. Ask here and I will read across all of them, then name the subject and the page.`,
  };
}

export function workspaceGreeting(workspace: Workspace): ChatMessage {
  if (workspace.documents === 0) {
    return {
      id: "greeting",
      role: "ai",
      text: `Nothing has been uploaded to ${workspace.title} yet, so there is nothing for me to read. Add a document and every answer on this page will stay inside it.`,
    };
  }

  return {
    id: "greeting",
    role: "ai",
    text: `This chat reads only ${workspace.title}: ${workspace.documents} documents, ${workspace.pages} pages. Ask anything from ${workspace.code} and the answer will name its document and page.`,
  };
}

/**
 * One chat, answered by the knowledge API.
 *
 * `reply` is the API call: it resolves with the answer and the sources it
 * cited, or rejects with a message to show. A rejection becomes an assistant
 * message carrying the reason, so a backend that is down, out of embeddings or
 * missing its provider key reads as exactly that instead of as an answer.
 */
export function useChat(
  scopeKey: string,
  greeting: ChatMessage,
  reply: (question: string) => Promise<{ text: string; sources: Source[]; answered?: boolean }>,
) {
  const [store, setStore] = useStoredState<Record<string, ChatMessage[]>>(CHATS_KEY, {});
  const [pending, setPending] = useState(false);
  const replyRef = useRef(reply);
  replyRef.current = reply;

  const messages = [greeting, ...(store[scopeKey] ?? [])];

  const append = (message: ChatMessage) => {
    setStore((previous) => ({
      ...previous,
      [scopeKey]: [...(previous[scopeKey] ?? []), message],
    }));
  };

  const send = async (raw: string) => {
    const text = raw.trim();

    if (!text || pending) {
      return;
    }

    append({ id: uniqueId(), role: "user", text });
    setPending(true);

    try {
      const answer = await replyRef.current(text);

      append({
        id: uniqueId(),
        role: "ai",
        text: answer.text,
        sources: answer.sources,
        answered: answer.answered,
      });
    } catch (error) {
      append({
        id: uniqueId(),
        role: "ai",
        text:
          error instanceof Error
            ? error.message
            : "The knowledge API could not be reached, so nothing was answered.",
        sources: [],
      });
    } finally {
      setPending(false);
    }
  };

  return { messages, pending, send };
}
