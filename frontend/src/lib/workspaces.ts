import { useEffect, useRef, useState } from "react";
import type { Dispatch, SetStateAction } from "react";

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
};

const WORKSPACES_KEY = "metacog.workspaces.v1";
const CHATS_KEY = "metacog.chats.v1";

const SEED_WORKSPACES: Workspace[] = [
  {
    id: "historiography-of-empire",
    title: "Historiography of Empire",
    code: "HIST 214",
    summary: "How four schools read the same imperial archive, and where their accounts part.",
    documents: 12,
    pages: 486,
    opened: "2 days ago",
    source: "imperial-archive.pdf",
  },
  {
    id: "constitutional-law",
    title: "Constitutional Law",
    code: "LAW 302",
    summary: "Case law on executive power, from the early cases to the modern deference doctrine.",
    documents: 9,
    pages: 631,
    opened: "Yesterday",
    source: "executive-power-cases.pdf",
  },
  {
    id: "cognitive-neuroscience",
    title: "Cognitive Neuroscience",
    code: "NEURO 118",
    summary: "Encoding, consolidation and retrieval, read from the primary literature.",
    documents: 15,
    pages: 712,
    opened: "4 hours ago",
    source: "memory-systems.pdf",
  },
  {
    id: "statistics-for-decisions",
    title: "Statistics for Decisions",
    code: "STAT 240",
    summary: "Inference under uncertainty: what a confidence interval does and does not say.",
    documents: 7,
    pages: 318,
    opened: "Last week",
    source: "inference-notes.pdf",
  },
  {
    id: "modernist-literature",
    title: "Modernist Literature",
    code: "ENG 205",
    summary: "The interior monologue from James through Woolf, with its critics alongside.",
    documents: 11,
    pages: 404,
    opened: "3 weeks ago",
    source: "interior-monologue.pdf",
  },
];

function digest(value: string) {
  let hash = 0;

  for (let index = 0; index < value.length; index += 1) {
    hash = (hash * 31 + value.charCodeAt(index)) % 9973;
  }

  return hash;
}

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

export function useWorkspaces() {
  return useStoredState<Workspace[]>(WORKSPACES_KEY, SEED_WORKSPACES);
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

/** The note files the browser itself can read: anything else is not parsed here. */
const NOTE_FILE = /\.(txt|md|markdown)$/i;

/** Words per page used to estimate a note's length; a real index measures the pages. */
const WORDS_PER_PAGE = 500;

export type NoteDraft = { source: string; text: string };

/** How many words a note holds, counted the same way the estimate is. */
export function countWords(text: string) {
  return text.trim().split(/\s+/).filter(Boolean).length;
}

/** Pages a note of this length is worth, never zero for a note that has words. */
export function estimatePages(words: number) {
  return words === 0 ? 0 : Math.max(1, Math.ceil(words / WORDS_PER_PAGE));
}

/**
 * A pasted or uploaded note as text.
 *
 * Only `.txt` and `.md` are read: PDF and Word pages are not parsed in the
 * browser, so a note is never a guess at what a binary file might say.
 */
export async function readNote(file: File): Promise<NoteDraft> {
  if (!NOTE_FILE.test(file.name)) {
    throw new Error("Only .txt and .md notes can be read here. Paste the text instead.");
  }

  if (file.size > 1_000_000) {
    throw new Error("That note is larger than 1 MB. Upload it in smaller parts.");
  }

  return { source: file.name, text: await file.text() };
}

/** One workspace with a note added to its index: one more document, its pages counted. */
export function addNote(workspace: Workspace, note: { source: string; words: number }): Workspace {
  return {
    ...workspace,
    documents: workspace.documents + 1,
    pages: workspace.pages + estimatePages(note.words),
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

export function workspaceReply(
  workspace: Workspace,
  question: string,
): { text: string; sources: Source[] } {
  if (workspace.documents === 0) {
    return {
      text: `I cannot answer from ${workspace.title} yet because nothing has been uploaded to it. Once a document is in, this chat will read only that workspace.`,
      sources: [],
    };
  }

  const page = 14 + (digest(question) % 180);

  return {
    text: `The passage that answers this is page ${page} of ${workspace.source}. It states the point directly, and the paragraph after it gives the qualification most summaries leave out. Nothing outside ${workspace.title} was searched.`,
    sources: [{ label: `${workspace.code} · ${workspace.source}`, page }],
  };
}

export function hubReply(
  workspaces: Workspace[],
  question: string,
): { text: string; sources: Source[] } {
  const readable = workspaces.filter((workspace) => workspace.documents > 0);

  if (readable.length === 0) {
    return {
      text: "There is nothing indexed yet. Add a subject and upload a document, and I will start reading across all of your workspaces.",
      sources: [],
    };
  }

  const seed = digest(question);
  const first = readable[seed % readable.length]!;

  if (readable.length === 1) {
    return workspaceReply(first, question);
  }

  const second = readable[(seed + 1) % readable.length]!;
  const firstPage = 14 + (seed % 180);
  const secondPage = 14 + ((seed * 7 + 31) % 180);

  return {
    text: `${readable.length} workspaces were searched for this. ${first.title} answers it first, on page ${firstPage} of ${first.source}. ${second.title} is worth reading immediately after, because it reaches the opposite conclusion on page ${secondPage} of ${second.source}. Passages that only mention the question were dropped.`,
    sources: [
      { label: `${first.code} · ${first.source}`, page: firstPage },
      { label: `${second.code} · ${second.source}`, page: secondPage },
    ],
  };
}

export function useChat(
  scopeKey: string,
  greeting: ChatMessage,
  reply: (question: string) => { text: string; sources: Source[] },
) {
  const [store, setStore] = useStoredState<Record<string, ChatMessage[]>>(CHATS_KEY, {});
  const [pending, setPending] = useState(false);
  const timer = useRef<number | null>(null);
  const replyRef = useRef(reply);
  replyRef.current = reply;

  useEffect(
    () => () => {
      if (timer.current !== null) {
        window.clearTimeout(timer.current);
      }
    },
    [],
  );

  const messages = [greeting, ...(store[scopeKey] ?? [])];

  const send = (raw: string) => {
    const text = raw.trim();

    if (!text || pending) {
      return;
    }

    const question: ChatMessage = { id: uniqueId(), role: "user", text };

    setStore((previous) => ({
      ...previous,
      [scopeKey]: [...(previous[scopeKey] ?? []), question],
    }));
    setPending(true);

    timer.current = window.setTimeout(() => {
      const answer = replyRef.current(text);
      const response: ChatMessage = {
        id: uniqueId(),
        role: "ai",
        text: answer.text,
        sources: answer.sources,
      };

      setStore((previous) => ({
        ...previous,
        [scopeKey]: [...(previous[scopeKey] ?? []), response],
      }));
      setPending(false);
      timer.current = null;
    }, 950);
  };

  return { messages, pending, send };
}
