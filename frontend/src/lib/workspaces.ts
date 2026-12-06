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

/** Plain-text notes: read straight from the file. */
const NOTE_TEXT_FILE = /\.(txt|md|markdown)$/i;

/** PDF notes: the page text is extracted here, in the browser. */
const NOTE_PDF_FILE = /\.pdf$/i;

/** The reading the hub accepts, the same limit the interview studio uses. */
const NOTE_MAX_BYTES = 10 * 1024 * 1024;

/** Words per page used when the file does not say how many pages it has. */
const WORDS_PER_PAGE = 500;

export type NoteDraft = {
  source: string;
  text: string;
  /** The PDF's own page count, when it has one; otherwise the words decide. */
  pages?: number;
};

/** How many words a note holds, counted the same way the estimate is. */
export function countWords(text: string) {
  return text.trim().split(/\s+/).filter(Boolean).length;
}

/** Pages a note of this length is worth, never zero for a note that has words. */
export function estimatePages(words: number) {
  return words === 0 ? 0 : Math.max(1, Math.ceil(words / WORDS_PER_PAGE));
}

/**
 * The text of every page of a PDF, via PDF.js.
 *
 * PDF.js is imported only when a PDF is actually chosen, so the reader is a
 * separate chunk the hub does not pay for until it is used. A scanned PDF has
 * no text to extract, which is reported rather than counted as a note.
 */
async function readPdfNote(file: File): Promise<NoteDraft> {
  let pdfjs: typeof import("pdfjs-dist");

  try {
    pdfjs = await import("pdfjs-dist");
    const worker = await import("pdfjs-dist/build/pdf.worker.min.mjs?url");

    pdfjs.GlobalWorkerOptions.workerSrc = worker.default;
  } catch {
    throw new Error(
      "The PDF reader could not be loaded. Reload the page and try again, or paste the text.",
    );
  }

  const data = new Uint8Array(await file.arrayBuffer());
  const task = pdfjs.getDocument({ data });
  let reading: Awaited<typeof task.promise>;

  try {
    reading = await task.promise;
  } catch (error) {
    await task.destroy().catch(() => undefined);
    const name = (error as { name?: string } | null)?.name;

    throw new Error(
      name === "PasswordException"
        ? "That PDF is password protected. Remove the password and upload it again."
        : "That PDF could not be opened. Export it again, or paste the text.",
    );
  }

  try {
    const pages: string[] = [];

    for (let index = 1; index <= reading.numPages; index += 1) {
      const page = await reading.getPage(index);
      const content = await page.getTextContent();
      const text = content.items
        .map((item) => ("str" in item ? item.str : " "))
        .join(" ")
        .replace(/\s+/g, " ")
        .trim();

      pages.push(text);
    }

    return {
      source: file.name,
      text: pages.filter(Boolean).join("\n\n"),
      pages: reading.numPages,
    };
  } finally {
    // The loading task owns the worker: destroying it releases the PDF too.
    await task.destroy().catch(() => undefined);
  }
}

/**
 * A pasted or uploaded note as text.
 *
 * `.txt`, `.md` and `.pdf` are read here. A PDF's page text is extracted by
 * PDF.js, so the note is always what the file actually says — and its page
 * count is the file's own rather than an estimate from the word count.
 */
export async function readNote(file: File): Promise<NoteDraft> {
  if (file.size > NOTE_MAX_BYTES) {
    throw new Error(
      `That note is larger than ${NOTE_MAX_BYTES / (1024 * 1024)} MB. Upload it in smaller parts.`,
    );
  }

  if (NOTE_PDF_FILE.test(file.name) || file.type === "application/pdf") {
    return readPdfNote(file);
  }

  if (!NOTE_TEXT_FILE.test(file.name)) {
    throw new Error("Only .txt, .md and .pdf notes can be read here. Paste the text instead.");
  }

  return { source: file.name, text: await file.text() };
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
