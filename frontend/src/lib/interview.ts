import { API_URL } from "./api";

export type ItemKind = "subject" | "skill";

/** The heading a résumé line was read under (`app/resume.py`). */
export type ResumeSection =
  | "summary"
  | "experience"
  | "projects"
  | "education"
  | "skills"
  | "subjects"
  | "other";

export type ResumeItem = {
  id: string;
  label: string;
  kind: ItemKind;
  /** The section the line was listed under, when the résumé had one. */
  section?: ResumeSection;
  /** The bullets beneath an experience or project entry. */
  detail?: string;
};

export type ResumeReading = {
  source: string;
  items: ResumeItem[];
  note: string;
};

/**
 * What one interview is built from. Every part is optional, but at least one
 * of them has to be there: a résumé, a role, a subject, or any combination.
 */
export type InterviewFocus = {
  resume: { source: string; items: ResumeItem[] } | null;
  role: string | null;
  subject: string | null;
};

export type InterviewQuestion = {
  id: string;
  text: string;
  focus: string;
  /**
   * Set only on a question the interview asked because of an answer: it is
   * inserted right after that answer, and the loop steps into it.
   */
  followup?: boolean;
};

export const ROLES = [
  "Software engineer",
  "Backend engineer",
  "Data analyst",
  "Product manager",
  "Research assistant",
  "Designer",
  "Consultant",
];

export const SUBJECTS = [
  "Systems design",
  "Data structures & algorithms",
  "Statistics & inference",
  "Product sense",
  "Behavioural",
  "Domain depth",
];

/** How many questions a loop holds by default, and the bounds it may take. */
export const DEFAULT_QUESTIONS = 6;
export const MIN_QUESTIONS = 3;
export const MAX_QUESTIONS = 8;

const REQUEST_TIMEOUT = 40000;
const RESUME_TIMEOUT = 30000;

const HEADING =
  /^(skills?|technical skills?|core skills?|technologies|subjects?|coursework|projects?|selected projects?|experience|research|education|awards?)\b/i;

const TEXT_FILE = /\.(txt|md|markdown)$/i;

function kindFor(heading: string): ItemKind {
  return /skill|technolog/i.test(heading) ? "skill" : "subject";
}

function sectionFor(heading: string): ResumeSection {
  const lower = heading.toLowerCase();

  if (/project|research/.test(lower)) {
    return "projects";
  }

  if (/experience|employment/.test(lower)) {
    return "experience";
  }

  if (/education/.test(lower)) {
    return "education";
  }

  if (/course|subject/.test(lower)) {
    return "subjects";
  }

  return /skill|technolog/.test(lower) ? "skills" : "other";
}

function splitEntries(line: string): string[] {
  return line
    .replace(/^[-–—•*]\s*/, "")
    .split(/[,;|·]|\s{2,}|\s+\/\s+/)
    .map((value) => value.trim().replace(/[.;]$/, ""))
    .filter((value) => value.length > 2 && value.length <= 48);
}

/**
 * The local reader, used only when the API is not running: it keeps the lines
 * under each heading, so the questions still name what the candidate listed.
 */
function parseResumeText(text: string): ResumeItem[] {
  const items: ResumeItem[] = [];
  let current: ItemKind = "subject";
  let section: ResumeSection = "other";

  text.split(/\r?\n/).forEach((raw) => {
    const line = raw.trim();

    if (!line) {
      return;
    }

    if (line.length <= 32 && HEADING.test(line)) {
      current = kindFor(line);
      section = sectionFor(line);
      return;
    }

    const heading = line.match(/^([^:]{2,30}):\s*(.*)$/);

    if (heading && HEADING.test(heading[1]!)) {
      current = kindFor(heading[1]!);
      section = sectionFor(heading[1]!);
    }

    const body = heading && HEADING.test(heading[1]!) ? heading[2]! : line;

    splitEntries(body).forEach((part) => {
      if (items.length >= 14) {
        return;
      }

      if (items.some((item) => item.label.toLowerCase() === part.toLowerCase())) {
        return;
      }

      items.push({
        id: `item-${items.length + 1}`,
        label: part,
        kind: current,
        section,
      });
    });
  });

  return items;
}

function parseReading(value: unknown, file: File): ResumeReading | null {
  if (!value || typeof value !== "object") {
    return null;
  }

  const { source, items, note } = value as {
    source?: unknown;
    items?: unknown;
    note?: unknown;
  };

  if (!Array.isArray(items)) {
    return null;
  }

  const rows: ResumeItem[] = [];

  items.forEach((row) => {
    if (!row || typeof row !== "object") {
      return;
    }

    const { label, kind, section, detail } = row as {
      label?: unknown;
      kind?: unknown;
      section?: unknown;
      detail?: unknown;
    };

    if (typeof label !== "string" || label.trim().length < 2) {
      return;
    }

    rows.push({
      id: `item-${rows.length + 1}`,
      label: label.trim(),
      kind: kind === "skill" ? "skill" : "subject",
      section: typeof section === "string" ? (section as ResumeSection) : "other",
      detail: typeof detail === "string" && detail.trim() ? detail.trim() : undefined,
    });
  });

  return {
    source: typeof source === "string" && source.trim() ? source.trim() : file.name,
    items: rows,
    note:
      typeof note === "string" && note.trim()
        ? note.trim()
        : `Read ${rows.length} lines from your résumé.`,
  };
}

/**
 * The résumé's own lines, read by the API (PDF, Word and text alike), so the
 * questions are about the projects and employers that are actually on it.
 *
 * When the API is not running a text résumé is still read here, but a PDF or a
 * Word file is reported as unreadable rather than replaced by a sample outline:
 * an interview built from somebody else's projects is worse than none.
 */
export async function readResume(file: File): Promise<ResumeReading> {
  const controller = new AbortController();
  const timer = window.setTimeout(() => controller.abort(), RESUME_TIMEOUT);

  try {
    const response = await fetch(
      `${API_URL}/interview/resume?filename=${encodeURIComponent(file.name)}`,
      {
        method: "POST",
        headers: { "Content-Type": file.type || "application/octet-stream" },
        body: file,
        signal: controller.signal,
      },
    );

    if (response.ok) {
      const reading = parseReading(await response.json(), file);

      if (reading) {
        return reading;
      }
    } else {
      const failure = (await response.json().catch(() => null)) as {
        detail?: unknown;
      } | null;

      if (typeof failure?.detail === "string" && failure.detail.trim()) {
        throw new Error(failure.detail.trim());
      }
    }
  } catch (error) {
    if (error instanceof Error && error.message && !/abort/i.test(error.message)) {
      throw error;
    }
  } finally {
    window.clearTimeout(timer);
  }

  if (TEXT_FILE.test(file.name) && file.size <= 1_000_000) {
    const items = parseResumeText(await file.text());

    return {
      source: file.name,
      items,
      note:
        items.length > 0
          ? "The API is not running, so this was read here: only the lines under your headings are used. Start the backend to read the bullets of each entry too."
          : "The API is not running, and no skills or subject headings were found in that text. Start the backend to read it properly.",
    };
  }

  return {
    source: file.name,
    items: [],
    note: "The API is not running, so this file could not be read. Start the backend, then upload the résumé again — questions are built from its own projects and experience.",
  };
}

/** The one-line description of what the loop is built from. */
export function focusSummary(focus: InterviewFocus): string {
  const parts: string[] = [];

  if (focus.resume) {
    parts.push(`Résumé · ${focus.resume.items.length} items`);
  }

  if (focus.role) {
    parts.push(focus.role);
  }

  if (focus.subject) {
    parts.push(focus.subject);
  }

  return parts.join(" · ") || "Interview";
}

const RESUME_MOVES = [
  "what did you do there, in your own words",
  "which tools did you use there",
  "what part did you own, and what part did the team own",
  "what was the hardest part, and how did you get past it",
  "what did you learn there that you still use",
  "what would you do differently now",
];

function trim(text: string, limit: number): string {
  const value = text.replace(/\s+/g, " ").trim();

  if (value.length <= limit) {
    return value;
  }

  const cut = value.slice(0, limit);
  const space = cut.lastIndexOf(" ");

  return `${space > 40 ? cut.slice(0, space) : cut}…`;
}

/** A question per résumé entry, opening on what that entry's bullets say. */
function resumePool(focus: InterviewFocus): InterviewQuestion[] {
  const items = (focus.resume?.items ?? []).filter(
    (item) => item.section !== "summary",
  );
  const subject = focus.subject ? focus.subject.toLowerCase() : null;
  const pool: InterviewQuestion[] = [];

  for (let index = 0; index < 6 && items.length > 0; index += 1) {
    const item = items[index % items.length]!;
    const move =
      RESUME_MOVES[Math.floor(index / items.length) % RESUME_MOVES.length]!;
    const lead = subject ? `${item.label}, in ${subject}` : item.label;
    const evidence = item.detail
      ? ` — you wrote "${trim(item.detail, 120)}".`
      : ":";

    pool.push({
      id: `resume-${index + 1}`,
      focus: item.label,
      text: `On ${lead}${evidence} ${move}?`,
    });
  }

  return pool;
}

function subjectPool(focus: InterviewFocus): InterviewQuestion[] {
  const subject = focus.subject;

  if (!subject) {
    return [];
  }

  const lower = subject.toLowerCase();
  const role = focus.role ? focus.role.toLowerCase() : null;

  const texts = [
    `What first got you interested in ${lower}?`,
    role
      ? `How do you use ${lower} in your work as a ${role}?`
      : `How do you use ${lower} in your own work?`,
    `How do you usually study or practise ${lower}?`,
    `Tell me about a ${lower} problem you worked on recently, in your own words.`,
  ];

  return texts.map((text, index) => ({
    id: `subject-${index + 1}`,
    focus: subject,
    text,
  }));
}

function rolePool(focus: InterviewFocus): InterviewQuestion[] {
  const role = focus.role;

  if (!role) {
    return [];
  }

  const lower = role.toLowerCase();

  const texts = [
    `What tools and stack do you use most as a ${lower}, and why those?`,
    `Walk me through how you start a typical piece of work as a ${lower}.`,
    `How do you check your own work before you hand it over?`,
    `Which part of the job do you enjoy most, and which part is hardest?`,
  ];

  return texts.map((text, index) => ({
    id: `role-${index + 1}`,
    focus: role,
    text,
  }));
}

/**
 * The first question of every interview: Metacog introduces itself and asks the
 * candidate to introduce themselves. It is fixed here rather than planned by
 * the model, so it opens the same way every time.
 */
export function introductionQuestion(focus: InterviewFocus): InterviewQuestion {
  const parts: string[] = [];

  if (focus.role) {
    parts.push(`the ${focus.role} role`);
  }

  if (focus.subject) {
    parts.push(focus.subject.toLowerCase());
  }

  const about = parts.length > 0 ? ` You are sitting for ${parts.join(" in ")}.` : "";
  const resume = focus.resume ? " I have your résumé in front of me." : "";

  return {
    id: "intro",
    focus: "Introduction",
    text: `Hi, I'm Metacog AI, and I'll be your interviewer today.${about}${resume} To start, introduce yourself — your name, and the work you do.`,
  };
}

function openingQuestion(focus: InterviewFocus): InterviewQuestion {
  const role = focus.role?.toLowerCase() ?? null;
  const subject = focus.subject?.toLowerCase() ?? null;
  const named =
    focus.resume?.items.find((item) => item.detail) ?? focus.resume?.items[0];

  if (named) {
    return {
      id: "opening",
      focus: named.label,
      text: `Let's start with ${named.label}. What did you do there, in your own words?`,
    };
  }

  if (role) {
    return {
      id: "opening",
      focus: "Your work",
      text: `What kind of work do you do as a ${role}?`,
    };
  }

  return {
    id: "opening",
    focus: focus.subject ?? "Open",
    text: `What first got you interested in ${subject}?`,
  };
}

function closingQuestion(focus: InterviewFocus): InterviewQuestion {
  return focus.resume
    ? {
        id: "closing",
        focus: "Gaps",
        text: "Name a gap in this résumé. Why is it there, and what closes it?",
      }
    : {
        id: "closing",
        focus: "Feedback",
        text: "If I asked your last team for your weakest habit, what would they say?",
      };
}

/**
 * The template loop, used when the API is unavailable. Rounds take one question
 * from each part that is in scope, so a résumé-and-subject loop alternates the
 * two instead of asking about one of them twice in a row.
 */
export function buildQuestions(
  focus: InterviewFocus,
  count: number = DEFAULT_QUESTIONS,
): InterviewQuestion[] {
  const total = Math.max(
    MIN_QUESTIONS,
    Math.min(MAX_QUESTIONS, Math.round(count)),
  );
  const first = openingQuestion(focus);
  const pools = [resumePool(focus), subjectPool(focus), rolePool(focus)].filter(
    (pool) => pool.length > 0,
  );
  const room = total - 2;
  const body: InterviewQuestion[] = [];
  const seen = new Set([first.text.toLowerCase()]);

  for (let round = 0; body.length < room; round += 1) {
    let added = false;

    for (const pool of pools) {
      const candidate = pool[round];

      if (!candidate || body.length >= room) {
        continue;
      }

      const key = candidate.text.toLowerCase();

      if (seen.has(key)) {
        continue;
      }

      seen.add(key);
      body.push(candidate);
      added = true;
    }

    if (!added) {
      break;
    }
  }

  return [first, ...body, closingQuestion(focus)]
    .slice(0, total)
    .map((question, index) => ({
      id: `q${index + 1}`,
      focus: question.focus,
      text: question.text,
    }));
}

function parseQuestions(value: unknown): InterviewQuestion[] | null {
  if (!value || typeof value !== "object") {
    return null;
  }

  const rows = (value as { questions?: unknown }).questions;

  if (!Array.isArray(rows)) {
    return null;
  }

  const questions: InterviewQuestion[] = [];

  rows.forEach((row) => {
    if (!row || typeof row !== "object") {
      return;
    }

    const { id, text, focus } = row as {
      id?: unknown;
      text?: unknown;
      focus?: unknown;
    };

    if (typeof text !== "string" || text.trim().length < 12) {
      return;
    }

    questions.push({
      id: typeof id === "string" && id.trim() ? id.trim() : `q${questions.length + 1}`,
      text: text.trim(),
      focus: typeof focus === "string" && focus.trim() ? focus.trim() : "Interview",
    });
  });

  return questions.length > 0 ? questions.slice(0, MAX_QUESTIONS) : null;
}

/**
 * The questions the API plans for this focus, or `null` when the API is not
 * running, refuses the request or returns something unusable. The caller falls
 * back to `buildQuestions`, so an interview always starts.
 */
export async function requestQuestions(
  focus: InterviewFocus,
  count: number = DEFAULT_QUESTIONS,
): Promise<InterviewQuestion[] | null> {
  const controller = new AbortController();
  const timer = window.setTimeout(() => controller.abort(), REQUEST_TIMEOUT);

  try {
    const response = await fetch(`${API_URL}/interview/questions`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        resume: focus.resume
          ? {
              source: focus.resume.source,
              items: focus.resume.items.map((item) => ({
                label: item.label,
                kind: item.kind,
                section: item.section ?? "other",
                detail: item.detail ?? null,
              })),
            }
          : null,
        role: focus.role,
        subject: focus.subject,
        questions: Math.max(
          MIN_QUESTIONS,
          Math.min(MAX_QUESTIONS, Math.round(count)),
        ),
      }),
      signal: controller.signal,
    });

    if (!response.ok) {
      return null;
    }

    return parseQuestions(await response.json());
  } catch {
    return null;
  } finally {
    window.clearTimeout(timer);
  }
}
