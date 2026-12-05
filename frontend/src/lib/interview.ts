export type ItemKind = "subject" | "skill";

export type ResumeItem = {
  id: string;
  label: string;
  kind: ItemKind;
};

export type ResumeReading = {
  source: string;
  items: ResumeItem[];
  note: string;
};

export type InterviewPlan =
  | {
      mode: "resume";
      source: string;
      scope: "whole" | "selected";
      items: ResumeItem[];
    }
  | {
      mode: "role";
      role: string;
      subject: string;
    };

export type InterviewQuestion = {
  id: string;
  text: string;
  focus: string;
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

const DEMO_ITEMS: ResumeItem[] = [
  { id: "item-1", label: "Distributed systems", kind: "subject" },
  { id: "item-2", label: "Databases & indexing", kind: "skill" },
  { id: "item-3", label: "Applied machine learning", kind: "subject" },
  { id: "item-4", label: "Coursework: algorithms", kind: "subject" },
  { id: "item-5", label: "Research: caching under load", kind: "subject" },
  { id: "item-6", label: "TypeScript & Node", kind: "skill" },
  { id: "item-7", label: "Mentoring junior engineers", kind: "skill" },
  { id: "item-8", label: "Systems design interviews", kind: "skill" },
];

const HEADING =
  /^(skills?|technical skills?|core skills?|technologies|subjects?|coursework|projects?|selected projects?|experience|research|education|awards?)\b/i;

const TEXT_FILE = /\.(txt|md|markdown|csv)$/i;

function kindFor(heading: string): ItemKind {
  return /skill|technolog/i.test(heading) ? "skill" : "subject";
}

function splitEntries(line: string): string[] {
  return line
    .replace(/^[-–—•*]\s*/, "")
    .split(/[,;|·]|\s{2,}|\s+\/\s+/)
    .map((value) => value.trim().replace(/[.;]$/, ""))
    .filter((value) => value.length > 2 && value.length <= 48);
}

function parseResumeText(text: string): ResumeItem[] {
  const items: ResumeItem[] = [];
  let current: ItemKind | null = null;

  text.split(/\r?\n/).forEach((raw) => {
    const line = raw.trim();

    if (!line) {
      return;
    }

    if (line.length <= 32 && HEADING.test(line)) {
      current = kindFor(line);
      return;
    }

    splitEntries(line).forEach((part) => {
      if (items.length >= 14) {
        return;
      }

      if (items.some((item) => item.label.toLowerCase() === part.toLowerCase())) {
        return;
      }

      items.push({
        id: `item-${items.length + 1}`,
        label: part,
        kind: current ?? "subject",
      });
    });
  });

  return items;
}

export async function readResume(file: File): Promise<ResumeReading> {
  if (TEXT_FILE.test(file.name) && file.size <= 1_000_000) {
    const items = parseResumeText(await file.text());

    if (items.length > 0) {
      return {
        source: file.name,
        items,
        note: "Read from the text of your résumé. Untick anything you would not want asked about.",
      };
    }

    return {
      source: file.name,
      items: DEMO_ITEMS,
      note: "No skills or subject headings were found in that text, so a sample outline is shown. Untick anything you would not want asked about.",
    };
  }

  return {
    source: file.name,
    items: DEMO_ITEMS,
    note: "PDF and Word pages are not parsed in the browser yet, so this is a sample outline of a typical résumé. Tick what you want covered — or upload a .txt or .md copy to read your own.",
  };
}

export function planSummary(plan: InterviewPlan): string {
  if (plan.mode === "role") {
    return `${plan.role} · ${plan.subject}`;
  }

  return plan.scope === "whole"
    ? "Résumé · whole résumé"
    : `Résumé · ${plan.items.length} selected`;
}

export function buildQuestions(plan: InterviewPlan): InterviewQuestion[] {
  if (plan.mode === "role") {
    const role = plan.role;
    const lowerRole = role.toLowerCase();
    const lowerSubject = plan.subject.toLowerCase();

    return [
      {
        id: "q0",
        focus: "Positioning",
        text: `We have twenty minutes. Start with the work you have done as a ${lowerRole} — what did you actually own?`,
      },
      {
        id: "q1",
        focus: plan.subject,
        text: `Pick one ${lowerSubject} decision you got wrong. What did it teach you?`,
      },
      {
        id: "q2",
        focus: plan.subject,
        text: `Describe the last ${lowerSubject} problem you solved end to end — the constraint first, then the trade-off.`,
      },
      {
        id: "q3",
        focus: plan.subject,
        text: `What is the most common mistake you see people make in ${lowerSubject}?`,
      },
      {
        id: "q4",
        focus: "Judgement",
        text: `How do you know when an answer from a ${lowerRole} is good enough to ship?`,
      },
      {
        id: "q5",
        focus: "Close",
        text: "Where would you go deeper if we had another hour?",
      },
    ];
  }

  const labels = plan.items.map((item) => item.label);
  const picks = labels.slice(0, 4);
  const prefix = plan.scope === "whole" ? "On this résumé" : "In the part you selected";

  const questions: InterviewQuestion[] = [
    {
      id: "q0",
      focus: "Overview",
      text: `${prefix}, open with two minutes: walk me through it, and stop on the one line you would defend hardest.`,
    },
  ];

  picks.forEach((label, index) => {
    const variants = [
      `${label}: take me into the decision behind it, not the description.`,
      `${label}: what did you personally own, and what did the team own?`,
      `${label}: what would you do differently with what you know now?`,
      `${label}: who was the hardest person to convince, and how did you do it?`,
    ];

    questions.push({
      id: `q${index + 1}`,
      focus: label,
      text: variants[index] ?? variants[0]!,
    });
  });

  questions.push(
    {
      id: "q-gap",
      focus: "Gaps",
      text: "Name a gap in this résumé. Why is it there, and what closes it?",
    },
    {
      id: "q-habit",
      focus: "Feedback",
      text: "If I asked your last team for your weakest habit, what would they say?",
    },
  );

  return questions.slice(0, 7);
}
