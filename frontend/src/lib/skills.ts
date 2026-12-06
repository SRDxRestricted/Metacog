import { useEffect, useState } from "react";
import type { Dispatch, SetStateAction } from "react";

export type SessionKind = "interview" | "quiz";

export type SkillSession = {
  id: string;
  kind: SessionKind;
  score: number;
  date: string;
};

export type Topic = {
  id: string;
  name: string;
  subject: string;
  code: string;
  weight: 1 | 2 | 3;
  target: number;
  sessions: SkillSession[];
};

export type ScoringView = "blended" | "interview" | "quiz";

const SKILLS_KEY = "metacog.skills.v1";

const DAY = 86_400_000;

function iso(daysAgo: number) {
  return new Date(Date.now() - daysAgo * DAY).toISOString().slice(0, 10);
}

function history(topicId: string, entries: [SessionKind, number, number][]): SkillSession[] {
  return entries
    .map(([kind, score, daysAgo], index) => ({
      id: `${topicId}-s${index + 1}`,
      kind,
      score,
      date: iso(daysAgo),
    }))
    .sort((a, b) => a.date.localeCompare(b.date));
}

const SEED_TOPICS: Topic[] = [
  {
    id: "systems-design",
    name: "Systems design",
    subject: "Systems",
    code: "SYS 302",
    weight: 3,
    target: 80,
    sessions: history("systems-design", [
      ["interview", 46, 58],
      ["quiz", 62, 48],
      ["interview", 52, 40],
      ["quiz", 58, 19],
      ["interview", 55, 26],
      ["quiz", 64, 6],
    ]),
  },
  {
    id: "data-structures",
    name: "Data structures & algorithms",
    subject: "Computer science",
    code: "CS 210",
    weight: 3,
    target: 80,
    sessions: history("data-structures", [
      ["interview", 74, 60],
      ["quiz", 79, 50],
      ["interview", 81, 34],
      ["quiz", 84, 28],
      ["interview", 86, 12],
      ["quiz", 88, 5],
    ]),
  },
  {
    id: "statistics",
    name: "Statistics & inference",
    subject: "Statistics",
    code: "STAT 240",
    weight: 3,
    target: 80,
    sessions: history("statistics", [
      ["interview", 38, 70],
      ["quiz", 45, 55],
      ["interview", 42, 44],
      ["quiz", 39, 30],
      ["interview", 41, 18],
      ["quiz", 43, 9],
    ]),
  },
  {
    id: "distributed-systems",
    name: "Distributed systems",
    subject: "Systems",
    code: "SYS 410",
    weight: 3,
    target: 80,
    sessions: history("distributed-systems", [
      ["interview", 72, 56],
      ["quiz", 63, 44],
      ["interview", 51, 30],
      ["quiz", 82, 16],
      ["interview", 76, 8],
    ]),
  },
  {
    id: "databases",
    name: "Databases & indexing",
    subject: "Computer science",
    code: "CS 331",
    weight: 2,
    target: 75,
    sessions: history("databases", [
      ["interview", 44, 66],
      ["quiz", 52, 54],
      ["interview", 58, 38],
      ["quiz", 66, 22],
      ["interview", 71, 14],
      ["quiz", 73, 4],
    ]),
  },
  {
    id: "product-sense",
    name: "Product sense",
    subject: "Product",
    code: "PM 201",
    weight: 2,
    target: 75,
    sessions: history("product-sense", [
      ["interview", 58, 52],
      ["quiz", 66, 36],
      ["interview", 63, 24],
      ["quiz", 61, 11],
    ]),
  },
  {
    id: "domain-depth",
    name: "Domain depth",
    subject: "History",
    code: "HIST 214",
    weight: 2,
    target: 75,
    sessions: history("domain-depth", [
      ["quiz", 57, 47],
      ["interview", 59, 33],
      ["quiz", 62, 21],
      ["interview", 64, 10],
    ]),
  },
  {
    id: "machine-learning",
    name: "Applied machine learning",
    subject: "Computer science",
    code: "ML 220",
    weight: 2,
    target: 75,
    sessions: history("machine-learning", [
      ["interview", 57, 46],
      ["quiz", 54, 35],
      ["interview", 62, 20],
      ["quiz", 60, 7],
    ]),
  },
  {
    id: "typescript",
    name: "TypeScript & Node",
    subject: "Computer science",
    code: "CS 250",
    weight: 1,
    target: 75,
    sessions: history("typescript", [
      ["quiz", 90, 40],
      ["interview", 84, 30],
      ["quiz", 86, 18],
      ["interview", 88, 11],
    ]),
  },
  {
    id: "behavioural",
    name: "Behavioural",
    subject: "Career",
    code: "CAR 100",
    weight: 1,
    target: 70,
    sessions: history("behavioural", [
      ["quiz", 80, 85],
      ["interview", 78, 92],
      ["interview", 82, 75],
    ]),
  },
];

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

export function useSkillTopics() {
  return useStoredState<Topic[]>(SKILLS_KEY, SEED_TOPICS);
}

export function appendSession(topic: Topic, kind: SessionKind, score: number): Topic {
  const clean = Math.max(0, Math.min(100, Math.round(score)));

  return {
    ...topic,
    sessions: [
      ...topic.sessions,
      {
        id: `${topic.id}-${Date.now().toString(36)}`,
        kind,
        score: clean,
        date: new Date().toISOString().slice(0, 10),
      },
    ],
  };
}

export type InterviewScore = { focus: string; score: number };

function normaliseLabel(value: string) {
  return value.toLowerCase().replace(/[^a-z0-9]+/g, " ").trim();
}

/** Labels that name no area, so the interview's subject stands in for them. */
const GENERIC_FOCUS = /^(open|interview|resume|résumé|general)$/i;

/**
 * Interview results feed the same store this page reads. Each focus is averaged
 * across the questions asked about it, matched to a topic by name, and recorded
 * as one interview session; a focus with no topic yet becomes one.
 */
export function recordInterview(
  topics: Topic[],
  scores: InterviewScore[],
  subject: string | null = null,
): { topics: Topic[]; recorded: { name: string; score: number }[] } {
  const groups = new Map<string, { label: string; total: number; count: number }>();

  scores.forEach((row) => {
    const raw = row.focus.trim();
    const label = !raw || GENERIC_FOCUS.test(raw) ? (subject ?? "Interview practice") : raw;
    const key = normaliseLabel(label);

    if (!key) {
      return;
    }

    const group = groups.get(key) ?? { label, total: 0, count: 0 };
    group.total += row.score;
    group.count += 1;
    groups.set(key, group);
  });

  let next = [...topics];
  const recorded: { name: string; score: number }[] = [];
  const today = new Date().toISOString().slice(0, 10);

  groups.forEach((group, key) => {
    const value = Math.max(0, Math.min(100, Math.round(group.total / group.count)));
    const found = next.findIndex((topic) => normaliseLabel(topic.name) === key);

    if (found >= 0) {
      const topic = next[found]!;
      next = [
        ...next.slice(0, found),
        appendSession(topic, "interview", value),
        ...next.slice(found + 1),
      ];
      recorded.push({ name: topic.name, score: value });
      return;
    }

    const id = `${key.replace(/\s+/g, "-")}-${Math.random().toString(36).slice(2, 6)}`;
    const code = subject
      ? `${subject.replace(/[^A-Za-z]/g, "").slice(0, 4).toUpperCase()} 100`
      : "INT 100";

    next = [
      ...next,
      {
        id,
        name: group.label,
        subject: subject ?? "Interview",
        code,
        weight: 2,
        target: 75,
        sessions: [{ id: `${id}-s1`, kind: "interview", score: value, date: today }],
      },
    ];
    recorded.push({ name: group.label, score: value });
  });

  return { topics: next, recorded };
}

/* ------------------------------------------------------------------ */
/* Analysis                                                            */
/* ------------------------------------------------------------------ */

export const VIEWS: { id: ScoringView; label: string; note: string }[] = [
  { id: "blended", label: "Blended", note: "Latest interview weighted 60%, latest quiz 40%." },
  { id: "interview", label: "Interview", note: "Your latest interview loop only." },
  { id: "quiz", label: "Quiz", note: "Your latest quiz only." },
];

export function daysSince(date: string, now = Date.now()) {
  const then = new Date(`${date}T12:00:00`).getTime();
  return Math.max(0, Math.round((now - then) / DAY));
}

export function sessionsOf(topic: Topic, kind?: SessionKind): SkillSession[] {
  const list = kind ? topic.sessions.filter((session) => session.kind === kind) : topic.sessions;

  return [...list].sort((a, b) => a.date.localeCompare(b.date));
}

function latestOf(topic: Topic, kind: SessionKind): SkillSession | null {
  const list = sessionsOf(topic, kind);
  return list.length > 0 ? (list[list.length - 1] ?? null) : null;
}

export function rating(topic: Topic, view: ScoringView = "blended"): number | null {
  const interview = latestOf(topic, "interview");
  const quiz = latestOf(topic, "quiz");

  if (view === "interview") {
    return interview ? interview.score : null;
  }

  if (view === "quiz") {
    return quiz ? quiz.score : null;
  }

  if (interview && quiz) {
    return Math.round(interview.score * 0.6 + quiz.score * 0.4);
  }

  return interview ? interview.score : quiz ? quiz.score : null;
}

export const BANDS = [
  { min: 85, label: "Interview-ready", note: "Could hold this up in a real loop tomorrow." },
  { min: 70, label: "Strong", note: "Solid, with a few soft edges to sharpen." },
  { min: 55, label: "Solid", note: "The shape is there; the detail still slips." },
  { min: 40, label: "Developing", note: "Knows the language, loses the thread under pressure." },
  { min: 0, label: "Building", note: "The fundamentals need another pass before speed." },
];

export function band(value: number) {
  return BANDS.find((entry) => value >= entry.min) ?? BANDS[BANDS.length - 1]!;
}

function mean(values: number[]) {
  if (values.length === 0) {
    return 0;
  }

  return values.reduce((total, value) => total + value, 0) / values.length;
}

/** Change between the last two sessions and the two before them. */
export function momentum(topic: Topic): number {
  const scores = sessionsOf(topic).map((session) => session.score);

  if (scores.length < 2) {
    return 0;
  }

  const recent = scores.slice(-2);
  const previous = scores.length >= 4 ? scores.slice(-4, -2) : scores.slice(0, -2);

  if (previous.length === 0) {
    return recent[recent.length - 1]! - recent[0]!;
  }

  return mean(recent) - mean(previous);
}

/** How much the last six results disagree with each other. */
export function volatility(topic: Topic): number {
  const scores = sessionsOf(topic)
    .slice(-6)
    .map((session) => session.score);

  if (scores.length < 2) {
    return 0;
  }

  const average = mean(scores);

  return Math.sqrt(mean(scores.map((score) => (score - average) ** 2)));
}

export function lastPractised(topic: Topic): { days: number; date: string; kind: SessionKind } | null {
  const sessions = sessionsOf(topic);
  const last = sessions[sessions.length - 1];

  if (!last) {
    return null;
  }

  return { days: daysSince(last.date), date: last.date, kind: last.kind };
}

/** Days the rating says you can go before revisiting, shorter when weaker. */
export function reviewInterval(value: number): number {
  return Math.max(2, Math.round((100 - value) / 6));
}

export function overdueBy(topic: Topic, view: ScoringView = "blended"): number {
  const value = rating(topic, view);
  const last = lastPractised(topic);

  if (value === null || !last) {
    return 0;
  }

  return Math.max(0, last.days - reviewInterval(value));
}

export function reviewDue(topic: Topic, view: ScoringView = "blended"): boolean {
  return overdueBy(topic, view) > 0;
}

/** Gap between how you perform live and how you perform on a quiz. */
export function confidenceGap(topic: Topic): number | null {
  const interview = latestOf(topic, "interview");
  const quiz = latestOf(topic, "quiz");

  if (!interview || !quiz) {
    return null;
  }

  return interview.score - quiz.score;
}

/** Lower rating, longer since practice and a heavier topic all move it up. */
export function priority(topic: Topic, view: ScoringView = "blended"): number {
  const value = rating(topic, view);

  if (value === null) {
    return 0;
  }

  const slack = Math.min(overdueBy(topic, view), 45) / 45;

  return (100 - value) * (1 + slack) * topic.weight;
}

export function nextAction(topic: Topic, view: ScoringView = "blended"): string {
  const value = rating(topic, view);

  if (value === null) {
    return "No result logged yet. Take one quiz to set a baseline.";
  }

  const gap = confidenceGap(topic);

  if (value < 40) {
    return `Relearn ${topic.name.toLowerCase()} from the source before another loop. Read the two chapters that cover the weak edge, then take a quiz.`;
  }

  if (value < 55) {
    return `Half the gap here is recall. Re-read the notes, then run a loop with ${topic.name.toLowerCase()} as the only subject.`;
  }

  if (value < 70) {
    return `The shape is there and the detail slips. Run a loop that goes one level deeper on ${topic.name.toLowerCase()}, and stop on the first answer you cannot defend.`;
  }

  if (gap !== null && gap < -6) {
    return `You know this better than you can say it: quizzes run ${Math.abs(Math.round(gap))} points ahead of interviews. Practise saying it out loud, not re-reading it.`;
  }

  if (gap !== null && gap > 6) {
    return `You perform ${Math.round(gap)} points better live than on paper. Take a quiz to close the recall gap, then keep the loop steady.`;
  }

  return `Hold the level: one loop every ${reviewInterval(value)} days is enough to keep this where it is.`;
}

export type SubjectSummary = {
  subject: string;
  topics: number;
  sessions: number;
  rating: number;
  weakest: Topic;
  strongest: Topic;
};

export function subjectSummaries(topics: Topic[], view: ScoringView = "blended"): SubjectSummary[] {
  const groups = new Map<string, Topic[]>();

  topics.forEach((topic) => {
    groups.set(topic.subject, [...(groups.get(topic.subject) ?? []), topic]);
  });

  return [...groups.entries()]
    .map(([subject, items]) => {
      const scored = items
        .map((topic) => ({ topic, value: rating(topic, view) }))
        .filter((entry): entry is { topic: Topic; value: number } => entry.value !== null)
        .sort((a, b) => a.value - b.value);

      return {
        subject,
        topics: items.length,
        sessions: items.reduce((total, topic) => total + topic.sessions.length, 0),
        rating: scored.length > 0 ? Math.round(mean(scored.map((entry) => entry.value))) : 0,
        weakest: (scored[0] ?? { topic: items[0]! }).topic,
        strongest: (scored[scored.length - 1] ?? { topic: items[0]! }).topic,
      };
    })
    .sort((a, b) => b.rating - a.rating);
}

export function readability(topics: Topic[], view: ScoringView = "blended") {
  const scored = topics
    .map((topic) => ({ topic, value: rating(topic, view) }))
    .filter((entry): entry is { topic: Topic; value: number } => entry.value !== null);
  const weighted = scored.reduce((total, entry) => total + entry.value * entry.topic.weight, 0);
  const weights = scored.reduce((total, entry) => total + entry.topic.weight, 0);

  return {
    score: weights > 0 ? Math.round(weighted / weights) : 0,
    atTarget: scored.filter((entry) => entry.value >= entry.topic.target).length,
    scored: scored.length,
  };
}
