import { useEffect, useState } from "react";
import type { Dispatch, SetStateAction } from "react";

export type SessionKind = "interview" | "quiz";

export type SkillSession = {
  id: string;
  kind: SessionKind;
  score: number;
  date: string;
  /** Per-question results, kept for quizzes so a missed question is visible. */
  details?: { question: string; correct: boolean }[];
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

const SKILLS_KEY = "metacog.skills.v2";

const DAY = 86_400_000;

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
  return useStoredState<Topic[]>(SKILLS_KEY, []);
}

export function appendSession(
  topic: Topic,
  kind: SessionKind,
  score: number,
  details?: { question: string; correct: boolean }[],
): Topic {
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
        details,
      },
    ],
  };
}

export type InterviewScore = { focus: string; score: number };

/**
 * A quiz result, in the same store the interview writes to.
 *
 * A quiz is a session like any other: it is rated on its own, and the blended
 * rating weighs it against the latest interview. The topic is matched by name,
 * so a quiz taken on a topic the interview already rated adds to that topic
 * instead of starting a second one beside it.
 */
export function recordQuiz(
  topics: Topic[],
  result: {
    name: string;
    subject: string;
    score: number;
    details?: { question: string; correct: boolean }[];
  },
): Topic[] {
  const key = normaliseLabel(result.name);

  if (!key) {
    return topics;
  }

  const value = Math.max(0, Math.min(100, Math.round(result.score)));
  const found = topics.findIndex((topic) => normaliseLabel(topic.name) === key);

  if (found >= 0) {
    const topic = topics[found]!;

    return [
      ...topics.slice(0, found),
      appendSession(topic, "quiz", value, result.details),
      ...topics.slice(found + 1),
    ];
  }

  const id = `${key.replace(/\s+/g, "-")}-${Math.random().toString(36).slice(2, 6)}`;

  return [
    ...topics,
    {
      id,
      name: result.name.trim(),
      subject: result.subject || "Quiz practice",
      code: "QUIZ 100",
      weight: 2,
      target: 75,
      sessions: [
        {
          id: `${id}-s1`,
          kind: "quiz",
          score: value,
          date: new Date().toISOString().slice(0, 10),
          details: result.details,
        },
      ],
    },
  ];
}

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
