import { useEffect, useState } from "react";

export type SavedCard = {
  id: string;
  front: string;
  back: string;
  source: string;
  page: number;
  /** Consecutive correct answers. Two retires the card. */
  streak: number;
  /** True once the card has been retired. */
  retired: boolean;
  /** ISO date (YYYY-MM-DD) the card is due again. */
  due: string;
  /** Last outcome, for ordering. */
  missed: boolean;
};

const KEY = "metacog.cards.v1";

function today() {
  return new Date().toISOString().slice(0, 10);
}

function load(): SavedCard[] {
  try {
    const raw = window.localStorage.getItem(KEY);
    return raw ? (JSON.parse(raw) as SavedCard[]) : [];
  } catch {
    return [];
  }
}

export function useSavedCards(): [SavedCard[], (value: SavedCard[] | ((current: SavedCard[]) => SavedCard[])) => void] {
  const [value, setValue] = useState<SavedCard[]>(() => load());

  useEffect(() => {
    try {
      window.localStorage.setItem(KEY, JSON.stringify(value));
    } catch {
      // Storage can be unavailable; the page still works in memory.
    }
  }, [value]);

  return [value, setValue];
}

export function saveCards(cards: { front: string; back: string; source: string; page: number }[]): SavedCard[] {
  const current = load();
  const existing = new Set(current.map((card) => `${card.front}::${card.back}`));
  const next = [...current];

  cards.forEach((card) => {
    const key = `${card.front}::${card.back}`;

    if (existing.has(key)) {
      return;
    }

    existing.add(key);
    next.push({
      id: `${key.replace(/\\s+/g, "-").slice(0, 40)}-${Math.random().toString(36).slice(2, 6)}`,
      front: card.front,
      back: card.back,
      source: card.source,
      page: card.page,
      streak: 0,
      retired: false,
      due: today(),
      missed: false,
    });
  });

  try {
    window.localStorage.setItem(KEY, JSON.stringify(next));
  } catch {
    // Ignore storage failures.
  }

  return next;
}

/** Cards that are due today or overdue, missed ones first. */
export function dueCards(cards: SavedCard[], now = Date.now()): SavedCard[] {
  const todayString = new Date(now).toISOString().slice(0, 10);

  return cards
    .filter((card) => !card.retired && card.due <= todayString)
    .sort((a, b) => {
      if (a.missed !== b.missed) {
        return a.missed ? -1 : 1;
      }

      return a.due.localeCompare(b.due);
    });
}

/** Apply one review outcome. Missed resets the streak and makes the card due now. */
export function reviewCard(card: SavedCard, knew: boolean): SavedCard {
  if (!knew) {
    return { ...card, streak: 0, missed: true, due: today() };
  }

  const streak = card.streak + 1;

  if (streak >= 2) {
    return { ...card, streak, retired: true, missed: false, due: today() };
  }

  // Space the next review: 1 day after one correct, 3 after the first pass.
  const days = streak === 1 ? 1 : 3;
  const next = new Date();
  next.setDate(next.getDate() + days);

  return {
    ...card,
    streak,
    missed: false,
    due: next.toISOString().slice(0, 10),
  };
}
