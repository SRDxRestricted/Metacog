import { API_URL } from "./api";

export type SavedInterview = {
  id: string;
  title: string;
  role: string | null;
  difficulty: string | null;
  status: string;
  created_at: string;
  completed_at: string | null;
  score: number | null;
};

export async function createInterviewSession(input: {
  title: string;
  role: string | null;
  difficulty: string | null;
}): Promise<string | null> {
  try {
    const response = await fetch(`${API_URL}/interview/sessions`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(input),
    });

    if (!response.ok) {
      return null;
    }

    const data = (await response.json()) as { id?: string };

    return typeof data.id === "string" ? data.id : null;
  } catch {
    return null;
  }
}

export async function completeInterviewSession(
  sessionId: string,
  report: unknown,
): Promise<boolean> {
  try {
    const response = await fetch(
      `${API_URL}/interview/sessions/${sessionId}/complete`,
      {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ report }),
      },
    );

    return response.ok;
  } catch {
    return false;
  }
}

export async function listInterviewSessions(): Promise<SavedInterview[]> {
  try {
    const response = await fetch(`${API_URL}/interview/sessions`);

    if (!response.ok) {
      return [];
    }

    const data = (await response.json()) as unknown;

    return Array.isArray(data) ? (data as SavedInterview[]) : [];
  } catch {
    return [];
  }
}

export async function getInterviewSession(
  sessionId: string,
): Promise<{ report: unknown } | null> {
  try {
    const response = await fetch(`${API_URL}/interview/sessions/${sessionId}`);

    if (!response.ok) {
      return null;
    }

    const data = (await response.json()) as { report?: unknown };

    return { report: data.report ?? null };
  } catch {
    return null;
  }
}
