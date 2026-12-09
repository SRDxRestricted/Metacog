import { API_URL } from "./api";

export async function loadSkillTopics(): Promise<unknown[] | null> {
  try {
    const response = await fetch(`${API_URL}/skills`);

    if (!response.ok) {
      return null;
    }

    const data = (await response.json()) as unknown;

    return Array.isArray(data) ? data : null;
  } catch {
    return null;
  }
}

export async function saveSkillTopics(topics: unknown): Promise<void> {
  try {
    await fetch(`${API_URL}/skills`, {
      method: "PUT",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(topics),
    });
  } catch {
    // Best effort: the local copy still holds the data.
  }
}
