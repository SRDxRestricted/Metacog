/** The application API's base URL (`app/main.py`), overridable with Vite's env. */
export const API_URL = (
  import.meta.env.VITE_API_URL ?? "http://127.0.0.1:8000"
).replace(/\/+$/, "");

/**
 * Whether the API is answering at all.
 *
 * Transcription, feedback and the follow-up are one API call each, and an API
 * that is simply not running makes all three fail at once — which reads like
 * "the microphone doesn't work" and "the feedback is broken" rather than the
 * one thing that is wrong. This asks `/health` so the panel can say which it
 * is instead of blaming the answer.
 */
export async function apiReachable(timeout = 2500): Promise<boolean> {
  const controller = new AbortController();
  const timer = window.setTimeout(() => controller.abort(), timeout);

  try {
    const response = await fetch(`${API_URL}/health`, {
      signal: controller.signal,
    });

    return response.ok;
  } catch {
    return false;
  } finally {
    window.clearTimeout(timer);
  }
}
