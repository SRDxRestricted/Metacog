/**
 * The application API's base URL (`app/main.py`).
 *
 * `VITE_API_BASE_URL` is the one to set: the Render deployment URL in the Vercel
 * project, `http://127.0.0.1:8000` in `frontend/.env.local`. The older
 * `VITE_API_URL` is still read so an existing local file keeps working, and a
 * development build with neither set talks to the local API.
 *
 * Vite replaces `import.meta.env.DEV` with `false` in a production build, so the
 * localhost default never reaches the deployed bundle.
 */
const DEV_API_URL = "http://127.0.0.1:8000";

/** Where the deployed API answers when no environment variable is set. */
const PRODUCTION_API_URL = "https://metacog-vanw.onrender.com";

const configured = (
  import.meta.env.VITE_API_BASE_URL ??
  import.meta.env.VITE_API_URL ??
  ""
)
  .trim()
  .replace(/\/+$/, "");

export const API_URL =
  configured || (import.meta.env.DEV ? DEV_API_URL : PRODUCTION_API_URL);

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
