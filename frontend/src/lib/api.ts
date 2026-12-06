/** The application API's base URL (`app/main.py`), overridable with Vite's env. */
export const API_URL = (
  import.meta.env.VITE_API_URL ?? "http://127.0.0.1:8000"
).replace(/\/+$/, "");
