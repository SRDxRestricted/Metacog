/**
 * The Supabase browser client.
 *
 * Both values are public: the project URL and the anon / publishable key are
 * meant to be shipped to a browser, and row-level security is what protects the
 * data. The `service_role` key is not: it bypasses every policy, and any
 * `VITE_*` value ends up in the bundle, so it must never be one.
 *
 * The client is built lazily-ish: when the two variables are missing it stays
 * `null` and the sign-in page says what to set instead of failing silently.
 */
import { createClient } from "@supabase/supabase-js";
import type { SupabaseClient } from "@supabase/supabase-js";

const url = (import.meta.env.VITE_SUPABASE_URL ?? "").trim();
const key = (import.meta.env.VITE_SUPABASE_PUBLISHABLE_KEY ?? "").trim();

/** Whether the two public variables are present. */
export const supabaseConfigured = Boolean(url && key);

/** Survives in the page so the reason is visible, not just a missing button. */
export const supabaseConfigHint =
  "Supabase is not configured. Add VITE_SUPABASE_URL and " +
  "VITE_SUPABASE_PUBLISHABLE_KEY to frontend/.env.local and restart the dev server.";

/**
 * `persistSession` + `autoRefreshToken` keep the session across refreshes;
 * `detectSessionInUrl` turns the emailed confirmation / recovery link into a
 * session; PKCE is the flow Supabase recommends for single-page apps.
 */
export const supabase: SupabaseClient | null = supabaseConfigured
  ? createClient(url, key, {
      auth: {
        persistSession: true,
        autoRefreshToken: true,
        detectSessionInUrl: true,
        flowType: "pkce",
      },
    })
  : null;
