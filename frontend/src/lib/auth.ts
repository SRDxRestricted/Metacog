/**
 * Everything the browser asks Supabase Auth to do.
 *
 * Passwords never touch this code beyond being handed to the client: Supabase
 * hashes them, sends the confirmation and recovery mail and issues the session.
 * Each function resolves with a result instead of throwing, so a network or
 * credentials failure reads as a sentence in the form.
 */
import { useEffect, useState } from "react";
import type { AuthChangeEvent, Session } from "@supabase/supabase-js";
import { supabase, supabaseConfigHint } from "./supabase";

/** Where emailed links return to. */
const AUTH_PAGE = `${window.location.origin}/#/auth`;

export type AuthResult =
  /** `signedIn` is false when Supabase wants the email confirmed first. */
  | { ok: true; signedIn: boolean; notice?: string }
  | { ok: false; message: string };

const NOT_CONFIGURED: AuthResult = { ok: false, message: supabaseConfigHint };

/**
 * Supabase's messages are accurate but terse. These are the ones a person can
 * hit; anything unmapped is shown verbatim rather than guessed at.
 */
function describe(message: string, status?: number): string {
  const lower = message.toLowerCase();

  if (lower.includes("invalid login credentials")) {
    return "Email or password is incorrect.";
  }
  if (lower.includes("email not confirmed")) {
    return "Confirm your email address first — the link is in your inbox.";
  }
  if (lower.includes("user already registered")) {
    return "An account with this email already exists. Sign in instead.";
  }
  if (lower.includes("password should be at least")) {
    return "Use a password of at least 8 characters.";
  }
  if (lower.includes("rate limit") || lower.includes("security purposes") || status === 429) {
    return "Too many attempts. Wait a minute, then try again.";
  }
  if (lower.includes("failed to fetch") || lower.includes("network")) {
    return "Could not reach Supabase. Check your connection and try again.";
  }

  return message;
}

/** Sign in with an existing email and password. */
export async function signIn(email: string, password: string): Promise<AuthResult> {
  if (!supabase) {
    return NOT_CONFIGURED;
  }

  const { data, error } = await supabase.auth.signInWithPassword({ email, password });

  if (error) {
    return { ok: false, message: describe(error.message, error.status) };
  }

  return { ok: true, signedIn: Boolean(data.session) };
}

/**
 * Create an account. `full_name` goes into `auth.users.user_metadata`, which is
 * where the `on_auth_user_created` trigger reads it for `public.users.full_name`.
 */
export async function signUp(
  fullName: string,
  email: string,
  password: string,
): Promise<AuthResult> {
  if (!supabase) {
    return NOT_CONFIGURED;
  }

  const { data, error } = await supabase.auth.signUp({
    email,
    password,
    options: {
      data: { full_name: fullName.trim() },
      emailRedirectTo: AUTH_PAGE,
    },
  });

  if (error) {
    return { ok: false, message: describe(error.message, error.status) };
  }

  // With email confirmation on, Supabase returns a user but no session: that is
  // a success with a next step, not a failure.
  if (!data.session) {
    return {
      ok: true,
      signedIn: false,
      notice: "Account created. Check your inbox for the confirmation link, then sign in.",
    };
  }

  return { ok: true, signedIn: true };
}

/** Email a password-recovery link that comes back to the auth page. */
export async function requestPasswordReset(email: string): Promise<AuthResult> {
  if (!supabase) {
    return NOT_CONFIGURED;
  }

  const { error } = await supabase.auth.resetPasswordForEmail(email, {
    redirectTo: AUTH_PAGE,
  });

  if (error) {
    return { ok: false, message: describe(error.message, error.status) };
  }

  return { ok: true, signedIn: false };
}

/** Set a new password for the session created by a recovery link. */
export async function updatePassword(password: string): Promise<AuthResult> {
  if (!supabase) {
    return NOT_CONFIGURED;
  }

  const { error } = await supabase.auth.updateUser({ password });

  if (error) {
    return { ok: false, message: describe(error.message, error.status) };
  }

  return { ok: true, signedIn: true };
}

/** End the session on this device and in Supabase. */
export async function signOut(): Promise<void> {
  await supabase?.auth.signOut();
}

/** The current session, once, for code outside React. */
export async function currentSession(): Promise<Session | null> {
  if (!supabase) {
    return null;
  }

  const { data } = await supabase.auth.getSession();

  return data.session;
}

/** Sign-in / sign-out / token-refresh events. Returns the unsubscribe function. */
export function onAuthEvent(
  listener: (event: AuthChangeEvent, session: Session | null) => void,
): () => void {
  if (!supabase) {
    return () => {};
  }

  const { data } = supabase.auth.onAuthStateChange((event, session) => {
    listener(event, session);
  });

  return () => data.subscription.unsubscribe();
}

/**
 * The session React renders from: restored once on mount, then kept in step
 * with Supabase's own events (including token refresh and sign-out elsewhere).
 */
export function useSession(): { session: Session | null; loading: boolean } {
  const [session, setSession] = useState<Session | null>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    if (!supabase) {
      setLoading(false);
      return;
    }

    let active = true;

    void supabase.auth.getSession().then(({ data }) => {
      if (!active) {
        return;
      }
      setSession(data.session);
      setLoading(false);
    });

    const unsubscribe = onAuthEvent((_event, next) => {
      setSession(next);
      setLoading(false);
    });

    return () => {
      active = false;
      unsubscribe();
    };
  }, []);

  return { session, loading };
}
