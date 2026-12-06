import { useEffect, useState } from "react";
import type { FormEvent } from "react";
import {
  onAuthEvent,
  requestPasswordReset,
  signIn,
  signOut,
  signUp,
  updatePassword,
  useSession,
} from "../lib/auth";
import { supabaseConfigHint, supabaseConfigured } from "../lib/supabase";
import { ThemeSwitcher } from "./ThemeSwitcher";

const EMAIL_PATTERN = /^[^\s@]+@[^\s@]+\.[^\s@]+$/;

type Mode = "signin" | "signup";
type View = "auth" | "forgot" | "reset";
type FieldErrors = {
  fullName?: boolean;
  email?: boolean;
  password?: boolean;
  confirm?: boolean;
};

const CARD =
  "rounded-[8px] border border-taupe bg-paper p-6 text-ink shadow-2xl sm:p-8";
const LABEL = "text-[12px] font-medium tracking-[0.25px] text-ink";
const ERROR = "text-[13px] leading-[18px] text-[#93000A]";

const INPUT_BASE =
  "w-full rounded-[4px] border border-taupe bg-paper py-2.5 text-[14px] leading-[22px] text-ink placeholder:text-taupe transition-colors duration-150 hover:border-slate focus:border-slate focus:outline-none focus:ring-2 focus:ring-slate";
const INPUT_ICON = `${INPUT_BASE} pl-10 pr-3.5`;
const INPUT_PASSWORD = `${INPUT_BASE} pl-10 pr-11`;
const INPUT_PLAIN = `${INPUT_BASE} px-3.5`;

const ACTION_BASE =
  "inline-flex w-full items-center justify-center gap-2 rounded-[4px] px-6 py-3.5 text-[14px] font-semibold tracking-[0.1px] transition-colors duration-150 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-slate focus-visible:ring-offset-2 focus-visible:ring-offset-paper";
const PRIMARY_ACTION = `${ACTION_BASE} bg-ink text-bone hover:bg-slate disabled:cursor-not-allowed disabled:opacity-70`;

type IconProps = { className?: string };

function CheckIcon({ className = "h-5 w-5" }: IconProps) {
  return (
    <svg
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.6"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
      className={className}
    >
      <circle cx="12" cy="12" r="9" />
      <path d="m8.4 12.2 2.4 2.4 4.8-5.2" />
    </svg>
  );
}

function MailIcon({ className = "h-[18px] w-[18px]" }: IconProps) {
  return (
    <svg
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.6"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
      className={className}
    >
      <rect x="3" y="5" width="18" height="14" rx="2" />
      <path d="m4 7.5 8 5.8 8-5.8" />
    </svg>
  );
}

function LockIcon({ className = "h-[18px] w-[18px]" }: IconProps) {
  return (
    <svg
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.6"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
      className={className}
    >
      <rect x="4.5" y="10.5" width="15" height="9.5" rx="2" />
      <path d="M8 10.5V7.8a4 4 0 0 1 8 0v2.7" />
      <path d="M12 14.4v2.2" />
    </svg>
  );
}

function EyeIcon({ className = "h-5 w-5" }: IconProps) {
  return (
    <svg
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.6"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
      className={className}
    >
      <path d="M2.5 12S6 5.8 12 5.8 21.5 12 21.5 12 18 18.2 12 18.2 2.5 12 2.5 12Z" />
      <circle cx="12" cy="12" r="2.8" />
    </svg>
  );
}

function EyeOffIcon({ className = "h-5 w-5" }: IconProps) {
  return (
    <svg
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.6"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
      className={className}
    >
      <path d="m4 4 16 16" />
      <path d="M9.9 6.3A9.7 9.7 0 0 1 12 6.1c6 0 9.5 5.9 9.5 5.9a17.4 17.4 0 0 1-3 3.6" />
      <path d="M6.4 8.2A17.4 17.4 0 0 0 2.5 12s3.5 5.9 9.5 5.9a9.8 9.8 0 0 0 3.9-.8" />
      <path d="M10.4 10.4a2.3 2.3 0 0 0 3.2 3.2" />
    </svg>
  );
}

function Spinner({ className = "h-4 w-4" }: IconProps) {
  return (
    <svg
      className={`animate-spin ${className}`}
      viewBox="0 0 24 24"
      fill="none"
      aria-hidden="true"
    >
      <circle
        className="opacity-25"
        cx="12"
        cy="12"
        r="10"
        stroke="currentColor"
        strokeWidth="3"
      />
      <path
        className="opacity-90"
        fill="currentColor"
        d="M4 12a8 8 0 0 1 8-8v3a5 5 0 0 0-5 5H4z"
      />
    </svg>
  );
}

function initialMode(): Mode {
  return window.location.hash.includes("mode=signup") ? "signup" : "signin";
}

/** A recovery link comes back with `type=recovery` before Supabase consumes it. */
function initialView(): View {
  const url = `${window.location.search}${window.location.hash}`;
  return url.includes("type=recovery") ? "reset" : "auth";
}

export function AuthPage() {
  const { session, loading } = useSession();
  const [mode, setMode] = useState<Mode>(initialMode);
  const [view, setView] = useState<View>(initialView);
  const [fullName, setFullName] = useState("");
  const [email, setEmail] = useState("");
  const [recoveryEmail, setRecoveryEmail] = useState("");
  const [password, setPassword] = useState("");
  const [confirm, setConfirm] = useState("");
  const [showPassword, setShowPassword] = useState(false);
  const [errors, setErrors] = useState<FieldErrors>({});
  const [submitting, setSubmitting] = useState(false);
  const [formError, setFormError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  useEffect(() => {
    const previousTitle = document.title;
    document.title = "Resume Your Journey — Metacog";

    return () => {
      document.title = previousTitle;
    };
  }, []);

  // Supabase emits this when the emailed recovery link is exchanged for a
  // session; the form that follows is where the new password is set.
  useEffect(
    () =>
      onAuthEvent((event) => {
        if (event === "PASSWORD_RECOVERY") {
          setView("reset");
          setNotice(null);
          setFormError(null);
        }
      }),
    [],
  );

  function switchMode(next: Mode) {
    setMode(next);
    setView("auth");
    setErrors({});
    setFormError(null);
    setNotice(null);
  }

  function openRecovery() {
    setView("forgot");
    setErrors({});
    setFormError(null);
    setNotice(null);

    if (!recoveryEmail && email.trim()) {
      setRecoveryEmail(email.trim());
    }
  }

  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();

    if (submitting) {
      return;
    }

    const next: FieldErrors = {};

    if (mode === "signup" && fullName.trim().length < 2) {
      next.fullName = true;
    }

    if (!EMAIL_PATTERN.test(email.trim())) {
      next.email = true;
    }

    if (password.length < 8) {
      next.password = true;
    }

    if (mode === "signup" && password !== confirm) {
      next.confirm = true;
    }

    setErrors(next);
    setFormError(null);
    setNotice(null);

    if (next.fullName || next.email || next.password || next.confirm) {
      return;
    }

    setSubmitting(true);

    const result =
      mode === "signup"
        ? await signUp(fullName, email.trim(), password)
        : await signIn(email.trim(), password);

    setSubmitting(false);

    if (!result.ok) {
      setFormError(result.message);
      return;
    }

    if (!result.signedIn) {
      setNotice(result.notice ?? "Check your inbox to continue.");
      return;
    }

    window.location.hash = "#/dashboard";
  }

  async function handleRecovery(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();

    if (!EMAIL_PATTERN.test(recoveryEmail.trim())) {
      setErrors({ email: true });
      return;
    }

    setErrors({});
    setFormError(null);
    setNotice(null);
    setSubmitting(true);

    const result = await requestPasswordReset(recoveryEmail.trim());

    setSubmitting(false);

    if (!result.ok) {
      setFormError(result.message);
      return;
    }

    setNotice("Recovery link sent. Check your inbox, then follow it to set a new password.");
  }

  async function handleNewPassword(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();

    const next: FieldErrors = {};

    if (password.length < 8) {
      next.password = true;
    }

    if (password !== confirm) {
      next.confirm = true;
    }

    setErrors(next);
    setFormError(null);
    setNotice(null);

    if (next.password || next.confirm) {
      return;
    }

    setSubmitting(true);

    const result = await updatePassword(password);

    setSubmitting(false);

    if (!result.ok) {
      setFormError(result.message);
      return;
    }

    setPassword("");
    setConfirm("");
    window.location.hash = "#/dashboard";
  }

  const submitLabel = submitting
    ? mode === "signup"
      ? "Creating Account..."
      : "Signing In..."
    : mode === "signup"
      ? "Create Account"
      : "Sign In";

  function renderBody() {
    if (loading) {
      return (
        <div className="flex items-center justify-center gap-2 py-10 text-[13px] text-slate">
          <Spinner />
          <span>Checking your session...</span>
        </div>
      );
    }

    if (session && view === "auth") {
      return (
        <>
          <header className="mb-6 text-center">
            <h1 className="mb-1 text-balance text-[28px] font-bold leading-[34px] tracking-[-0.5px] text-ink">
              You are signed in
            </h1>
            <p className="text-pretty text-[14px] leading-[22px] text-slate">
              {session.user.email}
            </p>
          </header>

          <div className="flex flex-col gap-3">
            <a href="#/dashboard" className={PRIMARY_ACTION}>
              <span>Go to Dashboard</span>
              <span aria-hidden="true">→</span>
            </a>
            <button
              type="button"
              onClick={() => void signOut()}
              className="inline-flex w-full items-center justify-center gap-2 rounded-[4px] border border-slate px-4 py-2.5 text-[14px] font-semibold text-ink transition-colors duration-150 hover:bg-ink hover:text-bone focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-slate"
            >
              Sign out
            </button>
          </div>
        </>
      );
    }

    if (view === "forgot" || view === "reset") {
      const recovering = view === "reset";

      return (
        <>
          <header className="mb-6 text-center">
            <h1 className="mb-1 text-balance text-[28px] font-bold leading-[34px] tracking-[-0.5px] text-ink">
              {recovering ? "Set a new password" : "Recover your account"}
            </h1>
            <p className="text-pretty text-[14px] leading-[22px] text-slate">
              {recovering
                ? "Choose the password you will use from now on."
                : "We will email you a link that lets you choose a new password."}
            </p>
          </header>

          {formError && (
            <p role="alert" className={`${ERROR} mb-4 rounded-[4px] border border-[#93000A]/30 bg-[#93000A]/5 p-3`}>
              {formError}
            </p>
          )}

          {notice && (
            <div
              role="status"
              className="mb-4 flex items-center gap-2 rounded-[4px] border border-slate bg-bone p-4 text-ink"
            >
              <CheckIcon className="h-5 w-5 shrink-0" />
              <span className="text-[13px] leading-[18px]">{notice}</span>
            </div>
          )}

          <form
            noValidate
            onSubmit={recovering ? handleNewPassword : handleRecovery}
            className="flex flex-col gap-4"
          >
            {!recovering && (
              <div className="flex flex-col gap-1.5">
                <label className="flex w-full flex-col gap-1.5">
                  <span className={LABEL}>Account email</span>
                  <div className="relative flex items-center">
                    <MailIcon className="pointer-events-none absolute left-3 h-[18px] w-[18px] text-slate" />
                    <input
                      type="email"
                      value={recoveryEmail}
                      onChange={(event) => setRecoveryEmail(event.target.value)}
                      autoComplete="email"
                      inputMode="email"
                      placeholder="maya.lin@stanford.edu"
                      aria-invalid={errors.email || undefined}
                      aria-describedby="auth-recovery-error"
                      className={INPUT_ICON}
                    />
                  </div>
                </label>
                <span
                  id="auth-recovery-error"
                  role="alert"
                  className={errors.email ? ERROR : "hidden"}
                >
                  Enter the email associated with your Metacog account.
                </span>
              </div>
            )}

            {recovering && (
              <>
                <div className="flex flex-col gap-1.5">
                  <label className="flex w-full flex-col gap-1.5">
                    <span className={LABEL}>New password</span>
                    <div className="relative flex items-center">
                      <LockIcon className="pointer-events-none absolute left-3 h-[18px] w-[18px] text-slate" />
                      <input
                        type={showPassword ? "text" : "password"}
                        value={password}
                        onChange={(event) => setPassword(event.target.value)}
                        autoComplete="new-password"
                        placeholder="At least 8 characters"
                        aria-invalid={errors.password || undefined}
                        aria-describedby="auth-newpassword-error"
                        className={INPUT_PASSWORD}
                      />
                      <button
                        type="button"
                        onClick={() => setShowPassword((value) => !value)}
                        aria-label={showPassword ? "Hide password" : "Show password"}
                        className="absolute right-2.5 inline-flex items-center justify-center rounded-[4px] p-1 text-slate transition-colors duration-150 hover:text-ink focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-slate"
                      >
                        {showPassword ? <EyeOffIcon /> : <EyeIcon />}
                      </button>
                    </div>
                  </label>
                  <span
                    id="auth-newpassword-error"
                    role="alert"
                    className={errors.password ? ERROR : "hidden"}
                  >
                    Password must be at least 8 characters.
                  </span>
                </div>

                <div className="flex flex-col gap-1.5">
                  <label className="flex w-full flex-col gap-1.5">
                    <span className={LABEL}>Confirm new password</span>
                    <div className="relative flex items-center">
                      <LockIcon className="pointer-events-none absolute left-3 h-[18px] w-[18px] text-slate" />
                      <input
                        type={showPassword ? "text" : "password"}
                        value={confirm}
                        onChange={(event) => setConfirm(event.target.value)}
                        autoComplete="new-password"
                        placeholder="Repeat the password"
                        aria-invalid={errors.confirm || undefined}
                        aria-describedby="auth-confirm-error"
                        className={INPUT_ICON}
                      />
                    </div>
                  </label>
                  <span
                    id="auth-confirm-error"
                    role="alert"
                    className={errors.confirm ? ERROR : "hidden"}
                  >
                    Passwords do not match.
                  </span>
                </div>
              </>
            )}

            <button type="submit" disabled={submitting} className={PRIMARY_ACTION}>
              {submitting && <Spinner />}
              <span>
                {recovering
                  ? submitting
                    ? "Saving..."
                    : "Save New Password"
                  : submitting
                    ? "Sending..."
                    : "Send Recovery Link"}
              </span>
            </button>
          </form>

          <footer className="mt-6 border-t border-taupe pt-4 text-center">
            <button
              type="button"
              onClick={() => switchMode("signin")}
              className="inline-flex items-center gap-1.5 rounded-[4px] text-[12px] font-medium text-slate underline underline-offset-4 transition-colors duration-150 hover:text-ink focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-slate"
            >
              <span aria-hidden="true">←</span>
              <span>Back to Sign In</span>
            </button>
          </footer>
        </>
      );
    }

    return (
      <>
        <header className="mb-6 text-center">
          <h1 className="mb-1 text-balance text-[28px] font-bold leading-[34px] tracking-[-0.5px] text-ink">
            {mode === "signup" ? "Begin Your Journey" : "Resume Your Journey"}
          </h1>
          <p className="text-pretty text-[14px] leading-[22px] text-slate">
            {mode === "signup"
              ? "Create your Knowledge Hub and Career Roadmap."
              : "Access your Knowledge Hub and Career Roadmap."}
          </p>
        </header>

        {!supabaseConfigured && (
          <p
            role="status"
            className="mb-4 rounded-[4px] border border-slate bg-bone p-4 text-[13px] leading-[18px] text-ink"
          >
            {supabaseConfigHint}
          </p>
        )}

        {formError && (
          <p
            role="alert"
            className={`${ERROR} mb-4 rounded-[4px] border border-[#93000A]/30 bg-[#93000A]/5 p-3`}
          >
            {formError}
          </p>
        )}

        {notice && (
          <div
            role="status"
            className="mb-4 flex items-center gap-2 rounded-[4px] border border-slate bg-ink p-4 text-bone"
          >
            <CheckIcon className="h-5 w-5 shrink-0" />
            <span className="text-[13px] leading-[18px]">{notice}</span>
          </div>
        )}

        <form noValidate onSubmit={handleSubmit} className="flex flex-col gap-4">
          {mode === "signup" && (
            <div className="flex flex-col gap-1.5">
              <label className="flex w-full flex-col gap-1.5">
                <span className={LABEL}>Full name</span>
                <input
                  type="text"
                  value={fullName}
                  onChange={(event) => setFullName(event.target.value)}
                  autoComplete="name"
                  placeholder="Maya Lin"
                  aria-invalid={errors.fullName || undefined}
                  aria-describedby="auth-fullname-error"
                  className={INPUT_PLAIN}
                />
              </label>
              <span
                id="auth-fullname-error"
                role="alert"
                className={errors.fullName ? ERROR : "hidden"}
              >
                Please enter your full name.
              </span>
            </div>
          )}

          <div className="flex flex-col gap-1.5">
            <label className="flex w-full flex-col gap-1.5">
              <span className={LABEL}>Email</span>
              <div className="relative flex items-center">
                <MailIcon className="pointer-events-none absolute left-3 h-[18px] w-[18px] text-slate" />
                <input
                  type="email"
                  value={email}
                  onChange={(event) => setEmail(event.target.value)}
                  autoComplete="email"
                  inputMode="email"
                  placeholder="maya.lin@stanford.edu"
                  aria-invalid={errors.email || undefined}
                  aria-describedby="auth-email-error"
                  className={INPUT_ICON}
                />
              </div>
            </label>
            <span id="auth-email-error" role="alert" className={errors.email ? ERROR : "hidden"}>
              Enter a valid email address.
            </span>
          </div>

          <div className="flex flex-col gap-1.5">
            <label className="flex w-full flex-col gap-1.5">
              <span className={LABEL}>Password</span>
              <div className="relative flex items-center">
                <LockIcon className="pointer-events-none absolute left-3 h-[18px] w-[18px] text-slate" />
                <input
                  type={showPassword ? "text" : "password"}
                  value={password}
                  onChange={(event) => setPassword(event.target.value)}
                  autoComplete={mode === "signup" ? "new-password" : "current-password"}
                  placeholder={
                    mode === "signup"
                      ? "Create a password (8+ chars)"
                      : "Enter your password"
                  }
                  aria-invalid={errors.password || undefined}
                  aria-describedby="auth-password-error"
                  className={INPUT_PASSWORD}
                />
                <button
                  type="button"
                  onClick={() => setShowPassword((value) => !value)}
                  aria-label={showPassword ? "Hide password" : "Show password"}
                  className="absolute right-2.5 inline-flex items-center justify-center rounded-[4px] p-1 text-slate transition-colors duration-150 hover:text-ink focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-slate"
                >
                  {showPassword ? <EyeOffIcon /> : <EyeIcon />}
                </button>
              </div>
            </label>
            <span
              id="auth-password-error"
              role="alert"
              className={errors.password ? ERROR : "hidden"}
            >
              Password must be at least 8 characters.
            </span>
          </div>

          {mode === "signup" && (
            <div className="flex flex-col gap-1.5">
              <label className="flex w-full flex-col gap-1.5">
                <span className={LABEL}>Confirm password</span>
                <div className="relative flex items-center">
                  <LockIcon className="pointer-events-none absolute left-3 h-[18px] w-[18px] text-slate" />
                  <input
                    type={showPassword ? "text" : "password"}
                    value={confirm}
                    onChange={(event) => setConfirm(event.target.value)}
                    autoComplete="new-password"
                    placeholder="Repeat the password"
                    aria-invalid={errors.confirm || undefined}
                    aria-describedby="auth-confirm-error"
                    className={INPUT_ICON}
                  />
                </div>
              </label>
              <span
                id="auth-confirm-error"
                role="alert"
                className={errors.confirm ? ERROR : "hidden"}
              >
                Passwords do not match.
              </span>
            </div>
          )}

          {mode === "signin" && (
            <div className="flex items-center justify-end gap-2 pt-1">
              <button
                type="button"
                onClick={openRecovery}
                className="rounded-[4px] text-[12px] font-medium text-slate underline underline-offset-4 transition-colors duration-150 hover:text-ink focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-slate"
              >
                Forgot Password?
              </button>
            </div>
          )}

          <button type="submit" disabled={submitting} className={`${PRIMARY_ACTION} mt-1`}>
            {submitting && <Spinner />}
            <span>{submitLabel}</span>
          </button>
        </form>

        <footer className="mt-6 border-t border-taupe pt-4 text-center">
          <p className="text-[13px] leading-[18px] text-slate">
            <span>{mode === "signup" ? "Already have an account?" : "New to Metacog?"}</span>
            <button
              type="button"
              onClick={() => switchMode(mode === "signup" ? "signin" : "signup")}
              className="ml-1 rounded-[4px] text-[12px] font-medium text-slate underline underline-offset-4 transition-colors duration-150 hover:text-ink focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-slate"
            >
              {mode === "signup" ? "Sign in" : "Create your account"}
            </button>
          </p>
        </footer>
      </>
    );
  }

  return (
    <div className="relative flex min-h-screen items-center justify-center overflow-hidden bg-ink px-4 py-12 font-jakarta text-ink antialiased selection:bg-slate selection:text-bone sm:px-8">
      <div className="absolute right-4 top-4 z-20 sm:right-6 sm:top-6">
        <ThemeSwitcher />
      </div>
      <div aria-hidden="true" className="pointer-events-none fixed inset-0 overflow-hidden">
        <img
          src="/images/hero-library.jpg"
          alt=""
          className="h-full w-full scale-105 object-cover opacity-60 blur-[10px] grayscale-[45%] contrast-110"
        />
        <div className="absolute inset-0 bg-ink/55" />
      </div>

      <main className="relative z-10 w-full max-w-md">
        <article className={CARD}>{renderBody()}</article>
      </main>
    </div>
  );
}
