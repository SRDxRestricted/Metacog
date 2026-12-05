import { useEffect, useRef, useState } from "react";
import type { FormEvent } from "react";
import { ThemeSwitcher } from "./ThemeSwitcher";

const EMAIL_PATTERN = /^[^\s@]+@[^\s@]+\.[^\s@]+$/;

type Mode = "signin" | "signup";
type View = "auth" | "forgot";
type FieldErrors = {
  fullName?: boolean;
  email?: boolean;
  password?: boolean;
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
const OAUTH_ACTION =
  "inline-flex w-full items-center justify-center gap-2.5 rounded-[4px] border border-slate bg-paper px-4 py-2.5 text-[14px] font-semibold text-ink transition-colors duration-150 hover:bg-ink hover:text-bone focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-slate";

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

function GoogleIcon() {
  return (
    <svg width="18" height="18" viewBox="0 0 24 24" fill="none" aria-hidden="true">
      <path
        d="M21.805 10.023H12.18v3.955h5.515c-.238 1.275-.96 2.355-2.047 3.078v2.558h3.312c1.937-1.784 3.055-4.41 3.055-7.535 0-.695-.063-1.365-.21-2.056Z"
        fill="currentColor"
      />
      <path
        d="M12.18 22c2.765 0 5.085-.916 6.78-2.486l-3.312-2.558c-.916.615-2.088.978-3.468.978-2.665 0-4.922-1.8-5.73-4.218H3.033v2.64C4.718 19.705 8.18 22 12.18 22Z"
        fill="currentColor"
        opacity="0.8"
      />
      <path
        d="M6.45 13.716a5.98 5.98 0 0 1 0-3.432v-2.64H3.033a9.992 9.992 0 0 0 0 8.712l3.417-2.64Z"
        fill="currentColor"
        opacity="0.65"
      />
      <path
        d="M12.18 6.066c1.504 0 2.854.517 3.916 1.532l2.938-2.938C17.26 3.005 14.94 2 12.18 2 8.18 2 4.718 4.295 3.033 7.644l3.417 2.64c.808-2.418 3.065-4.218 5.73-4.218Z"
        fill="currentColor"
        opacity="0.9"
      />
    </svg>
  );
}

function GitHubIcon() {
  return (
    <svg width="18" height="18" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
      <path
        fillRule="evenodd"
        clipRule="evenodd"
        d="M12 2C6.477 2 2 6.484 2 12.017c0 4.425 2.865 8.18 6.839 9.504.5.092.682-.217.682-.483 0-.237-.008-.868-.013-1.703-2.782.605-3.369-1.343-3.369-1.343-.454-1.158-1.11-1.466-1.11-1.466-.908-.62.069-.608.069-.608 1.003.07 1.53 1.032 1.53 1.032.892 1.53 2.341 1.088 2.91.832.092-.647.35-1.088.636-1.338-2.22-.253-4.555-1.113-4.555-4.951 0-1.093.39-1.988 1.029-2.688-.103-.253-.446-1.272.098-2.65 0 0 .84-.27 2.75 1.026A9.564 9.564 0 0 1 12 6.844a9.59 9.59 0 0 1 2.504.337c1.909-1.296 2.747-1.027 2.747-1.027.546 1.379.202 2.398.1 2.651.64.7 1.028 1.595 1.028 2.688 0 3.848-2.339 4.695-4.566 4.943.359.309.678.92.678 1.855 0 1.338-.012 2.419-.012 2.747 0 .268.18.58.688.482A10.019 10.019 0 0 0 22 12.017C22 6.484 17.522 2 12 2Z"
      />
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

export function AuthPage() {
  const [mode, setMode] = useState<Mode>(initialMode);
  const [view, setView] = useState<View>("auth");
  const [fullName, setFullName] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [showPassword, setShowPassword] = useState(false);
  const [remember, setRemember] = useState(false);
  const [errors, setErrors] = useState<FieldErrors>({});
  const [submitting, setSubmitting] = useState(false);
  const [notice, setNotice] = useState<string | null>(null);

  const [recoveryEmail, setRecoveryEmail] = useState("");
  const [recoveryEmailError, setRecoveryEmailError] = useState(false);
  const [recoverySending, setRecoverySending] = useState(false);
  const [recoverySent, setRecoverySent] = useState(false);

  const timers = useRef<number[]>([]);

  useEffect(() => {
    const previousTitle = document.title;
    document.title = "Resume Your Journey — Metacog";

    return () => {
      document.title = previousTitle;
    };
  }, []);

  useEffect(() => {
    const pending = timers.current;

    return () => {
      pending.forEach((timer) => window.clearTimeout(timer));
    };
  }, []);

  function later(callback: () => void, delay: number) {
    timers.current.push(window.setTimeout(callback, delay));
  }

  function switchMode(next: Mode) {
    setMode(next);
    setView("auth");
    setErrors({});
    setNotice(null);
  }

  function openRecovery() {
    setView("forgot");
    setErrors({});
    setNotice(null);
    setRecoverySent(false);
    setRecoveryEmailError(false);

    if (!recoveryEmail && email.trim()) {
      setRecoveryEmail(email.trim());
    }
  }

  function handleSubmit(event: FormEvent<HTMLFormElement>) {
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

    setErrors(next);
    setNotice(null);

    if (next.fullName || next.email || next.password) {
      return;
    }

    setSubmitting(true);

    later(() => {
      setSubmitting(false);
      setNotice(
        mode === "signup"
          ? "Account created. Entering your Knowledge Hub..."
          : "Authenticated. Entering your Knowledge Hub...",
      );
    }, 1100);
  }

  function handleRecovery(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();

    if (recoverySending) {
      return;
    }

    setRecoverySent(false);

    if (!EMAIL_PATTERN.test(recoveryEmail.trim())) {
      setRecoveryEmailError(true);
      return;
    }

    setRecoveryEmailError(false);
    setRecoverySending(true);

    later(() => {
      setRecoverySending(false);
      setRecoverySent(true);
    }, 900);
  }

  function handleOAuth(provider: string) {
    setNotice(`Connecting with ${provider}...`);
  }

  const submitLabel = submitting
    ? mode === "signup"
      ? "Creating Account..."
      : "Signing In..."
    : mode === "signup"
      ? "Create Account"
      : "Sign In";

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
        <article className={CARD}>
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

          {notice && (
            <div
              role="status"
              className="mb-4 flex items-center gap-2 rounded-[4px] border border-slate bg-ink p-4 text-bone"
            >
              <CheckIcon className="h-5 w-5 shrink-0" />
              <span className="text-[13px] leading-[18px]">{notice}</span>
            </div>
          )}

          {view === "auth" ? (
            <>
              <div className="mb-6 grid grid-cols-1 gap-2">
                <button
                  type="button"
                  onClick={() => handleOAuth("Google")}
                  className={OAUTH_ACTION}
                >
                  <GoogleIcon />
                  <span>Continue with Google</span>
                </button>

                <button
                  type="button"
                  onClick={() => handleOAuth("GitHub")}
                  className={OAUTH_ACTION}
                >
                  <GitHubIcon />
                  <span>Continue with GitHub</span>
                </button>
              </div>

              <div className="mb-6 flex items-center gap-2" role="separator">
                <span className="h-px flex-1 bg-taupe" />
                <span className="text-[12px] font-medium tracking-[0.25px] text-slate">
                  {mode === "signup" ? "or sign up with email" : "or sign in with email"}
                </span>
                <span className="h-px flex-1 bg-taupe" />
              </div>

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
                  <span
                    id="auth-email-error"
                    role="alert"
                    className={errors.email ? ERROR : "hidden"}
                  >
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

                {mode === "signin" && (
                  <div className="flex items-center justify-between gap-2 pt-1">
                    <label className="inline-flex cursor-pointer select-none items-center gap-2">
                      <input
                        type="checkbox"
                        checked={remember}
                        onChange={(event) => setRemember(event.target.checked)}
                        className="h-4 w-4 rounded-[4px] border border-slate accent-ink focus:ring-2 focus:ring-slate focus:ring-offset-0"
                      />
                      <span className="text-[13px] leading-[18px] text-ink">Remember me</span>
                    </label>

                    <button
                      type="button"
                      onClick={openRecovery}
                      className="rounded-[4px] text-[12px] font-medium text-slate underline underline-offset-4 transition-colors duration-150 hover:text-ink focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-slate"
                    >
                      Forgot Password?
                    </button>
                  </div>
                )}

                <button
                  type="submit"
                  disabled={submitting}
                  className={`${PRIMARY_ACTION} mt-1`}
                >
                  {submitting && <Spinner />}
                  <span>{submitLabel}</span>
                </button>
              </form>

              <footer className="mt-6 border-t border-taupe pt-4 text-center">
                <p className="text-[13px] leading-[18px] text-slate">
                  <span>
                    {mode === "signup" ? "Already have an account?" : "New to Metacog?"}
                  </span>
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
          ) : (
            <>
              <form noValidate onSubmit={handleRecovery} className="flex flex-col gap-4">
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
                        aria-invalid={recoveryEmailError || undefined}
                        aria-describedby="auth-recovery-error"
                        className={INPUT_ICON}
                      />
                    </div>
                  </label>
                  <span
                    id="auth-recovery-error"
                    role="alert"
                    className={recoveryEmailError ? ERROR : "hidden"}
                  >
                    Enter the email associated with your Metacog account.
                  </span>
                </div>

                {recoverySent && (
                  <div
                    role="status"
                    className="rounded-[4px] border border-slate bg-bone p-4 text-ink"
                  >
                    <p className="text-[13px] leading-[18px]">
                      Recovery link dispatched. Check your inbox within 2 minutes.
                    </p>
                  </div>
                )}

                <button type="submit" disabled={recoverySending} className={PRIMARY_ACTION}>
                  {recoverySending && <Spinner />}
                  <span>{recoverySending ? "Sending..." : "Send Recovery Link"}</span>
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
          )}
        </article>
      </main>
    </div>
  );
}
