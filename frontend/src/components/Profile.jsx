"use client";
import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import GoogleSignInButton from "./GoogleSignInButton";
import { LogoFull } from "./Logo";

export const STATES = [
  "Andaman and Nicobar Islands", "Andhra Pradesh", "Arunachal Pradesh", "Assam", "Bihar",
  "Chandigarh", "Chhattisgarh", "Dadra and Nagar Haveli and Daman and Diu", "Delhi", "Goa",
  "Gujarat", "Haryana", "Himachal Pradesh", "Jammu and Kashmir", "Jharkhand", "Karnataka",
  "Kerala", "Ladakh", "Lakshadweep", "Madhya Pradesh", "Maharashtra", "Manipur", "Meghalaya",
  "Mizoram", "Nagaland", "Odisha", "Puducherry", "Punjab", "Rajasthan", "Sikkim", "Tamil Nadu",
  "Telangana", "Tripura", "Uttar Pradesh", "Uttarakhand", "West Bengal",
];
export const GENDERS = [
  ["woman", "Woman"],
  ["man", "Man"],
  ["another_gender", "Another gender"],
  ["prefer_not_to_say", "Prefer not to say"],
];
export const OPTIONAL_NOTE =
  "We only use these to suggest government schemes that may fit you. You can skip, and edit or clear them anytime in Settings.";
export const WELCOME_KEY = "nyaya.welcome.v1";

export function initials(name, email) {
  const base = (name || "").trim() || (email || "").split("@")[0] || "";
  const parts = base.split(/[\s._-]+/).filter(Boolean);
  const letters = parts.length > 1 ? parts[0][0] + parts[parts.length - 1][0] : base.slice(0, 2);
  return (letters || "?").toUpperCase();
}

export function passwordHint(password) {
  if (!password) return "Use at least 8 characters.";
  if (password.length < 8) return "Too short: use at least 8 characters.";
  const kinds = [/[a-z]/, /[A-Z]/, /\d/, /[^A-Za-z0-9]/].filter((r) => r.test(password)).length;
  if (password.length >= 12 && kinds >= 3) return "Strong password.";
  if (kinds >= 2) return "Good. A longer password with numbers or symbols is stronger.";
  return "Weak: mix upper and lower case letters, numbers or symbols.";
}

export function authError(error, action) {
  const msg = String(error?.message || "");
  const code = error?.code || "";
  if (code === "invalid_credentials" || /invalid login credentials/i.test(msg))
    return "Email or password is incorrect.";
  if (code === "email_not_confirmed" || /not confirmed/i.test(msg))
    return "Please confirm your email first. Check your inbox for the confirmation link.";
  if (code === "user_already_exists" || /already registered/i.test(msg))
    return "An account with this email already exists. Sign in instead, or use Google if you signed up with Google.";
  if (code === "weak_password" || /password should be/i.test(msg))
    return "Please choose a stronger password of at least 8 characters.";
  if (/rate limit|too many/i.test(msg) || error?.status === 429)
    return "Too many attempts. Please wait a few minutes and try again.";
  if (/failed to fetch|network/i.test(msg)) return "Could not reach the server. Check your connection.";
  if (action === "signup") return "Could not create your account. " + (msg || "Please try again.");
  return msg || "Something went wrong. Please try again.";
}

function openDialog(el) {
  if (!el || el.open) return;
  if (typeof el.showModal === "function") el.showModal();
  else el.setAttribute("open", "");
}

function Modal({ label, onClose, children, className = "" }) {
  const ref = useRef(null);
  useEffect(() => {
    openDialog(ref.current);
  }, []);
  return (
    <dialog
      ref={ref}
      className={"login authDialog " + className}
      aria-label={label}
      onCancel={(e) => {
        e.preventDefault();
        onClose();
      }}
    >
      <button type="button" className="link dialogClose" onClick={onClose}>
        Close
      </button>
      {children}
    </dialog>
  );
}

export function Welcome({ onSignUp, onSignIn, onGuest }) {
  return (
    <Modal label="Welcome to NyayaGPT" onClose={onGuest} className="welcome">
      <LogoFull />
      <h2>Welcome to NyayaGPT</h2>
      <p>
        Sign up or sign in to save your chats and notes, and so NyayaGPT can
        remember earlier questions in a conversation. You can also continue as a
        guest.
      </p>
      <div className="welcomeActions">
        <button type="button" className="action" onClick={onSignUp}>
          Sign up
        </button>
        <button type="button" className="outline" onClick={onSignIn}>
          Sign in
        </button>
        <button type="button" className="link" onClick={onGuest}>
          Continue as guest
        </button>
      </div>
    </Modal>
  );
}

const TITLES = {
  signup: "Create your account",
  signin: "Sign in",
  forgot: "Reset your password",
  sent: "Check your email",
};

// mode: "signup" | "signin" | "forgot" | "sent"
export function AuthDialog({ api, mode, setMode, onClose, google, notice }) {
  const [message, say] = useState("");
  const [info, setInfo] = useState("");
  const [busy, wait] = useState(false);
  const [password, setPassword] = useState("");
  const [sentTo, setSentTo] = useState("");
  const go = (m) => {
    say("");
    setInfo("");
    setMode(m);
  };
  async function run(fn) {
    wait(true);
    say("");
    try {
      await fn();
    } catch (e) {
      say(authError(e, mode));
    } finally {
      wait(false);
    }
  }
  const redirect = () => window.location.origin + "/";
  return (
    <Modal label={TITLES[mode]} onClose={onClose}>
      <LogoFull compact />
      <h2>{TITLES[mode]}</h2>
      {!api ? (
        <p>Accounts haven’t been configured yet. You can continue as a guest in this tab.</p>
      ) : mode === "sent" ? (
        <>
          <p role="status">
            {info || "Check your email for a link to continue."}
            {sentTo ? " (" + sentTo + ")" : ""}
          </p>
          <button type="button" className="link" onClick={() => go("signin")}>
            Back to sign in
          </button>
        </>
      ) : (
        <>
          {notice && <p className="subtle">{notice}</p>}
          {mode === "signup" && (
            <p>Save your chats and notes, and get follow-up questions answered in context.</p>
          )}
          {mode === "signin" && <p>Signed-in chats and notes are stored in your account.</p>}
          {mode === "forgot" && <p>Enter your email and we’ll send a link to choose a new password.</p>}
          <form
            onSubmit={(e) => {
              e.preventDefault();
              const f = e.currentTarget.elements;
              const email = f.email.value.trim();
              run(async () => {
                if (mode === "forgot") {
                  const { error } = await api.auth.resetPasswordForEmail(email, { redirectTo: redirect() });
                  if (error) throw error;
                  setSentTo(email);
                  setInfo("If an account exists for this email, a reset link is on its way. Check your inbox.");
                  setMode("sent");
                  return;
                }
                const pass = f.password.value;
                if (mode === "signin") {
                  const { error } = await api.auth.signInWithPassword({ email, password: pass });
                  if (error) throw error;
                  onClose();
                  return;
                }
                if (pass.length < 8) throw Error("Password should be at least 8 characters.");
                const name = f.name.value.trim();
                const { data, error } = await api.auth.signUp({
                  email,
                  password: pass,
                  options: { emailRedirectTo: redirect(), data: name ? { full_name: name } : undefined },
                });
                if (error) throw error;
                if (data?.user && Array.isArray(data.user.identities) && data.user.identities.length === 0) {
                  say("An account with this email already exists. Sign in instead, or use Google if you signed up with Google.");
                  return;
                }
                if (!data?.session) {
                  setSentTo(email);
                  setInfo("We sent a confirmation link to your email. Open it to finish creating your account.");
                  setMode("sent");
                } else onClose();
              });
            }}
          >
            {mode === "signup" && (
              <label>
                Name
                <input name="name" autoComplete="name" maxLength={80} />
              </label>
            )}
            <label>
              Email
              <input name="email" type="email" required autoComplete="email" />
            </label>
            {mode !== "forgot" && (
              <label>
                Password
                <input
                  name="password"
                  type="password"
                  required
                  minLength={mode === "signup" ? 8 : 1}
                  autoComplete={mode === "signup" ? "new-password" : "current-password"}
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                  aria-describedby={mode === "signup" ? "passwordHint" : undefined}
                />
                {mode === "signup" && (
                  <small id="passwordHint" className="subtle">
                    {passwordHint(password)}
                  </small>
                )}
              </label>
            )}
            <button disabled={busy} className="action">
              {mode === "signup" ? "Sign up" : mode === "signin" ? "Sign in" : "Send reset link"}
            </button>
            {google && mode !== "forgot" && (
              <GoogleSignInButton disabled={busy}
                onClick={() =>
                  run(async () => {
                    const { error } = await api.auth.signInWithOAuth({
                      provider: "google",
                      options: { redirectTo: redirect() },
                    });
                    if (error) throw error;
                  })
                }
              />
            )}
            <p role="alert" className="authError">{message}</p>
          </form>
          <div className="authLinks">
            {mode !== "signin" && (
              <button type="button" className="link" onClick={() => go("signin")}>
                Already have an account? Sign in
              </button>
            )}
            {mode !== "signup" && (
              <button type="button" className="link" onClick={() => go("signup")}>
                New here? Sign up
              </button>
            )}
            {mode === "signin" && (
              <button type="button" className="link" onClick={() => go("forgot")}>
                Forgot password?
              </button>
            )}
          </div>
        </>
      )}
    </Modal>
  );
}

function Avatar({ profile, user, size }) {
  const meta = user?.user_metadata || {};
  const photo = profile?.avatar_url || meta.avatar_url || meta.picture;
  const name = profile?.display_name || meta.full_name || meta.name;
  return (
    <span className="profileAvatar" style={size ? { width: size, height: size } : undefined} aria-hidden="true">
      {photo ? (
        // eslint-disable-next-line @next/next/no-img-element
        <img src={photo} alt="" referrerPolicy="no-referrer" />
      ) : (
        initials(name, user?.email)
      )}
    </span>
  );
}

export function AccountControls({ user, profile, saving, onSignIn, onSignUp, onSettings, onLogout, onFeedback, onDeleteAccount, note }) {
  const [open, setOpen] = useState(false);
  const box = useRef(null);
  const menu = useRef(null);
  useEffect(() => {
    if (!open) return;
    const away = (e) => {
      const t = e.target;
      if (box.current?.contains(t) || menu.current?.contains(t)) return;
      setOpen(false);
    };
    const esc = (e) => {
      if (e.key !== "Escape") return;
      setOpen(false);
      box.current?.querySelector(".avatarBtn")?.focus({ preventScroll: true });
    };
    document.addEventListener("pointerdown", away, true);
    document.addEventListener("mousedown", away, true);
    document.addEventListener("touchstart", away, true);
    document.addEventListener("keydown", esc);
    return () => {
      document.removeEventListener("pointerdown", away, true);
      document.removeEventListener("mousedown", away, true);
      document.removeEventListener("touchstart", away, true);
      document.removeEventListener("keydown", esc);
    };
  }, [open]);
  // The menu is portalled to <body> so clipped or stacked headers cannot hide it.
  useLayoutEffect(() => {
    if (!open) return;
    const place = () => {
      const anchor = box.current;
      const el = menu.current;
      if (!anchor || !el) return;
      const rect = anchor.getBoundingClientRect();
      // The hidden copy (desktop header on mobile, or vice versa) has no size.
      if (anchor.getClientRects().length === 0 && document.documentElement.getBoundingClientRect().width > 0) {
        setOpen(false);
        return;
      }
      const vv = window.visualViewport;
      const gap = 8;
      const vw = vv ? vv.width : window.innerWidth;
      const vh = vv ? vv.height : window.innerHeight;
      const left0 = vv ? vv.offsetLeft : 0;
      const top0 = vv ? vv.offsetTop : 0;
      const maxWidth = Math.max(160, vw - gap * 2);
      el.style.maxWidth = maxWidth + "px";
      const width = Math.min(el.offsetWidth || 220, maxWidth);
      let x = rect.right - width;
      x = Math.min(Math.max(x, left0 + gap), left0 + vw - width - gap);
      const below = rect.bottom + gap;
      const available = top0 + vh - below - gap;
      el.style.left = Math.round(Math.max(gap, x)) + "px";
      el.style.right = "auto";
      el.style.top = Math.round(below) + "px";
      el.style.maxHeight = Math.max(120, Math.floor(available)) + "px";
    };
    place();
    window.addEventListener("resize", place);
    window.addEventListener("scroll", place, true);
    window.visualViewport?.addEventListener("resize", place);
    window.visualViewport?.addEventListener("scroll", place);
    return () => {
      window.removeEventListener("resize", place);
      window.removeEventListener("scroll", place, true);
      window.visualViewport?.removeEventListener("resize", place);
      window.visualViewport?.removeEventListener("scroll", place);
    };
  }, [open]);
  if (!user)
    return (
      <span className="accountControls">
        {note}
        <button type="button" className="link" onClick={onSignIn}>
          Sign in
        </button>
        <button type="button" className="action signupBtn" onClick={onSignUp}>
          Sign up
        </button>
      </span>
    );
  const meta = user.user_metadata || {};
  const name = profile?.display_name || meta.full_name || meta.name || "";
  return (
    <span className="accountControls profileMenu" ref={box}>
      <button
        type="button"
        className="avatarBtn"
        aria-haspopup="menu"
        aria-expanded={open}
        aria-label="Account menu"
        onClick={() => setOpen((o) => !o)}
      >
        <Avatar profile={profile} user={user} />
      </button>
      {open && createPortal(
        <div className="menu menuPortal" role="menu" aria-label="Account" ref={menu}>
          <div className="menuHead">
            {name && <strong>{name}</strong>}
            <small>{user.email}</small>
            {saving && <small>Saving…</small>}
          </div>
          <button
            type="button"
            role="menuitem"
            onClick={() => {
              setOpen(false);
              onSettings();
            }}
          >
            Profile &amp; settings
          </button>
          {onFeedback && (
            <button
              type="button"
              role="menuitem"
              aria-haspopup="dialog"
              onClick={() => {
                setOpen(false);
                onFeedback(box.current?.querySelector(".avatarBtn") || null);
              }}
            >
              Send feedback
            </button>
          )}
          {onDeleteAccount && (
            <button
              type="button"
              role="menuitem"
              className="menuDanger"
              onClick={() => {
                setOpen(false);
                onDeleteAccount();
              }}
            >
              Delete account
            </button>
          )}
          <button
            type="button"
            role="menuitem"
            disabled={saving}
            onClick={() => {
              setOpen(false);
              onLogout();
            }}
          >
            {saving ? "Saving…" : "Log out"}
          </button>
        </div>,
        document.body,
      )}
    </span>
  );
}

function OptionalFields({ values, set }) {
  return (
    <>
      <label>
        <span>
          Date of birth <small className="optionalTag">Optional</small>
        </span>
        <input
          type="date"
          name="date_of_birth"
          max={new Date().toISOString().slice(0, 10)}
          value={values.date_of_birth || ""}
          onChange={(e) => set({ ...values, date_of_birth: e.target.value })}
        />
      </label>
      <label>
        <span>
          Gender <small className="optionalTag">Optional</small>
        </span>
        <select
          name="gender"
          value={values.gender || ""}
          onChange={(e) => set({ ...values, gender: e.target.value })}
        >
          <option value="">Not provided</option>
          {GENDERS.map(([v, l]) => (
            <option key={v} value={v}>
              {l}
            </option>
          ))}
        </select>
      </label>
      <label>
        <span>
          State / Union Territory <small className="optionalTag">Optional</small>
        </span>
        <select name="state" value={values.state || ""} onChange={(e) => set({ ...values, state: e.target.value })}>
          <option value="">Not provided</option>
          {STATES.map((s) => (
            <option key={s}>{s}</option>
          ))}
        </select>
      </label>
    </>
  );
}

export function Onboarding({ profile, user, onSave }) {
  const meta = user?.user_metadata || {};
  const [name, setName] = useState(profile?.display_name || meta.full_name || meta.name || "");
  const [values, set] = useState({ date_of_birth: "", gender: "", state: "" });
  const [busy, wait] = useState(false);
  const [message, say] = useState("");
  const photo = profile?.avatar_url || meta.avatar_url || meta.picture;
  async function finish(skip) {
    wait(true);
    say("");
    try {
      await onSave(
        skip
          ? { onboarding_completed_at: new Date().toISOString() }
          : {
              display_name: name.trim() || null,
              date_of_birth: values.date_of_birth || null,
              gender: values.gender || null,
              state: values.state || null,
              onboarding_completed_at: new Date().toISOString(),
            },
      );
    } catch {
      say("Could not save. You can skip for now and add these later in Settings.");
    } finally {
      wait(false);
    }
  }
  return (
    <Modal label="Welcome" onClose={() => finish(true)} className="onboarding">
      <h2>Welcome{name ? ", " + name.split(" ")[0] : ""}!</h2>
      <div className="onboardWho">
        <Avatar profile={{ ...(profile || {}), avatar_url: photo }} user={user} size={40} />
        <span>{user?.email}</span>
      </div>
      <form
        onSubmit={(e) => {
          e.preventDefault();
          finish(false);
        }}
      >
        <label>
          <span>
            Display name <small className="optionalTag">Optional</small>
          </span>
          <input value={name} maxLength={80} autoComplete="name" onChange={(e) => setName(e.target.value)} />
        </label>
        <OptionalFields values={values} set={set} />
        <p className="optionalNote">{OPTIONAL_NOTE}</p>
        <p role="alert" className="authError">{message}</p>
        <div className="row">
          <button type="button" className="outline" disabled={busy} onClick={() => finish(true)}>
            Skip
          </button>
          <button className="action" disabled={busy}>
            Save
          </button>
        </div>
      </form>
    </Modal>
  );
}

export function Settings({ profile, user, memories = [], memoryEnabled = true, onToggleMemory, onDeleteMemory, onClearMemories, onSave, onLogout, onDeleteAccount, onClose }) {
  const meta = user?.user_metadata || {};
  const [name, setName] = useState(profile?.display_name || meta.full_name || meta.name || "");
  const [values, set] = useState({
    date_of_birth: profile?.date_of_birth || "",
    gender: profile?.gender || "",
    state: profile?.state || "",
  });
  const [busy, wait] = useState(false);
  const [message, say] = useState("");
  async function save(patch) {
    wait(true);
    say("");
    try {
      await onSave(patch);
      say("Saved.");
    } catch {
      say("Could not save your changes. Please try again.");
    } finally {
      wait(false);
    }
  }
  return (
    <Modal label="Profile and settings" onClose={onClose} className="settings">
      <h2>Profile &amp; settings</h2>
      <div className="onboardWho">
        <Avatar profile={profile} user={user} size={40} />
        <span>{user?.email}</span>
      </div>
      <form
        onSubmit={(e) => {
          e.preventDefault();
          save({
            display_name: name.trim() || null,
            date_of_birth: values.date_of_birth || null,
            gender: values.gender || null,
            state: values.state || null,
          });
        }}
      >
        <label>
          Display name
          <input value={name} maxLength={80} autoComplete="name" onChange={(e) => setName(e.target.value)} />
        </label>
        <OptionalFields values={values} set={set} />
        <p className="optionalNote">{OPTIONAL_NOTE}</p>
        <p role="status" className="authError">{message}</p>
        <div className="row">
          <button
            type="button"
            className="link"
            disabled={busy}
            onClick={() => {
              set({ date_of_birth: "", gender: "", state: "" });
              save({ date_of_birth: null, gender: null, state: null });
            }}
          >
            Clear optional details
          </button>
          <button className="action" disabled={busy}>
            Save
          </button>
        </div>
      </form>
      <hr />
      <section className="memorySection" aria-label="What NyayaGPT remembers">
        <div className="memoryHeader">
          <h3>What NyayaGPT remembers</h3>
          {memories.length > 0 && onClearMemories && (
            <button
              type="button"
              className="link"
              disabled={busy}
              onClick={async () => {
                wait(true);
                try {
                  await onClearMemories();
                } finally {
                  wait(false);
                }
              }}
            >
              Clear all
            </button>
          )}
        </div>
        <label className="memoryToggle">
          <input
            type="checkbox"
            checked={memoryEnabled}
            disabled={busy || !onToggleMemory}
            onChange={async (e) => {
              wait(true);
              try {
                await onToggleMemory?.(e.target.checked);
              } finally {
                wait(false);
              }
            }}
          />
          <span>Remember helpful context across chats (state, occupation, ongoing matters)</span>
        </label>
        {memories.length > 0 ? (
          <ul className="memoryList">
            {memories.map((m) => (
              <li key={m.id} className="memoryItem">
                <div>
                  <span className="memoryBadge">{m.category}</span>
                  <span>{m.content}</span>
                </div>
                {onDeleteMemory && (
                  <button
                    type="button"
                    className="link"
                    aria-label={"Remove memory: " + m.content}
                    disabled={busy}
                    onClick={async () => {
                      wait(true);
                      try {
                        await onDeleteMemory(m.id);
                      } finally {
                        wait(false);
                      }
                    }}
                  >
                    Remove
                  </button>
                )}
              </li>
            ))}
          </ul>
        ) : (
          <p className="small subtle">
            {memoryEnabled
              ? "Nothing saved yet. As you chat, NyayaGPT remembers non-sensitive background context so you don’t have to repeat yourself."
              : "Memory is turned off. NyayaGPT will not save or use context from earlier chats."}
          </p>
        )}
      </section>
      <hr />
      <button type="button" className="outline" onClick={onLogout}>
        Log out
      </button>
      {onDeleteAccount && (
        <div className="dangerZone">
          <strong>Delete account</strong>
          <p className="small subtle">
            Permanently delete your account, profile and saved matters. You will be asked to confirm.
          </p>
          <button type="button" className="dangerOutline" onClick={onDeleteAccount}>
            Delete account…
          </button>
        </div>
      )}
    </Modal>
  );
}

export const DELETE_CONFIRM_WORD = "DELETE";
export const ACCOUNT_DELETED_KEY = "nyaya.accountDeleted";

// Strong confirmation before permanently deleting the signed-in account.
export function DeleteAccountDialog({ email, onDelete, onClose }) {
  const [typed, setTyped] = useState("");
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState("");
  const cancelRef = useRef(null);
  const confirmed = typed === DELETE_CONFIRM_WORD;
  useEffect(() => {
    cancelRef.current?.focus();
  }, []);
  async function run(e) {
    e.preventDefault();
    if (!confirmed || busy) return;
    setBusy(true);
    setMessage("");
    try {
      await onDelete();
    } catch {
      setMessage("Could not delete your account. Nothing was deleted. Please try again.");
      setBusy(false);
    }
  }
  const close = () => {
    if (!busy) onClose();
  };
  return (
    <Modal label="Delete account" onClose={close} className="deleteAccount">
      <h2>Delete your account?</h2>
      <p>
        This permanently deletes your NyayaGPT account{email ? " (" + email + ")" : ""}. This cannot be undone.
      </p>
      <ul className="deleteList">
        <li>Your profile and optional details (date of birth, gender, state)</li>
        <li>Your saved chats, matters, checklists and notes</li>
        <li>Your saved cross-chat memory</li>
        <li>Your sign-in account, so you will be signed out everywhere</li>
      </ul>
      <p className="small subtle">
        Feedback you sent is kept only in anonymous form, without any link to you.
      </p>
      <form onSubmit={run}>
        <label>
          Type <strong>DELETE</strong> to confirm
          <input
            name="confirm"
            value={typed}
            autoComplete="off"
            autoCapitalize="characters"
            spellCheck={false}
            disabled={busy}
            onChange={(e) => setTyped(e.target.value)}
          />
        </label>
        <p role="alert" className="authError">{message}</p>
        <div className="row deleteActions">
          <button ref={cancelRef} type="button" className="outline" onClick={close} disabled={busy}>
            Cancel
          </button>
          <button type="submit" className="dangerBtn" disabled={!confirmed || busy}>
            {busy ? "Deleting…" : "Delete my account"}
          </button>
        </div>
      </form>
    </Modal>
  );
}
