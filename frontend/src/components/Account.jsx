"use client";
import { useEffect, useRef, useState } from "react";
import { createClient } from "@supabase/supabase-js";
import Guide from "./Guide";

// Only the official origin may default to the hosted project.
const officialSite = () => location.origin === "https://nyayagpt.debapriyadas.com";
const googleEnabled = () =>
  (process.env.NEXT_PUBLIC_GOOGLE_LOGIN ?? (officialSite() ? "1" : "0")) === "1";

let client;
function connect() {
  let url = process.env.NEXT_PUBLIC_SUPABASE_URL;
  let key = process.env.NEXT_PUBLIC_SUPABASE_PUBLISHABLE_KEY;
  if (!url && !key && officialSite()) {
    url = "https://jqffogzgwtxyshpdtwib.supabase.co";
    key = "sb_publishable_q6T5MGGhzoGJunib574LHw_Jr2KACrc";
  }
  if (!url || !key) return null;
  return (client ??= createClient(url, key, {
    auth: { storage: sessionStorage, flowType: "pkce" },
  }));
}
const redirect = () => location.origin + "/";
const signOut = async (auth) => {
  const { error } = await auth.signOut({ scope: "local" });
  if (error) alert("Could not sign out. Close this tab to end this session.");
};
async function checked(request) {
  const { data, error } = await request;
  if (error) throw error;
  return data;
}
function Recovery({ api }) {
  const [message, say] = useState("");
  return (
    <div className="wide">
      <h1>Choose a new password</h1>
      <form
        onSubmit={async (e) => {
          e.preventDefault();
          try {
            await checked(
              api.auth.updateUser({
                password: e.currentTarget.elements.password.value,
              }),
            );
            location.replace("/");
          } catch {
            say("Unable to update your password. Try a new reset link.");
          }
        }}
      >
        <label>
          New password
          <input
            type="password"
            name="password"
            minLength={8}
            autoComplete="new-password"
            required
          />
        </label>
        <button className="action">Update password</button>
        <p role="alert">{message}</p>
      </form>
      <button onClick={() => signOut(api.auth)}>Cancel and sign out</button>
    </div>
  );
}
const guestKey = "nyaya.guest.v1";
function guest() {
  try {
    const saved = JSON.parse(sessionStorage.getItem(guestKey));
    if (saved?.expires > Date.now()) return saved.records;
    sessionStorage.removeItem(guestKey);
  } catch {}
  return [];
}
export default function Account({ cloud, answers }) {
  const pending = useRef(Promise.resolve());
  const latest = useRef(new Map());
  const [saving, markSaving] = useState(false);
  useEffect(() => {
    if (!saving) return;
    function warn(e) {
      e.preventDefault();
      e.returnValue = true;
    }
    window.addEventListener("beforeunload", warn);
    return () => window.removeEventListener("beforeunload", warn);
  }, [saving]);
  const [session, set] = useState(null),
    [error, report] = useState("");
  useEffect(() => {
    let live = true,
      version = 0,
      stop;
    const api = connect();
    const local = () => ({ initial: guest(), api });
    if (!api) {
      Promise.resolve().then(() => live && set(local()));
      return;
    }
    let active;
    const { data } = api.auth.onAuthStateChange((event, session) => {
      const user = session?.user;
      if (event === "PASSWORD_RECOVERY") {
        version++;
        active = user?.id;
        set({ api, recovery: true });
        return;
      }
      if (active === (user?.id ?? null)) return;
      active = user?.id ?? null;
      const ticket = ++version;
      report("");
      if (!user) {
        set(local());
        return;
      }
      set(null);
      setTimeout(async () => {
        if (!live || ticket !== version) return;
        try {
          await pending.current;
          const rows = await checked(
            api
              .from("nyaya_matters")
              .select("id,payload")
              .eq("owner_id", user.id)
              .order("updated_at", { ascending: false }),
          );
          const initial = rows.map((row) => ({ ...row.payload, id: row.id }));
          if (live && ticket === version) set({ user, api, initial });
        } catch {
          if (live && ticket === version) set({ api, user, failed: true });
        }
      }, 0);
    });
    stop = () => data.subscription.unsubscribe();
    return () => {
      live = false;
      stop?.();
    };
  }, []);
  if (!session) return <p className="subtle">Opening NyayaGPT…</p>;
  const { user, api, initial } = session;
  if (session.recovery) return <Recovery api={api} />;
  if (session.failed)
    return (
      <div className="wide">
        Could not load your matters.{" "}
        <button onClick={() => location.reload()}>Retry</button>{" "}
        <button onClick={() => signOut(api.auth)}>Sign out</button>
      </div>
    );
  async function persist(records, changed, removed) {
    try {
      if (!user) {
        if (records.length)
          sessionStorage.setItem(
            guestKey,
            JSON.stringify({ records, expires: Date.now() + 1800000 }),
          );
        else sessionStorage.removeItem(guestKey);
      } else if (removed) {
        await checked(
          api
            .from("nyaya_matters")
            .delete()
            .eq("owner_id", user.id)
            .eq("id", removed),
        );
      } else {
        await checked(
          api
            .from("nyaya_matters")
            .upsert(
              {
                owner_id: user.id,
                id: changed.id,
                payload: changed,
                updated_at: new Date().toISOString(),
              },
              { onConflict: "owner_id,id" },
            ),
        );
      }
    } catch {
      report(
        "Changes could not be saved. Keep this tab open and check your connection or storage.",
      );
    }
  }
  return (
    <Guide
      key={user?.id || "guest"}
      cloud={cloud}
      answers={answers}
      initial={initial}
      persist={(...args) => {
        if (!user) return persist(...args);
        const key = user.id + "/" + (args[2] || args[1].id);
        latest.current.set(key, args);
        markSaving(true);
        pending.current = pending.current.then(async () => {
          if (latest.current.get(key) !== args) return;
          await persist(...args);
          if (latest.current.get(key) === args) latest.current.delete(key);
          if (!latest.current.size) markSaving(false);
        });
        return pending.current;
      }}
      idle={() => {
        if (user) signOut(api.auth);
        else location.reload();
      }}
      account={<Login api={api} user={user} saving={saving} />}
      signedIn={!!user}
      error={error}
    />
  );
}

function Login({ api, user, saving }) {
  const [mode, change] = useState("Sign in"),
    [elsewhere, setElsewhere] = useState(false),
    [message, say] = useState(""),
    [busy, wait] = useState(false);
  useEffect(() => {
    const check = () => setElsewhere(!officialSite());
    Promise.resolve().then(check);
  }, []);
  if (user)
    return (
      <button
        className="link"
        disabled={saving}
        onClick={() => signOut(api.auth)}
      >
        {saving ? "Saving…" : "Sign out"}
      </button>
    );
  async function run(action) {
    wait(true);
    say("");
    try {
      await action();
    } catch {
      say(
        "Could not continue. Check your email, password and connection, then try again.",
      );
    } finally {
      wait(false);
    }
  }
  return (
    <>
      {elsewhere && (
        <small className="subtle originNote">
          Sign-in is available at{" "}
          <a className="link" href="https://nyayagpt.debapriyadas.com">
            nyayagpt.debapriyadas.com
          </a>
        </small>
      )}
      <button
        className="link"
        onClick={() => document.getElementById("login").showModal()}
      >
        Sign in
      </button>
      <dialog id="login" className="login">
        <button
          className="link"
          style={{ float: "right" }}
          onClick={(e) => e.currentTarget.closest("dialog").close()}
        >
          Close
        </button>
        <h2>{mode}</h2>
        {!api ? (
          <p>
            Accounts haven’t been configured yet. You can continue as a guest in
            this tab.
          </p>
        ) : (
          <>
            <p>
              Signed-in chats and notes are stored in your account. Guest chats
              stay in this tab.
            </p>
            <form
              onSubmit={(e) => {
                e.preventDefault();
                const { email, password } = e.currentTarget.elements;
                run(async () => {
                  if (mode === "Reset password") {
                    await checked(
                      api.auth.resetPasswordForEmail(email.value.trim(), {
                        redirectTo: redirect(),
                      }),
                    );
                    say(
                      "Check your inbox for a reset link if you have an account.",
                    );
                    return;
                  }
                  const credentials = {
                    email: email.value.trim(),
                    password: password.value,
                  };
                  if (mode === "Sign in")
                    await checked(api.auth.signInWithPassword(credentials));
                  else {
                    const data = await checked(
                      api.auth.signUp({
                        ...credentials,
                        options: { emailRedirectTo: redirect() },
                      }),
                    );
                    if (!data.session)
                      say(
                        "Check your email to confirm your account, then sign in.",
                      );
                  }
                });
              }}
            >
              <label>
                Email
                <input
                  name="email"
                  type="email"
                  required
                  autoComplete="email"
                />
              </label>
              {mode !== "Reset password" && (
                <label>
                  Password
                  <input
                    name="password"
                    type="password"
                    required
                    minLength={mode === "Create account" ? 8 : 1}
                    autoComplete={
                      mode === "Sign in" ? "current-password" : "new-password"
                    }
                  />
                </label>
              )}
              <button disabled={busy} className="action">
                {mode}
              </button>
              {googleEnabled() && (
                <button
                  disabled={busy}
                  className="outline"
                  type="button"
                  onClick={() =>
                    run(() =>
                      checked(
                        api.auth.signInWithOAuth({
                          provider: "google",
                          options: { redirectTo: redirect() },
                        }),
                      ),
                    )
                  }
                >
                  Continue with Google
                </button>
              )}
              {["Sign in", "Create account", "Reset password"]
                .filter((m) => m !== mode)
                .map((m) => (
                  <button
                    key={m}
                    disabled={busy}
                    className="link"
                    type="button"
                    onClick={() => {
                      change(m);
                      say("");
                    }}
                  >
                    {m}
                  </button>
                ))}
              <span role="alert">{message}</span>
            </form>
          </>
        )}
      </dialog>
    </>
  );
}
