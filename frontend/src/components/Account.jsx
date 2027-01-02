"use client";
import { useEffect, useRef, useState } from "react";
import { createClient } from "@supabase/supabase-js";
import Guide from "./Guide";
import { BrandSplash } from "./LogoLoader";
import {
  Welcome,
  AuthDialog,
  AccountControls,
  Onboarding,
  Settings,
  DeleteAccountDialog,
  ACCOUNT_DELETED_KEY,
  WELCOME_KEY,
} from "./Profile";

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
  const [profile, setProfile] = useState(null);
  const [memories, setMemories] = useState([]);
  const [authMode, setAuthMode] = useState(null); // "signup" | "signin" | "forgot" | "sent"
  const [welcome, setWelcome] = useState(false);
  const [settings, setSettings] = useState(false);
  const [deleteAccount, setDeleteAccount] = useState(false);
  const [deletedNotice, setDeletedNotice] = useState(false);
  const [feedbackRequest, setFeedbackRequest] = useState(null);
  const [google, setGoogle] = useState(false);
  const [elsewhere, setElsewhere] = useState(false);
  useEffect(() => {
    Promise.resolve().then(() => {
      setGoogle(googleEnabled());
      setElsewhere(!officialSite());
      let dismissed = false;
      try {
        dismissed = localStorage.getItem(WELCOME_KEY) === "1";
      } catch {}
      // Supabase sends sign-in links back with ?code= or an error; don't cover those.
      const returning = /[?&#](code|error|error_description)=/.test(
        location.search + location.hash,
      );
      if (!dismissed && !returning) setWelcome(true);
    });
  }, []);
  useEffect(() => {
    Promise.resolve().then(() => {
      try {
        if (sessionStorage.getItem(ACCOUNT_DELETED_KEY) === "1") {
          sessionStorage.removeItem(ACCOUNT_DELETED_KEY);
          setDeletedNotice(true);
          setWelcome(false);
        }
      } catch {}
    });
  }, []);
  const dismissWelcome = () => {
    setWelcome(false);
    try {
      localStorage.setItem(WELCOME_KEY, "1");
    } catch {}
  };
  // Keep the splash through the first client render without adding a waiting period.
  const [firstRender, setFirstRender] = useState(false);
  useEffect(() => {
    const frame = requestAnimationFrame(() => setFirstRender(true));
    return () => cancelAnimationFrame(frame);
  }, []);

  const userId = session?.user?.id;
  useEffect(() => {
    let live = true;
    if (!userId || !session?.api) {
      Promise.resolve().then(() => { if (live) { setProfile(null); setMemories([]); } });
      return;
    }
    const api = session.api;
    const user = session.user;
    (async () => {
      try {
        let { data } = await api.from("profiles").select("*").eq("id", userId).maybeSingle();
        if (!data) {
          // The sign-up trigger normally creates this row; create it if missing.
          const meta = user.user_metadata || {};
          await api.from("profiles").upsert(
            {
              id: userId,
              display_name: meta.full_name || meta.name || null,
              avatar_url: meta.avatar_url || meta.picture || null,
            },
            { onConflict: "id", ignoreDuplicates: true },
          );
          ({ data } = await api.from("profiles").select("*").eq("id", userId).maybeSingle());
        }
        if (live) setProfile(data || null);
        const { data: memRows } = await api
          .from("user_memory")
          .select("id,category,content,updated_at")
          .eq("user_id", userId)
          .order("updated_at", { ascending: false })
          .limit(30);
        if (live) setMemories(Array.isArray(memRows) ? memRows : []);
      } catch {
        if (live) {
          setProfile(null);
          setMemories([]);
        }
      }
    })();
    return () => {
      live = false;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [userId]);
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
  if (!session || !firstRender) return <BrandSplash />;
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
  async function saveProfile(patch) {
    const api = session.api;
    const id = session.user.id;
    const row = { id, ...patch, updated_at: new Date().toISOString() };
    const data = await checked(
      api.from("profiles").upsert(row, { onConflict: "id" }).select().maybeSingle(),
    );
    setProfile(data || { ...(profile || {}), ...patch });
  }
  async function addMemories(items) {
    if (!user || !api || !Array.isArray(items) || !items.length) return;
    if (profile?.memory_enabled === false) return;
    const existing = new Set(memories.map((m) => (m.category + ":" + m.content).toLowerCase()));
    const fresh = items.filter((i) => i?.content && !existing.has((i.category + ":" + i.content).toLowerCase()));
    if (!fresh.length) return;
    const cap = Math.max(0, 25 - memories.length);
    const toInsert = fresh.slice(0, cap).map((i) => ({
      user_id: user.id,
      category: i.category || "context",
      content: String(i.content).slice(0, 220),
    }));
    if (!toInsert.length) return;
    try {
      const { data } = await api.from("user_memory").insert(toInsert).select("id,category,content,updated_at");
      if (Array.isArray(data) && data.length) {
        setMemories((prev) => [...data, ...prev].slice(0, 30));
      }
    } catch {}
  }
  async function deleteMemory(id) {
    if (!user || !api || !id) return;
    await checked(api.from("user_memory").delete().eq("id", id).eq("user_id", user.id));
    setMemories((prev) => prev.filter((m) => m.id !== id));
  }
  async function clearMemories() {
    if (!user || !api) return;
    await checked(api.from("user_memory").delete().eq("user_id", user.id));
    setMemories([]);
  }
  async function toggleMemory(enabled) {
    await saveProfile({ memory_enabled: Boolean(enabled) });
  }
  const signOutNow = () => signOut(session.api.auth);
  async function deleteMyAccount() {
    if (!user || !api) throw new Error("Not signed in");
    // Let queued saves finish first so nothing is written after deletion.
    try {
      await pending.current;
    } catch {}
    const { error: rpcError } = await api.rpc("delete_my_account");
    if (rpcError) throw rpcError;
    try {
      await api.auth.signOut({ scope: "local" });
    } catch {}
    try {
      sessionStorage.removeItem(guestKey);
      // Remove any Supabase auth session left in this tab.
      for (const key of Object.keys(sessionStorage))
        if (/^sb-.*-auth-token/.test(key)) sessionStorage.removeItem(key);
      sessionStorage.setItem(ACCOUNT_DELETED_KEY, "1");
    } catch {}
    location.replace("/");
  }
  const note =
    elsewhere && !user ? (
      <small className="subtle originNote">
        Sign-in is available at{" "}
        <a className="link" href="https://nyayagpt.debapriyadas.com">
          nyayagpt.debapriyadas.com
        </a>
      </small>
    ) : null;
  return (
    <>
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
        if (user) signOutNow();
        else location.reload();
      }}
      account={
        <AccountControls
          user={user}
          profile={profile}
          saving={saving}
          note={note}
          onSignIn={() => setAuthMode("signin")}
          onSignUp={() => setAuthMode("signup")}
          onSettings={() => setSettings(true)}
          onFeedback={(returnFocus) => setFeedbackRequest({ returnFocus })}
          onDeleteAccount={() => setDeleteAccount(true)}
          onLogout={signOutNow}
        />
      }
      signedIn={!!user}
      userEmail={user?.email}
      feedbackRequest={feedbackRequest}
      getAccessToken={
        user
          ? async () => (await session.api.auth.getSession()).data.session?.access_token || null
          : undefined
      }
      profileHint={user ? profile : null}
      onAddMemories={user && profile?.memory_enabled !== false ? addMemories : undefined}
      error={error}
    />
    {!user && welcome && !authMode && (
      <Welcome
        onSignUp={() => {
          dismissWelcome();
          setAuthMode("signup");
        }}
        onSignIn={() => {
          dismissWelcome();
          setAuthMode("signin");
        }}
        onGuest={dismissWelcome}
      />
    )}
    {!user && authMode && (
      <AuthDialog
        api={session.api}
        mode={authMode}
        setMode={setAuthMode}
        google={google}
        onClose={() => setAuthMode(null)}
      />
    )}
    {user && profile && !profile.onboarding_completed_at && !session.failed && (
      <Onboarding profile={profile} user={user} onSave={saveProfile} />
    )}
    {user && settings && (
      <Settings
        profile={profile}
        user={user}
        memories={memories}
        memoryEnabled={profile?.memory_enabled !== false}
        onToggleMemory={toggleMemory}
        onDeleteMemory={deleteMemory}
        onClearMemories={clearMemories}
        onSave={saveProfile}
        onLogout={signOutNow}
        onDeleteAccount={() => {
          setSettings(false);
          setDeleteAccount(true);
        }}
        onClose={() => setSettings(false)}
      />
    )}
    {user && deleteAccount && (
      <DeleteAccountDialog
        email={user.email}
        onDelete={deleteMyAccount}
        onClose={() => setDeleteAccount(false)}
      />
    )}
    {deletedNotice && (
      <div className="accountNotice" role="status">
        <span>Your account was deleted.</span>
        <button type="button" className="link" onClick={() => setDeletedNotice(false)} aria-label="Dismiss notice">
          Dismiss
        </button>
      </div>
    )}
    </>
  );
}
