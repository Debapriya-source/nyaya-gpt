const ALLOWED_HOST = /^(nyayagpt\.debapriyadas\.com|[a-z0-9-]+(\.[a-z0-9-]+)*\.vercel\.app|localhost|127\.0\.0\.1)$/i;

// Guests (no access code) must call from the app itself. Browsers always send
// Origin on a POST; scripts and other sites do not send an allowed one.
export function guestOriginAllowed(headers) {
  const source = headers.get("origin") || headers.get("referer");
  if (!source) return false;
  try {
    return ALLOWED_HOST.test(new URL(source).hostname);
  } catch {
    return false;
  }
}
