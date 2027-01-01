# NyayaGPT v3 pilot

The complete Next.js deployment root is `frontend` on branch `v3`. The Python backend, Docker configuration, and PDFs outside this folder belong to the previous version. Do not run them for this app. The legacy BNS file is a bill.

## Local checks

Use Node 22. Run `npm ci`, `npm test`, `npm run lint`, `npm run build`, then `npm start -- -H 127.0.0.1 -p 3033` here. Use `npm run dev -- -p 3033` during development.

## Vercel Hobby

Use your own personal Vercel team and a separate Next.js project. Set the root to frontend, select the v3 branch, use the lockfile with npm ci and keep default build and output settings. From this directory an authenticated Vercel CLI can instead create a preview via `vercel deploy`. Do not point the existing portfolio project at this folder. Confirm the team and preview protection before publishing. No mandatory environment variables, database, paid jobs or external inference. The static page includes search metadata. The optional function runs in bom1 with a 15 second limit. Check Hobby eligibility, team usage and actual deployment output before launch.

The optional private topic matcher requires GROQ_API_KEY, GROQ_MODEL (a supported chat model) and NYAYA_ACCESS_CODE (a random private pilot secret at least 20 characters long). Set server-only variables and rebuild. Never expose the API key in the client. Entering the pilot code enables transfer of unmatched questions to Groq. Pattern redaction is incomplete. Use synthetic questions only. The access code is a pilot gate, not a distributed rate limiter. Keep this function disabled for public use until you have quota enforcement, abuse controls, privacy review and provider controls. No free usage guarantee.

## Evidence and evaluation

- Constitutional summaries refer to the Legislative Department edition of 11 November 2025, PDF pages 69, 75 and 79. The app includes short authored summaries, not an interpretation of current judgments.
- BNS section names and term frequencies come from the NCRB Sankalan page. Rebuild with Python 3 using `python scripts/index_bns.py` or pass the path of a local UTF-8 snapshot. The JSON includes its input digest. Compare source changes manually and verify headings, amendments, commencement and links before releasing. Do not assume a consolidated current text.
- Safety and jurisdiction checks precede general lookup. Explicit Act plus section bypasses ranking. Topic searches use heading boosts, BM25-style term scoring, and curated vocabulary. Ranked matches are research links, not legal conclusions. The model can suggest only a fixed topic, never write citations. No automatic application of law to personal facts.
- Tests cover the 358 anchor mappings, selected example queries and refusals. They are development regression tests. They do not independently validate source completeness, legal accuracy or performance on real user questions.
- Before public use, have an Indian legal reviewer prepare a blind set covering ambiguous facts, current amendments, historical cases, state rules, exceptions, unsupported questions and emergencies. Assess first and top-three citation recall, wrong-law rates, false abstentions and unsafe guidance separately. Audit the underlying provisions and scheme rules. Any unsupported substantive answer blocks launch.


## Chat and optional accounts

Guest conversations autosave in sessionStorage for this tab. Refresh restores the most recent open matter. Clear session removes guest records. Inactivity clears the tab after 30 minutes. Chat history provides a timeline only. Each question runs through retrieval independently. The first meaningful question supplies a short title until the user renames it.

### Supabase setup

1. The Nyaya GPT hosted project already has all three migrations. Do not reapply them. For a fresh project, use supabase/migrations/20270101161037_nyaya_matters.sql. The two subsequent migrations create and remove a public test table. The first migration creates public.nyaya_matters and restricts each authenticated user to their own rows. Verify the policies with two test accounts before use.
2. In Authentication enable Email and set the site URL to https://nyayagpt.debapriyadas.com. Allow the exact root URL with trailing slash for redirects. For development add http://localhost:3000/. The PKCE flow keeps state in session storage. Open reset links in the original browser tab.
3. Configure NEXT_PUBLIC_SUPABASE_URL and NEXT_PUBLIC_SUPABASE_PUBLISHABLE_KEY in the build environment and rebuild. Use the public project URL and publishable key only. Never put a secret or service-role key in this app. With both settings absent, only https://nyayagpt.debapriyadas.com uses the built-in public Supabase connection. Other origins stay in guest mode.
4. Optional Google login requires a Google web OAuth client. Register the callback shown by Supabase, enter the client ID and secret in the Supabase Google provider settings and enable it. Google sign-in defaults on for the official production origin. Set NEXT_PUBLIC_GOOGLE_LOGIN=0 to disable it or 1 to enable it elsewhere and rebuild. Check provider consent and email delivery before launch.

Signed-in chats and notes persist until deleted. Signing out returns to separate guest records. Concurrent edits use last-write-wins. Wait for saving to finish before leaving. Check free plan quotas and configure SMTP for public registration.
