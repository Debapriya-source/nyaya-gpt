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
- Matters and profiles use browser memory only. Refresh or inactivity clears the session. No attachments or server-side case storage.

