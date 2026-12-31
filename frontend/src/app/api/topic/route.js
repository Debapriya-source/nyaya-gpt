// Local-only server bridge. The browser never supplies a destination or model.
export async function POST(request) {
  if (process.env.VERCEL || process.env.NYAYA_LOCAL !== "1")
    return new Response(null, { status: 404 });
  const origin = request.headers.get("origin");
  if (
    !origin ||
    !["localhost", "127.0.0.1"].includes(new URL(origin).hostname) ||
    new URL(origin).host !== request.headers.get("host") ||
    !request.headers.get("content-type")?.startsWith("application/json")
  )
    return new Response(null, { status: 403 });
  try {
    const { question } = await request.json();
    if (typeof question !== "string" || question.length > 800)
      return new Response(null, { status: 400 });
    const res = await fetch("http://127.0.0.1:8787/api/infer", {
      method: "POST",
      cache: "no-store",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question }),
      signal: AbortSignal.timeout(100000),
    });
    return Response.json(await res.json(), {
      status: res.status,
      headers: { "Cache-Control": "no-store" },
    });
  } catch {
    return new Response(null, { status: 503 });
  }
}
