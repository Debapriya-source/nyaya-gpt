import { parseDirectory, source } from "../../../lib/directory.mjs";
import snapshot from "../../../lib/schemes_snapshot.json" with { type: "json" };
import { unstable_cache } from "next/cache";

const directory = unstable_cache(async () => {
  const response = await fetch(source, {cache:"no-store", signal:AbortSignal.timeout(8000)});
  if (!response.ok) throw Error("Directory unavailable");
  const rows = parseDirectory(await response.text());
  return { rows, checked: new Date().toISOString() };
}, ["dbt-directory-v1"], {revalidate:86400});

export async function GET() {
  try {
    return Response.json(await directory(), {headers:{"Cache-Control":"public, s-maxage=900"}});
  } catch {
    // Live source unreachable (for example its TLS chain fails verification) or changed layout.
    return Response.json(
      { rows: snapshot.rows, checked: snapshot.captured, snapshot: true },
      { headers: { "Cache-Control": "public, s-maxage=300" } },
    );
  }
}
