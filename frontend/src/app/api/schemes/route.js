import { parseDirectory, source } from "../../../lib/directory.mjs";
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
    return Response.json({rows:[]}, {status:503, headers:{"Cache-Control":"public, s-maxage=300"}});
  }
}
