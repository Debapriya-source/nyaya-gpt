import catalog from "../../../lib/schemes_catalog.json" with { type: "json" };
import { searchSchemes } from "../../../lib/scheme-eligibility.mjs";

export async function GET(request) {
  const { searchParams } = new URL(request.url);
  const profile = {
    age: searchParams.get("age") || "",
    dob: searchParams.get("dob") || "",
    state: searchParams.get("state") || "",
    gender: searchParams.get("gender") || "",
    status: searchParams.get("status") || "",
    income: searchParams.get("income") || "",
    caste: searchParams.get("caste") || "",
    disability: searchParams.get("disability") || "",
    category: searchParams.get("category") || "",
    level: searchParams.get("level") || "",
    q: searchParams.get("q") || "",
  };
  const limit = Number(searchParams.get("limit") || 24);
  const offset = Number(searchParams.get("offset") || 0);

  const result = searchSchemes(catalog, profile, { limit, offset });
  return Response.json(result, {
    headers: { "Cache-Control": "public, s-maxage=900, stale-while-revalidate=3600" },
  });
}
