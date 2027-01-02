// Pure parser and normalizer for India Code DSpace 9.1 Central Act items.
// Used by scripts/ingest-indiacode.mjs and unit tests.

export const INDIACODE_ORIGIN = "https://indiacode.gov.in";

const ALREADY_LOCAL_ACTS =
  /\b(?:Bharatiya Nyaya Sanhita|Bharatiya Nagarik Suraksha Sanhita|Bharatiya Sakshya Adhiniyam)\b/i;

const NAMED_ENTITIES = {
  amp: "&",
  lt: "<",
  gt: ">",
  quot: '"',
  apos: "'",
  nbsp: " ",
  ndash: "–",
  mdash: "—",
  lsquo: "‘",
  rsquo: "’",
  ldquo: "“",
  rdquo: "”",
  sect: "§",
};

export function decodeHtmlEntities(str) {
  if (!str) return "";
  return String(str).replace(/&(#x[0-9a-f]+|#\d+|[a-z]+);/gi, (m, code) => {
    const low = code.toLowerCase();
    if (low in NAMED_ENTITIES) return NAMED_ENTITIES[low];
    if (low.startsWith("#x")) {
      const cp = parseInt(low.slice(2), 16);
      return Number.isFinite(cp) ? String.fromCodePoint(cp) : m;
    }
    if (low.startsWith("#")) {
      const cp = parseInt(low.slice(1), 10);
      return Number.isFinite(cp) ? String.fromCodePoint(cp) : m;
    }
    return m;
  });
}

export function stripHtmlToText(html) {
  if (!html) return "";
  let s = String(html);
  s = s.replace(/<script[\s\S]*?<\/script>/gi, " ");
  s = s.replace(/<style[\s\S]*?<\/style>/gi, " ");
  s = s.replace(/<br\s*\/?>/gi, "\n");
  s = s.replace(/<\/(?:p|div|li|tr|h[1-6]|blockquote)>/gi, "\n");
  s = s.replace(/<li[^>]*>/gi, "• ");
  s = s.replace(/<[^>]+>/g, " ");
  s = decodeHtmlEntities(s);
  s = s.replace(/\r\n?/g, "\n");
  s = s
    .split("\n")
    .map((line) => line.replace(/[ \t\u00a0]+/g, " ").trim())
    .filter((line, idx, arr) => line.length > 0 || (idx > 0 && arr[idx - 1].length > 0))
    .join("\n");
  return s.replace(/\n{3,}/g, "\n\n").trim();
}

function metaFirst(meta, key) {
  const arr = meta?.[key];
  if (!Array.isArray(arr) || !arr.length) return "";
  const val = arr[0]?.value;
  return val == null ? "" : String(val).trim();
}

export function cleanActName(raw) {
  if (!raw) return "";
  return String(raw)
    .replace(/\s+/g, " ")
    .replace(/^The\s+/i, "")
    .replace(/\.+$/, "")
    .trim();
}

export function cleanSectionNumber(raw) {
  if (!raw) return "";
  return String(raw)
    .trim()
    .replace(/^(?:sec(?:tion)?\.?|s\.)\s*/i, "")
    .replace(/\.+$/, "")
    .replace(/\s+/g, "");
}

export function handleUrl(handle) {
  if (!handle) return INDIACODE_ORIGIN;
  const h = String(handle).trim().replace(/^\/+/, "");
  return INDIACODE_ORIGIN + "/handle/" + h;
}

function shortHash(str) {
  let h = 2166136261;
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return (h >>> 0).toString(36).slice(0, 6);
}

/**
 * Parse a single DSpace 9.1 Central Act item into act metadata.
 */
export function parseActItem(item) {
  if (!item || typeof item !== "object") return null;
  const meta = item.metadata || {};
  const actId =
    metaFirst(meta, "dc.identifier.actid") ||
    metaFirst(meta, "dc.identifier.act_id") ||
    item.id ||
    "";
  const fullName = metaFirst(meta, "dc.title") || item.name || "";
  if (!actId || !fullName) return null;
  const repealed = metaFirst(meta, "dc.identifier.act_repealed").toLowerCase() === "true";
  const yearStr = metaFirst(meta, "dc.date.actyear") || metaFirst(meta, "dc.date.act_year");
  const year = /^\d{4}$/.test(yearStr) ? Number(yearStr) : null;
  return {
    act_id: actId,
    act_full_name: fullName.replace(/\s+/g, " ").trim(),
    act_name: cleanActName(fullName),
    act_year: year,
    act_number: metaFirst(meta, "dc.identifier.actnumber") || metaFirst(meta, "dc.identifier.act_number") || null,
    act_url: item.handle ? handleUrl(item.handle) : INDIACODE_ORIGIN,
    repealed,
  };
}

/**
 * Parse a single DSpace 9.1 Central Section item into a law_sections row, or null if skipped.
 */
export function parseSectionItem(item, actUrlMap = new Map()) {
  if (!item || typeof item !== "object") return null;
  const meta = item.metadata || {};

  if (metaFirst(meta, "dc.identifier.act_repealed").toLowerCase() === "true") return null;
  if (metaFirst(meta, "dc.identifier.repealed").toLowerCase() === "true") return null;

  const stateName = metaFirst(meta, "dc.identifier.state_name");
  if (stateName && stateName.toUpperCase() !== "CENTRAL") return null;

  const actFullRaw = metaFirst(meta, "dc.identifier.act_name");
  if (!actFullRaw || ALREADY_LOCAL_ACTS.test(actFullRaw)) return null;

  const actFullName = actFullRaw.replace(/\s+/g, " ").trim();
  const actName = cleanActName(actFullName);
  const actId = metaFirst(meta, "dc.identifier.act_id") || shortHash(actFullName);
  const yearStr = metaFirst(meta, "dc.date.act_year");
  const actYear = /^\d{4}$/.test(yearStr) ? Number(yearStr) : null;
  const actNumber = metaFirst(meta, "dc.identifier.act_number") || null;

  const sectionNumber = cleanSectionNumber(metaFirst(meta, "dc.identifier.section_number"));
  if (!sectionNumber) return null;

  const titleRaw = metaFirst(meta, "dc.title") || item.name || "";
  const title = decodeHtmlEntities(titleRaw).replace(/\s+/g, " ").trim();

  const rawNote = metaFirst(meta, "dc.identifier.section_page_note");
  const text = stripHtmlToText(rawNote);
  if (!text || text.length < 15) return null;

  // Skip stub repealed/omitted sections whose body is just "[Repealed.]" or "[Omitted.]"
  if (/^\[?(?:repealed|omitted|rep\.)\b[^\n]{0,120}\]?\.?$/i.test(text) && text.length < 130) {
    return null;
  }

  const actKey = actYear && actNumber ? actYear + "-" + actNumber : shortHash(actId);
  const id = "IC:" + actKey + ":" + sectionNumber;
  const sourceHandle = item.handle || null;
  const actUrl = actUrlMap.get(actId) || null;
  const url = sourceHandle ? handleUrl(sourceHandle) : actUrl || INDIACODE_ORIGIN;
  const ministry = metaFirst(meta, "dc.identifier.ministry_name") || null;

  return {
    id,
    act_id: actId,
    act_name: actName,
    act_full_name: actFullName,
    act_year: actYear,
    act_number: actNumber,
    section_number: sectionNumber,
    title: title || "Section " + sectionNumber,
    text,
    url,
    act_url: actUrl,
    ministry,
    source_handle: sourceHandle,
  };
}

/**
 * Deduplicate parsed section rows by id, keeping the entry with longer text.
 */
export function deduplicateSections(rows) {
  const byId = new Map();
  for (const row of rows) {
    if (!row || !row.id) continue;
    const prev = byId.get(row.id);
    if (!prev || row.text.length > prev.text.length) {
      byId.set(row.id, row);
    }
  }
  return [...byId.values()];
}
