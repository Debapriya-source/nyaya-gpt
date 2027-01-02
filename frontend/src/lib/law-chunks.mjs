// Deterministic section chunking for semantic indexing (gte-small, 384 dims).
// Prefixes each chunk with Act name, section/article number, and heading so every
// chunk carries full statutory context.

export function isDefinitionTitle(title) {
  return /^definitions?\b/i.test(String(title || "").trim());
}

export function chunkSectionText(
  text,
  { maxChars = 1500, overlap = 150, maxChunks = 8 } = {},
) {
  const clean = String(text || "").replace(/\s+/g, " ").trim();
  if (!clean) return [""];
  if (clean.length <= maxChars) return [clean];

  const chunks = [];
  const n = clean.length;
  let start = 0;

  while (start < n && chunks.length < maxChunks) {
    let end = Math.min(start + maxChars, n);
    if (end < n) {
      const window = clean.slice(start, end);
      let cut = -1;
      for (const sep of [". ", "; ", "\n", " "]) {
        const pos = window.lastIndexOf(sep);
        if (pos > maxChars * 0.55) {
          cut = pos + sep.length;
          break;
        }
      }
      if (cut > 0) end = start + cut;
    }
    const piece = clean.slice(start, end).trim();
    if (piece) chunks.push(piece);
    if (end >= n) break;
    start = Math.max(start + 1, end - overlap);
  }

  return chunks.length ? chunks : [clean.slice(0, maxChars)];
}

export function buildChunkPrefix({ actFullName, sectionNumber, title, isConstitution = false }) {
  const unit = isConstitution ? "Article" : "Section";
  const head = String(title || "").trim();
  const base = `${actFullName}, ${unit} ${sectionNumber}`;
  return head ? `${base} — ${head}: ` : `${base}: `;
}

export function buildSectionChunks(
  record,
  { maxChars = 1500, overlap = 150, maxChunks = 8, maxEmbedChars = 2000 } = {},
) {
  const isConst = record.act === "CONST" || record.isConstitution === true;
  const actFullName = record.actFullName || record.act_full_name || record.act_name || record.act || "";
  const sectionNumber = String(record.section_number ?? record.number ?? "");
  const title = String(record.title || "").trim();
  const source = record.source === "local" ? "local" : "indiacode";
  const actName = record.act_name || record.act || actFullName;
  const prefix = buildChunkPrefix({ actFullName, sectionNumber, title, isConstitution: isConst });
  const pieces = chunkSectionText(record.text || "", { maxChars, overlap, maxChunks });
  const isDef = isDefinitionTitle(title);

  return pieces.map((piece, idx) => ({
    id: `${record.id}#${idx}`,
    section_id: record.id,
    source,
    act_name: actName,
    section_number: sectionNumber,
    chunk_index: idx,
    is_definition: isDef,
    embed_text: (prefix + piece).slice(0, maxEmbedChars),
  }));
}
