export const source = "https://www.dbtbharat.gov.in/central-scheme/list";

export function parseDirectory(html) {
  const text = html.replace(/<script\b[^>]*>[\s\S]*?<\/script>/gi, "")
    .replace(/<\/(?:li|h[1-6]|p|div|tr|a|button|td)>|<br\s*\/?>/gi, "\n")
    .replace(/<[^>]*>/g, " ").replace(/&(?:nbsp|#160);/gi," ")
    .replace(/&amp;/gi,"&").replace(/&#0?39;/g,"'");
  const lines = text.split("\n").map(line => line.replace(/\s+/g," ").trim()).filter(Boolean);
  // The live page splits "[ N Schemes from M Ministries ]" and "Ministry : N Schemes" across lines.
  for (let i = 0; i < lines.length; i++) {
    if (/Schemes\s+from$/i.test(lines[i]) && /^\d+\s+Ministries\b/i.test(lines[i+1] || ""))
      lines.splice(i, 2, lines[i] + " " + lines[i+1]);
    else if (/:$/.test(lines[i]) && /^\d+$/.test(lines[i+1] || "") && /^Schemes?$/i.test(lines[i+2] || ""))
      lines.splice(i, 3, lines[i] + " " + lines[i+1] + " " + lines[i+2]);
  }
  const total = Number(text.match(/(\d+)\s+Schemes\s+from\s+\d+\s+Ministries/i)?.[1]);
  if (!(total >= 100 && total <= 3000)) throw Error("Unknown directory");
  const rows = [];
  let ministry, remaining = 0;
  for (const line of lines) {
    const header = line.match(/^(.{3,180}?)\s*:\s*(\d+)\s+Schemes?$/i);
    if (header) {
      if (remaining) throw Error("Incomplete group");
      ministry = header[1].trim();
      remaining = Number(header[2]);
    } else if (remaining && !/^\d+[.)]?$/.test(line)) {
      const name = line.replace(/^\d+[.)]\s+/, "");
      if (name.length < 3 || name.length > 400 || /[<>]/.test(name)) throw Error("Unexpected item");
      rows.push([name, ministry, source]);
      remaining--;
    }
  }
  if (remaining || rows.length !== total) throw Error("Incomplete directory");
  return rows;
}

const normalize = value => value.toLowerCase().replace(/[^a-z0-9]+/g," ").trim();
export function search(rows, query) {
  const words = normalize(query).split(" ").filter(Boolean);
  if (query.trim() && !words.length) return [];
  return rows.filter(([name, group]) => {
    const value = normalize(name+" "+group);
    return words.every(word => value.includes(word) || value.replaceAll(" ","").includes(word));
  });
}
