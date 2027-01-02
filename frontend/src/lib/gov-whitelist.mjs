// Whitelisted official Indian government, court and regulator websites for fallback web search.
// Add or remove domains here to adjust search scope.

export const GOV_WHITELIST_DOMAINS = Object.freeze([
  "indiacode.nic.in",
  "indiacode.gov.in",
  "egazette.gov.in",
  "legislative.gov.in",
  "sci.gov.in",
  "main.sci.gov.in",
  "ecourts.gov.in",
  "judgments.ecourts.gov.in",
  "ipindia.gov.in",
  "meity.gov.in",
  "cert-in.org.in",
  "consumerhelpline.gov.in",
  "edaakhil.nic.in",
  "nalsa.gov.in",
  "doj.gov.in",
  "mha.gov.in",
  "ncrb.gov.in",
  "rbi.org.in",
  "irdai.gov.in",
  "policyholder.gov.in",
  "sebi.gov.in",
  "mca.gov.in",
  "incometax.gov.in",
  "cbic.gov.in",
  "labour.gov.in",
  "wcd.gov.in",
  "myscheme.gov.in",
  "india.gov.in",
  "pib.gov.in",
]);

/**
 * Returns true strictly when urlStr is an HTTPS URL whose hostname equals
 * or is a subdomain of one of GOV_WHITELIST_DOMAINS.
 */
export function isWhitelistedUrl(urlStr, domains = GOV_WHITELIST_DOMAINS) {
  if (typeof urlStr !== "string" || !urlStr.trim()) return false;
  let parsed;
  try {
    parsed = new URL(urlStr.trim());
  } catch {
    return false;
  }
  if (parsed.protocol !== "https:") return false;
  if (parsed.username || parsed.password || parsed.port) return false;
  const host = parsed.hostname.toLowerCase().replace(/\.$/, "");
  if (!host) return false;
  return domains.some((d) => {
    const dom = d.toLowerCase();
    return host === dom || host.endsWith("." + dom);
  });
}

export function hostnameOf(urlStr) {
  try {
    return new URL(urlStr).hostname.toLowerCase().replace(/^www\./, "");
  } catch {
    return "";
  }
}
