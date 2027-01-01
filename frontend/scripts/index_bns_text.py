"""Store the full BNS section text for server-side answer generation only.

Reads the same NCRB Sankalan page as index_bns.py and writes src/lib/bns_text.json.
Import that file only from server routes; it must not reach the client bundle.
Usage: python scripts/index_bns_text.py [local UTF-8 snapshot of ChaptersBNS.html]
"""
import sys, re, json, html, hashlib
from pathlib import Path
from urllib.request import urlopen

source = "https://www.ncrb.mha.gov.in/uploads/SankalanPortal/ChaptersBNS.html"
raw = Path(sys.argv[1]).read_bytes() if len(sys.argv) > 1 else urlopen(source, timeout=30).read()
page = re.sub(r"<script\b[^>]*>[\s\S]*?</script>", "", raw.decode("utf-8"), flags=re.I)
parts = re.split(r'<span id="([0-9]+)">', page)
if list(map(int, parts[1::2])) != list(range(1, 359)):
    raise ValueError("NCRB document structure changed")

def clean(fragment):
    fragment = re.sub(r"</(?:p|div|li|tr|h[1-6])>|<br\s*/?>", "\n", fragment, flags=re.I)
    text = html.unescape(re.sub(r"<[^>]+>", " ", fragment)).replace("\xa0", " ")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    return "\n".join(line for line in lines if line)

sections = {}
for number, block in zip(parts[1::2], parts[2::2]):
    block = re.split(r"CHAPTER [IVX]+", block)[0]
    block = re.split(r"Note:\s*For Reference only", block)[0]
    text = clean(block)
    # Drop the marginal heading; keep the text from the section number onward.
    match = re.search(r"(?:^|\n|\s)" + number + r"\.\s*", text)
    if not match:
        raise ValueError(("Missing section number", number))
    body = text[match.end():].strip()
    body = number + ". " + re.sub(r"^[.\s]+", "", body)
    body = re.sub(r"\s*—————\s*$", "", body).strip()
    if len(body) < 20:
        raise ValueError(("Section text too short", number))
    sections[number] = body

index = json.loads(Path("src/lib/bns.json").read_text(encoding="utf-8"))
if index.get("sha256") != hashlib.sha256(raw).hexdigest():
    print("Warning: snapshot differs from the one used for bns.json", file=sys.stderr)
out = dict(source=source, sha256=hashlib.sha256(raw).hexdigest(), sections=sections)
Path("src/lib/bns_text.json").write_text(
    json.dumps(out, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8"
)
print("Wrote", len(sections), "sections")
