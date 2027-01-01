"""Store full section text of BNS, BNSS and BSA for server-side answer generation.

Reads the NCRB Sankalan chapter pages and writes src/lib/corpus_acts.json.
Import that file only from server routes; it must not reach the client bundle.
Usage: python scripts/index_acts_text.py [directory with Chapters*.html and IndexBNSS.html, IndexBSA.html]
Without a directory the pages are downloaded with TLS verification.
"""
import sys, re, json, html, hashlib
from pathlib import Path
from urllib.request import urlopen

base = "https://www.ncrb.mha.gov.in/uploads/SankalanPortal/"
acts = {"BNS": ("ChaptersBNS.html", 358), "BNSS": ("ChaptersBNSS.html", 531), "BSA": ("ChaptersBSA.html", 170)}
folder = Path(sys.argv[1]) if len(sys.argv) > 1 else None


def clean(fragment):
    fragment = re.sub(r"</(?:p|div|li|tr|h[1-6])>|<br\s*/?>", "\n", fragment, flags=re.I)
    text = html.unescape(re.sub(r"<[^>]+>", " ", fragment)).replace("\xa0", " ")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    return "\n".join(line for line in lines if line)


index_titles = {}
for act in ("BNSS", "BSA"):
    page = "Index" + act + ".html"
    raw = (folder / page).read_bytes() if folder else urlopen(base + page, timeout=60).read()
    doc = re.sub(r"<script\b[^>]*>[\s\S]*?</script>", "", raw.decode("utf-8"), flags=re.I)
    text = html.unescape(re.sub(r"<[^>]+>", "\n", doc)).replace("\xa0", " ")
    lines = [re.sub(r"\s+", " ", x).strip() for x in text.split("\n")]
    lines = [x for x in lines if x]
    titles = {}
    for i, line in enumerate(lines):
        m = re.fullmatch(r"(\d+)\.", line)
        if m and m.group(1) not in titles and i + 1 < len(lines):
            titles[m.group(1)] = lines[i + 1]
    if sorted(map(int, titles)) != list(range(1, acts[act][1] + 1)):
        raise ValueError((act, "index structure changed"))
    index_titles[act] = titles

out = {}
for act, (page, count) in acts.items():
    raw = (folder / page).read_bytes() if folder else urlopen(base + page, timeout=60).read()
    doc = re.sub(r"<script\b[^>]*>[\s\S]*?</script>", "", raw.decode("utf-8"), flags=re.I)
    parts = re.split(r'<span id="([0-9]+)">', doc)
    ids = parts[1::2]
    if sorted(set(map(int, ids))) != list(range(1, count + 1)):
        raise ValueError((act, "document structure changed"))
    sections = {}
    for n in range(1, count + 1):
        number = str(n)
        # Some pages repeat an anchor; join the blocks that belong to the same section.
        blocks = []
        for k, sid in enumerate(ids):
            if sid == number:
                blocks.append(parts[2 * k + 2])
        block = "\n".join(blocks)
        # Stop at the next section anchor if a duplicate anchor split the block.
        block = re.split(r"CHAPTER [IVX]+", block)[0]
        block = re.split(r"Note:\s*For Reference only", block)[0]
        text = clean(block)
        lines = text.split("\n")
        title = lines[0]
        title = re.sub(r"\s*\((?:Change|New|No Change)\)\s*$", "", title, flags=re.I).strip(" .")
        match = re.search(r"(?:^|\n|\s)" + number + r"\s*\.\s*", text)
        if not match:
            raise ValueError((act, "missing section number", number))
        body = number + ". " + re.sub(r"^[.\s]+", "", text[match.end():].strip())
        body = re.sub(r"\s*—————\s*$", "", body).strip()
        if len(body) < 20:
            raise ValueError((act, "section text too short", number))
        if act in index_titles:
            title = index_titles[act].get(number, title)
        elif act == "BNS" and number == "1":
            title = "Short title, commencement and application"
        title = re.sub(r"\s*\((?:Change|New|No Change)\)\s*$", "", title, flags=re.I)
        title = re.sub(r"\s+", " ", title).strip(" .")
        if act == "BNS" and number == "291":
            title = "Negligent conduct with respect to animal"
        sections[number] = {"title": title, "text": body}
    out[act] = {"source": base + page, "sha256": hashlib.sha256(raw).hexdigest(), "sections": sections}
    print(act, len(sections), "sections")

Path("src/lib/corpus_acts.json").write_text(
    json.dumps(out, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8"
)
