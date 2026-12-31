"""Generate search metadata only. Review the diff and official notices before release."""
import sys, re, json, html, hashlib
from pathlib import Path
from urllib.request import urlopen

source = "https://www.ncrb.mha.gov.in/uploads/SankalanPortal/ChaptersBNS.html"
raw = Path(sys.argv[1]).read_bytes() if len(sys.argv)>1 else urlopen(source,timeout=30).read()
parts = re.split(r'<span id="([0-9]+)">',raw.decode("utf-8"))
if list(map(int,parts[1::2])) != list(range(1,359)):
    raise ValueError("NCRB document structure changed")
from collections import Counter
entries = {}
terms = {}
for number,block in zip(parts[1::2],parts[2::2]):
    content = ' '.join(html.unescape(re.sub('<[^>]+>','',block)).split())
    title, sep, body = content.partition(number+'.')
    if not sep: raise ValueError(number)
    title = re.sub(r'\s*\((?:Change|New|No Change)\)', '', title,flags=re.I).strip(' .')
    if number=='1': title='Short title, commencement and application'
    if not title or len(title)>240: raise ValueError((number,title))
    entries[number]=title
    body = re.split(r"CHAPTER [IVX]+",body)[0]
    terms[number] = Counter(re.findall("[a-z]{4,}",body.lower()))
if entries['303']!='Theft' or entries['358']!='Repeal and savings':raise ValueError('Unexpected edition')
# Store term counts, never an executable document or reconstructed passage.
frequency = Counter(word for counts in terms.values() for word in counts)
terms = {k:{w:n for w,n in counts.items() if frequency[w]<120} for k,counts in terms.items()}
out = dict(terms=terms,source=source,sha256=hashlib.sha256(raw).hexdigest(), entries=entries)
Path('src/lib/bns.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')

