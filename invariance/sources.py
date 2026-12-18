"""Verify the local copies of the public #233 v2 manifest and its attachments."""
from measure import DATA,require,checksum,write,stamp
import json,re,xml.etree.ElementTree as ET
def main():
    base="https://conjectures.claude.com/data/"
    page=DATA/"anthropic233.json"
    index=DATA/"anthropic-index.json"
    d=json.loads(page.read_text(encoding="utf8"))
    idx=json.loads(index.read_text(encoding="utf8"))
    entry,=[r for r in idx["conjectures"] if str(r["id"])=="233"]
    require(str(d["id"])=="233" and d["version"]==entry["current_version"]==2,"wrong release")
    manifest=[]
    terms=["unwrap","conjugate","circular","atan2","phase difference","branch cut","complex ratio","github.com"]
    def scan(s):return [u for u in terms if u in s.lower()]
    for i,f in enumerate(d["files"]):
        sha,size=re.fullmatch("c/233/v2/files/([a-f0-9]{64})-([0-9]+)/"+re.escape(f["name"]),f["path"]).groups()
        ext=f['name'].split('.')[-1]
        p=DATA/f"233-pub-{i}.{ext}"
        require(checksum(p)==sha and p.stat().st_size==int(size),"file mismatch")
        labels=scan(" ".join(ET.parse(p).getroot().itertext())) if ext=="svg" else None
        manifest.append(dict(file=p.name,url=base+f["path"],sha256=sha,size=int(size),text_hits=labels))
    blocks={b["id"]:b["markdown"] for b in d["body"]["blocks"]}
    body="\n".join(blocks.values())
    links=re.findall(r'https?://[^)\s>\]]+',body)
    out=dict(checked_utc=stamp(),page_url="https://conjectures.claude.com/genome-gazing/233",
        manifest_url=base+"c/233/v2/page.json",manifest_sha256=checksum(page),
        index_url=base+"index.json",index_sha256=checksum(index),index_revision=idx['revision'],
        indexed_versions=[entry["first_version"],entry["current_version"]],
        released=d["released_at"],status=d["status"],attachments=manifest,
        blocks=list(blocks),search_terms=terms,markdown_hits={k:scan(m) for k,m in blocks.items()},
        urls_in_markdown=links,
        limits="Search aids only. SVG text nodes, not image OCR. Digests match this manifest, not a signature. No callable extractor identified in these materials.")
    write("source.json",out)
    print(len(manifest),out["markdown_hits"],links)
if __name__=="__main__":main()
