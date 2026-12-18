"""Verify selected original Git objects without importing the private Git history."""
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]
TIP = "0afc21ec641563bbf56435d8d6600cce309bc227"
ORDER = ["selection", "forecasts", "sealed", "full", "conditional", "verdict"]


def oid(kind, body):
    frame = f"{kind} {len(body)}\0".encode() + body
    return hashlib.sha1(frame, usedforsecurity=False).hexdigest()


def verify():
    if not __debug__:
        raise RuntimeError("Use standard Python without -O")
    records = json.loads((ROOT / "provenance/records.json").read_text(encoding="utf8"))
    trees = {}
    for key, rows in records["trees"].items():
        data = bytearray()
        entries = {}
        for row in rows:
            fields, name = row.split("\t", 1)
            mode, kind, child = fields.split()
            assert name not in entries
            assert (mode, kind) in (("100644", "blob"), ("040000", "tree"))
            data.extend((mode.lstrip("0") + " " + name).encode() + b"\0" + bytes.fromhex(child))
            entries[name] = child
        assert oid("tree", data) == key, key
        trees[key] = entries
    sequence = []
    evidence = []
    for raw in records["commits"]:
        header = raw.split("\n\n", 1)[0].splitlines()
        assert sum(line.startswith("parent ") for line in header) == 1
        if sequence:
            assert header[1] == "parent " + sequence[-1]
        sequence.append(oid("commit", raw.encode()))
        root = trees[header[0].split()[1]]
        level = trees[root["level8"]]
        evidence.append(trees[level["evidence"]] if "evidence" in level else {})
    assert len(sequence) == 17 and sequence[-1] == TIP
    assert not evidence[0]
    base = ROOT / "level8/evidence"
    for name, key in evidence[-1].items():
        assert Path(name).name == name
        data = (base / name).read_bytes()
        if not name.endswith(".png"):
            data = data.replace(b"\r\n", b"\n")
        assert oid("blob", data) == key, name
    previous = -1
    first = {}
    for stem in ORDER:
        name = stem + ".json"
        index = next(i for i, tree in enumerate(evidence) if name in tree)
        assert index > previous, name
        assert all(tree.get(name) == evidence[-1][name] for tree in evidence[index:]), name
        first[stem] = index
        previous = index
    seal = json.loads((base / "sealed.json").read_text())
    result = json.loads((base / "verdict.json").read_text())
    assert sequence[first["sealed"] - 1] == seal["prior"]
    assert sequence[first["conditional"]] == result["precommit"]
    assert first["conditional"] + 1 == first["verdict"]
    print(f"Verified {len(sequence)} linked commits, {len(trees)} trees and {len(evidence[-1])} evidence files.")
    for key, index in first.items():
        print(f"{sequence[index][:12]}  {key}")


if __name__ == "__main__":
    verify()
