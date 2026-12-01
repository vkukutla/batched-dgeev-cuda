"""Download the public datasets used to generate vector-fitting relocation matrices.

    python scripts/vf/fetch_data.py [--out data/vf/raw] [--only ieee370|vfit3]

* ieee370 : IEEE P370 open-source repository (https://opensource.ieee.org/elec-char/ieee-370, BSD-3-Clause,
            "Copyright (c) 2020, IEEE 370 Open Source Authors"), the 2- and 4-port Touchstone files of the
            appendix test cases, pinned to a commit. The LICENSE file is downloaded next to them and must
            stay with them. The files are not committed to this repository (about 15 MB); they are fetched.
* vfit3   : Gustavsen's VFIT3 package (SINTEF); only fdne.txt (6x6 admittance, 300 samples) is extracted.
            The package is restricted to non-commercial use and has no redistribution grant: fetched by
            this script only, never committed (data/vf/raw is git-ignored). Users of fdne.txt are asked to
            cite Gustavsen and Semlyen 1999, Gustavsen 2006 and Deschrijver, Mrozowski, Dhaene and De
            Zutter 2008.

scikit-rf's bundled files (BSD-3-Clause) come with `pip install scikit-rf` and need no download.
SHA-256 checksums are printed and written to MANIFEST.txt in the output directory.
"""
import argparse
import hashlib
import io
import json
import os
import urllib.parse
import urllib.request
import zipfile

P370_PROJECT = "https://opensource.ieee.org/api/v4/projects/103"
P370_COMMIT = "2453e7ee056d82fc247fe2b6ec1f61bd353a04b7"  # master on 2026-10-11
VFIT3_URL = "https://www.sintef.no/globalassets/project/vectfit/vfit3.zip"


def get(url, timeout=120):
    req = urllib.request.Request(url, headers={"User-Agent": "curl/8.5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def fetch_ieee370(out):
    d = os.path.join(out, "ieee370")
    os.makedirs(d, exist_ok=True)
    files = []
    page = 1
    while True:
        url = f"{P370_PROJECT}/repository/tree?recursive=true&per_page=100&page={page}&ref={P370_COMMIT}"
        items = json.loads(get(url))
        if not items:
            break
        files += [e["path"] for e in items if e["type"] == "blob"]
        page += 1
    wanted = [p for p in files if p.lower().endswith((".s2p", ".s4p"))] + ["LICENSE"]
    got = []
    for p in wanted:
        raw = get(f"{P370_PROJECT}/repository/files/{urllib.parse.quote(p, safe='')}/raw?ref={P370_COMMIT}")
        name = p.replace("/", "__")
        with open(os.path.join(d, name), "wb") as f:
            f.write(raw)
        got.append((name, raw))
    return got


def fetch_vfit3(out):
    d = os.path.join(out, "vfit3")
    os.makedirs(d, exist_ok=True)
    z = zipfile.ZipFile(io.BytesIO(get(VFIT3_URL)))
    raw = z.read("fdne.txt")
    with open(os.path.join(d, "fdne.txt"), "wb") as f:
        f.write(raw)
    return [("fdne.txt", raw)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join("data", "vf", "raw"))
    ap.add_argument("--only", choices=["ieee370", "vfit3"])
    a = ap.parse_args()
    lines = []
    for name, fn in (("ieee370", fetch_ieee370), ("vfit3", fetch_vfit3)):
        if a.only and a.only != name:
            continue
        try:
            for fname, raw in fn(a.out):
                lines.append(f"{hashlib.sha256(raw).hexdigest()}  {name}/{fname}  ({len(raw)} bytes)")
        except Exception as e:  # network blocked etc.: say so and continue with what is available
            print(f"WARNING: could not fetch {name}: {e!r}")
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "MANIFEST.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
