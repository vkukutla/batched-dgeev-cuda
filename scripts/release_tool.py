#!/usr/bin/env python3
"""Packaging for archival (standard library only).

    python scripts/release_tool.py release [--out FILE.zip] [--version VERSION]

Thin wrappers: scripts/make_release.{sh,ps1}.

A clean zip of the tracked files of the repository (no build directories, logs, binaries, internal working
notes). Every file's SHA-256 is listed in RELEASE_MANIFEST.txt inside the archive; the archive itself uses fixed
timestamps (the commit time), so building it twice from the same commit gives the same bytes. The sha256 of the
zip is printed. Deposit this file at Zenodo (see .zenodo.json).
"""
import argparse
import hashlib
import os
import re
import subprocess
import sys
import time
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Path prefixes / names that never go into an archive (patterns on '/'-separated relative paths).
EXCLUDE_ALWAYS = [
    r"(^|/)build[^/]*/", r"(^|/)out/", r"(^|/)cmake-build-[^/]*/", r"(^|/)__pycache__/", r"(^|/)\.venv/",
    r"(^|/)\.git/", r"\.(exe|obj|o|a|lib|dll|so|dylib|pdb|ilk|exp|pyc)$", r"\.log$", r"(^|/)results_run[^/]*$",
    r"^results/repro/", r"^data/vf/raw/", r"^bench/results/",
    r"^(reports|research_notes)/",
]

def rel_ok(rel, patterns):
    return not any(re.search(p, rel) for p in patterns)


def file_list(extra_exclude=()):
    """Tracked files (git ls-files); outside a git checkout, every file below the root."""
    files = []
    try:
        out = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, check=True).stdout
        files = [f for f in out.decode("utf-8").split("\0") if f]
    except (OSError, subprocess.CalledProcessError):
        for d, dirs, names in os.walk(ROOT):
            dirs[:] = [x for x in dirs if x != ".git"]
            for n in names:
                files.append(os.path.relpath(os.path.join(d, n), ROOT).replace(os.sep, "/"))
    pats = list(EXCLUDE_ALWAYS) + list(extra_exclude)
    return sorted(f for f in files if os.path.isfile(os.path.join(ROOT, f)) and rel_ok(f, pats))


def read_blobs(files):
    """Content of every file as git stores it (the index: LF line endings after any autocrlf conversion, and what a
    commit of the current state would contain). Outside a git checkout, the working-tree bytes."""
    try:
        p = subprocess.Popen(["git", "cat-file", "--batch"], cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        out = {}
        for f in files:
            p.stdin.write((f":{f}\n").encode("utf-8"))
            p.stdin.flush()
            head = p.stdout.readline().decode().split()
            if len(head) != 3:
                raise OSError(f"not in the index: {f}")
            n = int(head[2])
            out[f] = p.stdout.read(n)
            p.stdout.read(1)
        p.stdin.close()
        p.wait()
        return out
    except OSError:
        out = {}
        for f in files:
            with open(os.path.join(ROOT, f), "rb") as fh:
                out[f] = fh.read()
        return out


def commit_time():
    try:
        out = subprocess.run(["git", "log", "-1", "--format=%ct"], cwd=ROOT, capture_output=True, check=True)
        return int(out.stdout.decode().strip())
    except (OSError, subprocess.CalledProcessError, ValueError):
        return int(time.time())


def write_zip(path, items, top, when):
    """items: list of (relative name, bytes). Deterministic: sorted, fixed timestamps, fixed permissions."""
    dt = time.gmtime(max(when, 315532800))[:6]
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for rel, data in sorted(items):
            zi = zipfile.ZipInfo(f"{top}/{rel}", date_time=dt)
            zi.compress_type = zipfile.ZIP_DEFLATED
            zi.external_attr = (0o755 if rel.endswith((".sh", ".py")) else 0o644) << 16
            z.writestr(zi, data)
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def manifest(items, ident, extra_header=""):
    lines = [f"# {ident}", extra_header, "# sha256  size  path"] if extra_header else [f"# {ident}", "# sha256  size  path"]
    for rel, data in sorted(items):
        lines.append(f"{hashlib.sha256(data).hexdigest()}  {len(data)}  {rel}")
    return ("\n".join(lines) + "\n").encode()


def cmd_release(a):
    files = file_list()
    blobs = read_blobs(files)
    # machine-specific paths (a user's home directory) must not reach the archive: logs carry <repo> / <home> instead
    local = re.compile(rb"(?:[A-Za-z]:|/[a-z])[/\\]+Users[/\\]+(?!me[/\\])[A-Za-z0-9._-]+[/\\]|/home/[a-z][a-z0-9_-]*/")
    leaks = [f for f in files if local.search(blobs[f])]
    if leaks:
        for f in leaks[:20]:
            print(f"machine-specific path in {f}", file=sys.stderr)
        return 1
    items = [(f, blobs[f]) for f in files]
    ver = a.version
    top = f"batched-dgeev-cuda-{ver}"
    items.append(("RELEASE_MANIFEST.txt", manifest(items, f"batched-dgeev-cuda {ver}")))
    out = a.out or os.path.join(ROOT, f"{top}.zip")
    digest = write_zip(out, items, top, commit_time())
    size = os.path.getsize(out) / 1e6
    print(f"{out}: {len(items)} files, {size:.1f} MB")
    print(f"sha256 {digest}")
    big = sorted(((len(d), r) for r, d in items), reverse=True)[:3]
    print("largest files: " + ", ".join(f"{r} ({n / 1e6:.1f} MB)" for n, r in big))
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("release")
    r.add_argument("--out")
    r.add_argument("--version", default="1.1.4")
    r.set_defaults(fn=cmd_release)
    a = ap.parse_args()
    sys.exit(a.fn(a))


if __name__ == "__main__":
    main()
