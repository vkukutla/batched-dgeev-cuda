"""Windows PowerShell's Tee-Object writes UTF-16 with a BOM. Convert the given text logs (or every *.txt under the given
directories) to UTF-8 with LF line endings, in place. Files that are already UTF-8 are left alone.

    python scripts/fix_log_encoding.py results/ea_eval results/survey
"""
import os
import sys


def fix(path):
    b = open(path, "rb").read()
    if b[:2] in (b"\xff\xfe", b"\xfe\xff"):
        t = b.decode("utf-16")
    elif len(b) > 3 and b[1:2] == b"\x00" and b[3:4] == b"\x00":
        t = b.decode("utf-16-le")
    else:
        return False
    t = t.replace("\r\n", "\n").lstrip("﻿")
    open(path, "w", encoding="utf-8", newline="\n").write(t)
    return True


for arg in sys.argv[1:]:
    paths = [arg] if os.path.isfile(arg) else [os.path.join(d, f) for d, _, fs in os.walk(arg) for f in fs if f.endswith(".txt")]
    for p in paths:
        if fix(p):
            print("converted", p)
