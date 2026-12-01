#!/usr/bin/env python3
"""Exact count of executed floating-point arithmetic instructions from a callgrind profile.

usage: count_flops.py BINARY CALLGRIND_OUT   -> prints  adds subs muls divs sqrts total
Needs: valgrind --tool=callgrind --dump-instr=yes --compress-pos=no --compress-strings=no, and BINARY linked -no-pie.
Convention: add, subtract, multiply, divide and square root count one flop each (scalar SSE2 instructions, one per
instruction; packed 128-bit instructions two per instruction). Compares, min/max, abs/neg (and/xor), conversions and moves
count zero. Fused multiply-adds (none in a -ffp-contract=off build) would count two.
"""
import re, subprocess, sys, collections

binary, prof = sys.argv[1], sys.argv[2]
dis = subprocess.run(["objdump", "-d", "--no-show-raw-insn", binary], capture_output=True, text=True).stdout
mn = {}
for line in dis.splitlines():
    m = re.match(r"\s*([0-9a-f]+):\s+(\S+)", line)
    if m:
        mn[int(m.group(1), 16)] = m.group(2)
cost = collections.Counter()
for line in open(prof):
    m = re.match(r"0x([0-9a-f]+)\s+\S+\s+(\d+)\s*$", line)
    if m:
        cost[int(m.group(1), 16)] += int(m.group(2))
base = 0
# executable is -no-pie: valgrind loads it at its link address, so addresses agree with objdump
kinds = collections.Counter()
for a, c in cost.items():
    op = mn.get(a)
    if not op:
        continue
    o = op.lstrip("v")
    lanes = 1
    if o.endswith("pd"):
        lanes = 2
    elif o.endswith("ps"):
        continue
    for k in ("add", "sub", "mul", "div", "sqrt"):
        if o in (k + "sd", k + "pd"):
            kinds[k] += lanes * c
        if o.startswith("vfmadd") or o.startswith("vfmsub") or o.startswith("vfnmadd") or o.startswith("vfnmsub"):
            if o.endswith("sd"):
                kinds["fma"] += c
print(*(kinds[k] for k in ("add", "sub", "mul", "div", "sqrt", "fma")), sum(kinds[k] for k in ("add", "sub", "mul", "div", "sqrt")) + 2 * kinds["fma"])
