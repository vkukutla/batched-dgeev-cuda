#!/usr/bin/env python3
"""Which CPUs are busy, per NUMA node and per core, sampled from /proc/stat (Linux).

Used by the mcdiag stage of scripts/cloud/stages.sh to see where the scheduler puts the threads of a benchmark.

  cpu_placement_sampler.py --out FILE.csv --label "80,ours,64" [--interval 1.0]    sample until killed, append rows
  cpu_placement_sampler.py --summarize FILE.csv                                    one line per label

A CPU counts as busy in an interval when it was not idle for more than half of it. Row: label columns, seconds since
start, Unix time, busy CPUs in total, cores with both sibling threads busy, cores with exactly one busy, steal time in percent of
all CPU time, then busy CPUs per NUMA node.
"""
import argparse
import csv
import glob
import os
import re
import signal
import statistics
import sys
import time


def parse_list(text):
    out = []
    for part in text.strip().split(","):
        if not part:
            continue
        lo, _, hi = part.partition("-")
        out.extend(range(int(lo), int(hi or lo) + 1))
    return out


def topology():
    """(node of each CPU, core key of each CPU, sorted node ids)."""
    node_of = {}
    for path in glob.glob("/sys/devices/system/node/node[0-9]*/cpulist"):
        nid = int(re.search(r"node(\d+)/cpulist$", path).group(1))
        with open(path) as f:
            for c in parse_list(f.read()):
                node_of[c] = nid
    core_of = {}
    for path in glob.glob("/sys/devices/system/cpu/cpu[0-9]*/topology/thread_siblings_list"):
        c = int(re.search(r"cpu(\d+)/topology", path).group(1))
        with open(path) as f:
            core_of[c] = tuple(sorted(parse_list(f.read())))
    for c in core_of:
        node_of.setdefault(c, 0)
    return node_of, core_of, sorted(set(node_of.values()))


def read_stat():
    """cpu -> (idle + iowait, steal, total) in jiffies."""
    out = {}
    with open("/proc/stat") as f:
        for line in f:
            m = re.match(r"cpu(\d+)\s+(.*)", line)
            if not m:
                continue
            v = [int(x) for x in m.group(2).split()]
            v += [0] * (8 - len(v))
            out[int(m.group(1))] = (v[3] + v[4], v[7], sum(v[:8]))
    return out


def sample(out_path, label, interval):
    node_of, core_of, nodes = topology()
    labels = label.split(",") if label else []
    new = not os.path.exists(out_path) or os.path.getsize(out_path) == 0
    stop = []
    signal.signal(signal.SIGTERM, lambda *_: stop.append(1))
    signal.signal(signal.SIGINT, lambda *_: stop.append(1))
    with open(out_path, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["n", "impl", "threads"][: len(labels)] + ["t_s", "epoch", "busy_cpus", "cores_both_busy", "cores_one_busy",
                                                                  "steal_pct"] + ["busy_node%d" % n for n in nodes])
        t0 = time.monotonic()
        prev = read_stat()
        while not stop:
            time.sleep(interval)
            cur = read_stat()
            busy = set()
            steal = total = 0
            for c, (idle, st, tot) in cur.items():
                if c not in prev:
                    continue
                d_tot = tot - prev[c][2]
                if d_tot <= 0:
                    continue
                steal += st - prev[c][1]
                total += d_tot
                if (idle - prev[c][0]) < 0.5 * d_tot:
                    busy.add(c)
            prev = cur
            per_core = {}
            for c in busy:
                key = core_of.get(c, (c,))
                per_core[key] = per_core.get(key, 0) + 1
            both = sum(1 for k in per_core.values() if k >= 2)
            one = sum(1 for k in per_core.values() if k == 1)
            w.writerow(labels + ["%.2f" % (time.monotonic() - t0), "%.2f" % time.time(), len(busy), both, one,
                                 "%.2f" % (100.0 * steal / total if total else 0.0)]
                       + [sum(1 for c in busy if node_of.get(c, 0) == n) for n in nodes])
            f.flush()


def summarize(path):
    """Median placement over the samples in which at least 80% of the requested threads (or of all CPUs) were busy."""
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        print("no samples in", path)
        return
    node_cols = [c for c in rows[0] if c.startswith("busy_node")]
    ncpu = os.cpu_count() or 1
    groups = {}
    for r in rows:
        groups.setdefault((r.get("n", ""), r.get("impl", ""), r.get("threads", "")), []).append(r)
    print("%5s %-9s %7s %8s %9s %10s %9s %7s  %s" % ("n", "impl", "threads", "samples", "busy_cpus", "cores_both", "cores_one",
                                                     "steal%", " ".join(node_cols)))
    for (n, impl, thr), g in groups.items():
        want = min(int(thr), ncpu) if thr.isdigit() else 1
        full = [r for r in g if int(r["busy_cpus"]) >= 0.8 * want]
        if not full:
            print("%5s %-9s %7s %8d   (never reached 80%% of the threads)" % (n, impl, thr, 0))
            continue
        med = lambda col: statistics.median(float(r[col]) for r in full)
        print("%5s %-9s %7s %8d %9.0f %10.0f %9.0f %7.2f  %s" % (
            n, impl, thr, len(full), med("busy_cpus"), med("cores_both_busy"), med("cores_one_busy"), med("steal_pct"),
            " ".join("%10.0f" % med(c) for c in node_cols)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    ap.add_argument("--label", default="")
    ap.add_argument("--interval", type=float, default=1.0)
    ap.add_argument("--summarize")
    a = ap.parse_args()
    if a.summarize:
        summarize(a.summarize)
    elif a.out:
        sample(a.out, a.label, a.interval)
    else:
        ap.error("--out or --summarize")
    return 0


if __name__ == "__main__":
    sys.exit(main())
