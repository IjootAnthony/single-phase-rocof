"""
Summary of the per-seed margins written by exp14_seeds.py: for each
configuration the number of trials, passes, median, 99th percentile and
largest worst margin, the test that sets the largest margins, and the
one-sided 95 % upper confidence bound on the probability of failing
(Clopper-Pearson).

Usage: python exp14_summary.py results/seeds/*.txt > results/exp14_seeds.txt
"""
import collections
import re
import sys

import numpy as np
from scipy.stats import beta

rows = collections.OrderedDict()
for path in sys.argv[1:]:
    head = open(path).readline().strip("# \n")
    cond = re.sub(r", seeds \d+\.\.\d+.*", "", head)
    for line in open(path):
        m = re.match(r"B=(\d+) (\S+) seed=(\d+) margin=([\d.]+) test=(\w+)", line)
        if m:
            key = (cond, int(m.group(1)), m.group(2))
            rows.setdefault(key, {})[int(m.group(3))] = (float(m.group(4)), m.group(5))

print("Worst P-class accuracy margin over noise seeds (limit 1); "
      "p95: one-sided 95 % upper bound on the failure probability")
for (cond, B, name), d in rows.items():
    ms = np.array([v[0] for v in d.values()])
    n, k = len(ms), int((ms > 1).sum())
    ub = beta.ppf(0.95, k + 1, n - k) if k < n else 1.0
    tests = collections.Counter(v[1] for v in d.values() if v[0] >= np.percentile(ms, 90))
    print(f"{cond} | B={B} {name:<5} n={n} pass {n - k}/{n}  median {np.median(ms):.2f}  "
          f"p99 {np.percentile(ms, 99):.2f}  max {ms.max():.2f}  "
          f"fail-prob <= {ub * 100:.2f} %  top-decile tests {dict(tests)}")
