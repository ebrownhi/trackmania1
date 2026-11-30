"""Map byte differences between two determinism_test run files to (tick, field)."""
import struct, sys
from collections import Counter
sys.path.insert(0, "oracle")
from determinism_test import FIELDS  # noqa: E402

# Field sizes for the 1668-byte record, derived from SimStateData layout used by determinism_test.
a = open(sys.argv[1], "rb").read()
b = open(sys.argv[2], "rb").read()
record = 1668
sizes = [int(s) for s in sys.argv[3].split(",")] if len(sys.argv) > 3 else None
diffs = [i for i in range(min(len(a), len(b))) if a[i] != b[i]]
print(f"{len(diffs)} differing bytes, {len(a)} total")
by_tick = Counter(i // record for i in diffs)
print("ticks with differences:", sorted(by_tick.items()))
if sizes:
    bounds = []
    off = 0
    for f, s in zip(FIELDS, sizes):
        bounds.append((off, off + s, f.name)); off += s
    by_field = Counter()
    for i in diffs:
        o = i % record
        for lo, hi, name in bounds:
            if lo <= o < hi:
                by_field[(name, o - lo)] += 1
    for (name, off), n in sorted(by_field.items(), key=lambda x: (x[0][0], x[0][1]))[:40]:
        print(f"  {name} +{off}: {n} ticks")
first = diffs[0] if diffs else None
if first is not None:
    t, o = divmod(first, record)
    print(f"first diff: tick {t + 1}, record offset {o}: {a[first-4:first+8].hex()} vs {b[first-4:first+8].hex()}")
