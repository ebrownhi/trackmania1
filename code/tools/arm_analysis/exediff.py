"""Compare section contents of the original TMNF exe and ModLoader's compat exe."""
import struct
A = r"C:\TmNationsForever\TmForever.exe"
B = r"C:\TMLoader\database\TmForever\products\TmForever\2.12.0-compat\TmForever.exe"

def sections(path):
    d = open(path, "rb").read()
    pe = struct.unpack_from("<I", d, 0x3C)[0]
    nsec = struct.unpack_from("<H", d, pe + 6)[0]
    optsize = struct.unpack_from("<H", d, pe + 20)[0]
    table = pe + 24 + optsize
    out = {}
    for i in range(nsec):
        o = table + 40 * i
        name = d[o:o + 8].rstrip(b"\0").decode()
        vsize, va, rsize, rptr = struct.unpack_from("<IIII", d, o + 8)
        out[name] = (va, d[rptr:rptr + rsize])
    return out

a, b = sections(A), sections(B)
print("sections:", list(a), "|", list(b))
for name in a:
    if name not in b:
        print(f"{name}: missing in compat"); continue
    va, da = a[name]; vb, db = b[name]
    n = min(len(da), len(db))
    diff = [i for i in range(n) if da[i] != db[i]]
    print(f"{name}: va 0x{va:08X}/0x{vb:08X} size {len(da)}/{len(db)} differing bytes {len(diff)}")
    if diff and name == ".text":
        runs = []
        start = prev = diff[0]
        for i in diff[1:]:
            if i != prev + 1:
                runs.append((start, prev)); start = i
            prev = i
        runs.append((start, prev))
        for s, e in runs[:20]:
            print(f"   .text VA 0x{0x400000 + va + s:08X}..0x{0x400000 + va + e:08X} ({e - s + 1} bytes)")
        print(f"   {len(runs)} differing runs")
