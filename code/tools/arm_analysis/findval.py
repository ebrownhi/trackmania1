import struct, sys
data = open(sys.argv[1], "rb").read()
record = 1668
for name, value in (("game(expected)", 0x3ac5326e), ("sim(actual)", 0x3ac53841), ("game w2", 0x3ac4322d), ("sim w2", 0x3ac43800)):
    needle = struct.pack("<I", value)
    hits = [(i // record + 1, i % record) for i in range(len(data) - 3) if data[i:i + 4] == needle]
    print(f"{name} 0x{value:08x}: {hits[:6]}")
