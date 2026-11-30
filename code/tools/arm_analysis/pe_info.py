import struct, sys
for path in sys.argv[1:]:
    d = open(path, "rb").read(4096)
    pe = struct.unpack_from("<I", d, 0x3C)[0]
    machine, nsec = struct.unpack_from("<HH", d, pe + 4)
    characteristics = struct.unpack_from("<H", d, pe + 22)[0]
    opt = pe + 24
    image_base = struct.unpack_from("<I", d, opt + 28)[0]
    dll_chars = struct.unpack_from("<H", d, opt + 70)[0]
    reloc_rva, reloc_size = struct.unpack_from("<II", d, opt + 96 + 5 * 8)
    print(path)
    print(f"  ImageBase=0x{image_base:08X} DllCharacteristics=0x{dll_chars:04X} "
          f"DYNAMIC_BASE={bool(dll_chars & 0x40)} FileChars=0x{characteristics:04X} "
          f"RELOCS_STRIPPED={bool(characteristics & 1)} LARGE_ADDRESS_AWARE={bool(characteristics & 0x20)} "
          f"reloc_dir size={reloc_size}")
