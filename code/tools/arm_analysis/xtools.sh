#!/usr/bin/env bash
# No-sudo x86-64 toolchain in ~/xtools: zig cc (cross compiler), qemu-x86_64 (user emulation),
# and Ubuntu's amd64 glibc 2.39-0ubuntu8.7 as the runtime sysroot (same libm upstream links).
set -euo pipefail
X=~/xtools; mkdir -p "$X/dl" "$X/sysroot" "$X/qemu" "$X/bin"
cd "$X/dl"
ZIG=zig-linux-aarch64-0.13.0
[ -d "$X/$ZIG" ] || { curl -fsSLO "https://ziglang.org/download/0.13.0/$ZIG.tar.xz"; tar -xf "$ZIG.tar.xz" -C "$X"; }
"$X/$ZIG/zig" version
# qemu-user-static: arm64 package, downloaded and unpacked without installing.
ls qemu-user-static_*.deb >/dev/null 2>&1 || apt-get download qemu-user-static >/dev/null
dpkg -x qemu-user-static_*.deb "$X/qemu"
QEMU=$(find "$X/qemu" -name 'qemu-x86_64-static' -o -name 'qemu-x86_64' | head -1)
"$QEMU" --version | head -1
# amd64 glibc runtime matching the arm64 system version.
GLIBC=libc6_2.39-0ubuntu8.12_amd64.deb
for base in http://archive.ubuntu.com/ubuntu/pool/main/g/glibc http://security.ubuntu.com/ubuntu/pool/main/g/glibc; do
  [ -s "$GLIBC" ] && break
  curl -fsSLO "$base/$GLIBC" || rm -f "$GLIBC"
done
[ -s "$GLIBC" ] || { echo "could not download $GLIBC"; exit 1; }
dpkg -x "$GLIBC" "$X/sysroot"
# usrmerge layout: binaries ask for /lib64/ld-linux-x86-64.so.2
for d in lib lib64; do [ -e "$X/sysroot/$d" ] || ln -s "usr/$d" "$X/sysroot/$d"; done
ls "$X/sysroot/usr/lib/x86_64-linux-gnu/" | grep -E '^(libc\.so|libm\.so|ld-linux)'
# Wrappers for CMake.
cat > "$X/bin/zcc" <<EOF
#!/bin/sh
exec "$X/$ZIG/zig" cc -target x86_64-linux-gnu.2.39 "\$@"
EOF
cat > "$X/bin/zar" <<EOF
#!/bin/sh
exec "$X/$ZIG/zig" ar "\$@"
EOF
cat > "$X/bin/zranlib" <<EOF
#!/bin/sh
exec "$X/$ZIG/zig" ranlib "\$@"
EOF
cat > "$X/bin/qemu64" <<EOF
#!/bin/sh
exec "$QEMU" -L "$X/sysroot" "\$@"
EOF
chmod +x "$X/bin/"*
# Smoke: hello world with libm, run under qemu.
cat > /tmp/hello.c <<'EOF'
#include <math.h>
#include <stdio.h>
int main(void) { volatile float x = 0.5f; printf("sinf(0.5)=%a arch-ok\n", sinf(x)); return 0; }
EOF
"$X/bin/zcc" -O2 /tmp/hello.c -o /tmp/hello_x86 -lm
file /tmp/hello_x86 | cut -c1-90
"$X/bin/qemu64" /tmp/hello_x86
echo XTOOLS_OK
