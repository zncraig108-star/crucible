#!/usr/bin/env bash
set -euo pipefail

VERSION="${1:-v0.1.0}"
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DIST_DIR="${ROOT_DIR}/dist"
STAGE_NAME="crucible-${VERSION}-linux-x86_64"
STAGE_DIR="${DIST_DIR}/${STAGE_NAME}"
ARCHIVE="${DIST_DIR}/${STAGE_NAME}.tar.gz"

cd "$ROOT_DIR"

if ! command -v blood >/dev/null 2>&1; then
    if [ -x "${HOME}/.blood/bin/blood" ]; then
        export PATH="${HOME}/.blood/bin:${PATH}"
    else
        echo "error: blood not found on PATH" >&2
        exit 1
    fi
fi

# Ensure Ffi.archives native bundle is fetched, then locate wgpu-native prefix
# (pkg/ui's linux/wgpu_linux.c needs webgpu/webgpu.h on the C include path too).
blood pkg fetch >/dev/null 2>&1 || true

WGPU_PREFIX=""
for candidate in \
    "${BLOOD_PKG_CACHE:-${HOME}/.cache/blood/v1/pkgs}/native/95a4d90c071005a98d03eab348beaa6b07e16eb00d1dcdb9f8348f75eb97ec5a" \
    "${HOME}/.blood/cache/v1/pkgs/native/95a4d90c071005a98d03eab348beaa6b07e16eb00d1dcdb9f8348f75eb97ec5a" \
    "${HOME}/.local/wgpu-native" \
    "/usr/local"; do
    if [ -f "${candidate}/lib/libwgpu_native.so" ] && [ -f "${candidate}/include/webgpu/webgpu.h" ]; then
        WGPU_PREFIX="$candidate"
        break
    fi
done

if [ -z "$WGPU_PREFIX" ]; then
    SO_HIT="$(find "${HOME}/.cache" "${HOME}/.blood" -name 'libwgpu_native.so' 2>/dev/null | head -n 1 || true)"
    if [ -n "$SO_HIT" ]; then
        WGPU_PREFIX="$(dirname "$(dirname "$SO_HIT")")"
    fi
fi

if [ -z "$WGPU_PREFIX" ] || [ ! -f "${WGPU_PREFIX}/lib/libwgpu_native.so" ]; then
    echo "error: could not locate wgpu-native prefix (libwgpu_native.so + include/webgpu/webgpu.h)" >&2
    exit 1
fi

# Blood treats <prefix>/include as a toolchain header root when BLOOD_CC resides in <prefix>/bin
# with "clang" in its filename (no .sh suffix). Place the wrapper inside $WGPU_LOCAL/bin.
WGPU_LOCAL="${HOME}/.local/wgpu-native"
if [ ! -f "${WGPU_LOCAL}/include/webgpu/webgpu.h" ] || [ ! -f "${WGPU_LOCAL}/lib/libwgpu_native.so" ]; then
    mkdir -p "${WGPU_LOCAL}"
    cp -R "${WGPU_PREFIX}/include" "${WGPU_LOCAL}/"
    cp -R "${WGPU_PREFIX}/lib" "${WGPU_LOCAL}/"
fi

WGPU_SO="${WGPU_LOCAL}/lib/libwgpu_native.so"

REAL_CC="clang"
if command -v clang-19 >/dev/null 2>&1; then
    REAL_CC="$(command -v clang-19)"
elif command -v clang >/dev/null 2>&1; then
    REAL_CC="$(command -v clang)"
fi

mkdir -p "${WGPU_LOCAL}/bin"
WRAP_CC="${WGPU_LOCAL}/bin/wgpu-clang-portable"
cat > "${WRAP_CC}" << EOF
#!/bin/sh
prefix="${WGPU_LOCAL}"
exec "${REAL_CC}" -DUI_LINUX_HAS_WGPU=1 -I"\$prefix/include" -L"\$prefix/lib" "\$@"
EOF
chmod +x "${WRAP_CC}"
export BLOOD_CC="${WRAP_CC}"

echo "==> Building Crucible (${VERSION}) for linux-x86_64 (wgpu-native: ${WGPU_LOCAL})..."
blood build crucible.main --release -o "${ROOT_DIR}/crucible"

echo "==> Staging portable bundle from ${WGPU_SO}..."
rm -rf "$STAGE_DIR" "$ARCHIVE" "${DIST_DIR}"/crucible-v0.1.0*
mkdir -p "${STAGE_DIR}/bin" "${STAGE_DIR}/lib"

cp "${ROOT_DIR}/crucible" "${STAGE_DIR}/bin/crucible"
chmod 755 "${STAGE_DIR}/bin/crucible"
cp "$WGPU_SO" "${STAGE_DIR}/lib/libwgpu_native.so"
chmod 755 "${STAGE_DIR}/lib/libwgpu_native.so"
if command -v patchelf >/dev/null 2>&1; then
    patchelf --set-rpath '$ORIGIN/../lib' "${STAGE_DIR}/bin/crucible" || true
fi

cat > "${STAGE_DIR}/run.sh" << 'EOF'
#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export LD_LIBRARY_PATH="${SCRIPT_DIR}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
exec "${SCRIPT_DIR}/bin/crucible" "$@"
EOF
chmod +x "${STAGE_DIR}/run.sh"

cat > "${STAGE_DIR}/README.txt" << EOF
Crucible ${VERSION} — 3D Multi-Physics Engineering Simulator (Linux x86-64 Portable)
====================================================================================

Quick Start
-----------
  ./run.sh

Launch straight into a Proving Ground mode:
  ./run.sh --mode open_crucible      # Open Crucible (everything sandbox)
  ./run.sh --mode circuit_foundry    # Circuit Foundry (2D/3D PCB & MNA oscilloscope)
  ./run.sh --mode span_works         # Span Works (bridge & structural truss lab)
  ./run.sh --mode citadel_siege      # Citadel Siege (mortar masonry & ballistics)
  ./run.sh --mode aero_lab           # Aero Lab (BEM rotorcraft & wind tunnel)
  ./run.sh --mode blast_range        # Blast Range (wired drone + electric C4 breach)
  ./run.sh --mode materials_bench    # Materials Bench (64 SI materials thermal/electrical)

Headless Physics Benchmark:
  ./run.sh --sim-bench --mode blast_range --steps 80 --detonate

Zero-Restart Settings & Visual Overlays
---------------------------------------
Click "Settings" in the top bar to adjust MSAA, Shadow Resolution, Render Scale,
Bloom, Procedural Micro-Detail, and Physics Substeps live without restarting.
All 13 PBR surface textures are mathematically generated on the GPU (0 KB disk textures).

Runtime Requirements
--------------------
- Linux x86-64 with Vulkan 1.1+ driver (or Mesa Lavapipe software Vulkan)
- Wayland or X11 desktop libraries (standard on desktop Linux)
- libwgpu_native.so is bundled in ./lib/ and loaded automatically by ./run.sh
EOF

mkdir -p "$DIST_DIR"
tar -C "$DIST_DIR" -czf "$ARCHIVE" "$STAGE_NAME"

echo "==> Packaged: ${ARCHIVE}"
ls -lh "$ARCHIVE"
