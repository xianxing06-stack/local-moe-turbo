"""Pure-stdlib Windows PE32+ (x64) import-table verifier.

Inspects every *.exe and *.dll in a portable Windows bin/ directory and confirms that
every imported DLL resolves to either:
  1. A DLL bundled inside bin/,
  2. A Windows OS system DLL in System32 (or Windows API-set contract api-ms-win-* / ext-ms-*), or
  3. An allowed NVIDIA GPU driver DLL (nvcuda.dll, nvml.dll) present on RTX 3050 PCs
     but absent on GPU-less GitHub Actions runners.
"""
from __future__ import annotations

import os
import struct
import sys
from pathlib import Path

NVIDIA_DRIVER_DLLS = {"nvcuda.dll", "nvml.dll"}


def parse_pe_imports(path: Path) -> list[str]:
    data = path.read_bytes()
    if len(data) < 0x40 or data[:2] != b"MZ":
        raise ValueError(f"{path.name}: not a valid MZ/PE binary")
    pe_off = struct.unpack_from("<I", data, 0x3C)[0]
    if data[pe_off:pe_off + 4] != b"PE\x00\x00":
        raise ValueError(f"{path.name}: missing PE signature")
    coff_off = pe_off + 4
    num_sections = struct.unpack_from("<H", data, coff_off + 2)[0]
    opt_size = struct.unpack_from("<H", data, coff_off + 16)[0]
    opt_off = coff_off + 20
    magic = struct.unpack_from("<H", data, opt_off)[0]
    if magic == 0x20B:  # PE32+
        dd_off = opt_off + 112
    elif magic == 0x10B:  # PE32
        dd_off = opt_off + 96
    else:
        raise ValueError(f"{path.name}: unknown optional header magic {magic:#x}")

    import_rva, import_size = struct.unpack_from("<II", data, dd_off + 8)
    if import_rva == 0 or import_size == 0:
        return []

    sec_off = opt_off + opt_size
    sections: list[tuple[int, int, int]] = []
    for i in range(num_sections):
        s = sec_off + i * 40
        vsize, vaddr, rsize, roff = struct.unpack_from("<IIII", data, s + 8)
        sections.append((vaddr, max(vsize, rsize), roff))

    def rva_to_off(rva: int) -> int | None:
        for vaddr, span, roff in sections:
            if vaddr <= rva < vaddr + span:
                return roff + (rva - vaddr)
        return None

    off = rva_to_off(import_rva)
    if off is None:
        return []

    imports: list[str] = []
    while off + 20 <= len(data):
        orig_first, ts, fwd, name_rva, first_thunk = struct.unpack_from("<IIIII", data, off)
        if orig_first == 0 and name_rva == 0 and first_thunk == 0:
            break
        noff = rva_to_off(name_rva)
        if noff is not None:
            end = data.find(b"\x00", noff)
            if end > noff:
                imports.append(data[noff:end].decode("ascii", errors="replace"))
        off += 20
    return imports


def main() -> int:
    if len(sys.argv) < 2:
        print("Usage: verify_win_pe_deps.py <bin_dir>", file=sys.stderr)
        return 2
    bin_dir = Path(sys.argv[1]).resolve()
    bundled = {p.name.lower() for p in bin_dir.iterdir() if p.is_file() and p.suffix.lower() == ".dll"}
    sys32 = Path(os.environ.get("WINDIR", r"C:\Windows")) / "System32"
    sys_dlls = {p.name.lower() for p in sys32.iterdir() if p.is_file() and p.suffix.lower() == ".dll"} if sys32.exists() else set()

    binaries = sorted(p for p in bin_dir.iterdir() if p.is_file() and p.suffix.lower() in (".exe", ".dll"))
    if not binaries:
        print(f"ERROR: no .exe/.dll found in {bin_dir}", file=sys.stderr)
        return 1

    missing: list[tuple[str, str]] = []
    nvidia_refs: list[tuple[str, str]] = []
    for b in binaries:
        imps = parse_pe_imports(b)
        ext = []
        for dll in imps:
            low = dll.lower()
            if low in bundled:
                continue
            if low in NVIDIA_DRIVER_DLLS:
                nvidia_refs.append((b.name, dll))
                continue
            if low.startswith(("api-ms-win-", "ext-ms-")) or low in sys_dlls:
                continue
            missing.append((b.name, dll))
            ext.append(dll)
        print(f"[PE] {b.name:<28} ({len(imps):2d} imports)" + (f"  MISSING: {ext}" if ext else "  OK"), flush=True)

    if nvidia_refs:
        print("[PE] NVIDIA driver DLL references (provided by GeForce driver on target RTX 3050 PC):", flush=True)
        for bn, dn in nvidia_refs:
            print(f"     - {bn} -> {dn}", flush=True)

    if missing:
        print("\nERROR: Unresolved DLL dependencies detected:", file=sys.stderr)
        for bn, dn in missing:
            print(f"  {bn} requires {dn} (not in bin/ and not in System32)", file=sys.stderr)
        return 1

    print(f"[PE] ALL {len(binaries)} Windows x64 binaries/DLLs passed transitive dependency verification!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
