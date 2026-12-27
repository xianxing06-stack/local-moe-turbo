"""Assembles a zero-dependency portable Windows x64 CUDA sm_86 package for Inkling-2-Mini-Base:
  - bin/       : mantissa-ik2.exe, ik2_cpu_test.exe, ik2_turbo_test.exe, llama-server.exe,
                 llama-completion.exe, llama-quantize.exe, llama-bench.exe, llama/ggml DLLs,
                 and NVIDIA CUDA 12.8 runtime/cuBLAS DLLs (no CUDA Toolkit or VS install needed)
  - python/    : embeddable CPython 3.12.10 + preinstalled wheels (no Python install needed)
  - mantissa/  : patched serve/ (with /v1/completions), tools/, docs/, pre-fetched Inkling-2 tokenizer
  - configs/, scripts/windows/, tools/, eval/*.json, README.md, RUN_ME_WINDOWS.bat
"""
from __future__ import annotations

import argparse
import hashlib
import io
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

PYTHON_VER = "3.12.10"
PACKAGES = [
    "numpy",
    "jinja2",
    "regex",
    "pyyaml",
    "tqdm",
    "requests",
    "pillow",
    "psutil",
    "jsonschema>=4.18,<5",
    "huggingface_hub",
]
SKIP = shutil.ignore_patterns("test_*.py", "__pycache__", "*.pyc", "fake_*.py", "*_fake_*.py", "fixtures")


def find_first(root: Path, patterns: list[str]) -> Path | None:
    for pat in patterns:
        hits = sorted(p for p in root.rglob(pat) if p.is_file())
        if hits:
            return hits[0]
    return None


def copy_if_found(root: Path, pattern: str, dst_dir: Path, required: bool = False) -> list[Path]:
    hits = sorted(p for p in root.rglob(pattern) if p.is_file())
    if not hits and required:
        sys.exit(f"ERROR: required file matching '{pattern}' not found under {root}")
    copied = []
    seen_names = set()
    for h in hits:
        if h.name.lower() in seen_names:
            continue
        seen_names.add(h.name.lower())
        shutil.copy2(h, dst_dir / h.name)
        copied.append(dst_dir / h.name)
        print(f"  + bin/{h.name} ({h.stat().st_size / (1024 * 1024):.1f} MiB)", flush=True)
    return copied


def install_embeddable_python(dest: Path) -> None:
    url = f"https://www.python.org/ftp/python/{PYTHON_VER}/python-{PYTHON_VER}-embed-amd64.zip"
    print(f"[PYTHON] Downloading {url}", flush=True)
    with urllib.request.urlopen(url, timeout=120) as r:
        zipfile.ZipFile(io.BytesIO(r.read())).extractall(dest)
    pth = find_first(dest, ["python*._pth"])
    if not pth:
        sys.exit("ERROR: python*._pth not found in embeddable zip")
    lines = [ln for ln in pth.read_text(encoding="utf-8").splitlines() if ln.strip() and ln.strip() != "#import site"]
    lines += ["Lib\\site-packages", "..\\mantissa", "..\\mantissa\\tools", "..", "import site"]
    pth.write_text("\r\n".join(lines) + "\r\n", encoding="utf-8")
    site = dest / "Lib" / "site-packages"
    site.mkdir(parents=True, exist_ok=True)
    pyver = PYTHON_VER.rsplit(".", 1)[0]
    print(f"[PYTHON] Installing wheels into {site} ...", flush=True)
    subprocess.check_call([
        sys.executable, "-m", "pip", "install", "--quiet", "--disable-pip-version-check",
        "--no-compile", "--only-binary=:all:", "--platform", "win_amd64",
        "--python-version", pyver, "--implementation", "cp",
        "--target", str(site), *PACKAGES,
    ])


def copy_msvc_runtime_dlls(py_dir: Path, bin_dir: Path) -> None:
    import os
    search_dirs = [py_dir]
    redist = os.environ.get("VCToolsRedistDir")
    if redist:
        search_dirs.append(Path(redist) / "x64")
    sys32 = Path(os.environ.get("WINDIR", r"C:\Windows")) / "System32"
    if sys32.exists():
        search_dirs.append(sys32)
    for dll in ("vcruntime140.dll", "vcruntime140_1.dll", "msvcp140.dll", "msvcp140_1.dll", "vcomp140.dll", "concrt140.dll"):
        if (bin_dir / dll).exists():
            continue
        for root in search_dirs:
            if not root.exists():
                continue
            direct = root / dll
            hit = direct if direct.is_file() else find_first(root, [dll])
            if hit:
                shutil.copy2(hit, bin_dir / dll)
                print(f"  + bin/{dll} ({(bin_dir / dll).stat().st_size / 1024:.0f} KiB)", flush=True)
                break

    # Bundle OpenSSL 3 x64 DLLs linked by llama-common.dll / llama-server-impl.dll when CMake detects OpenSSL
    ssl_dirs = [
        Path(r"C:\Program Files\OpenSSL\bin"),
        Path(r"C:\Program Files\OpenSSL-Win64\bin"),
    ]
    if os.environ.get("OPENSSL_ROOT_DIR"):
        ssl_dirs.insert(0, Path(os.environ["OPENSSL_ROOT_DIR"]) / "bin")
    for p in os.environ.get("PATH", "").split(os.pathsep):
        if p and "openssl" in p.lower():
            ssl_dirs.append(Path(p))
    for dll in ("libssl-3-x64.dll", "libcrypto-3-x64.dll"):
        if (bin_dir / dll).exists():
            continue
        for root in ssl_dirs:
            if not root.exists():
                continue
            direct = root / dll
            hit = direct if direct.is_file() else find_first(root, [dll])
            if hit:
                shutil.copy2(hit, bin_dir / dll)
                print(f"  + bin/{dll} ({(bin_dir / dll).stat().st_size / 1024:.0f} KiB)", flush=True)
                break


def extract_mantissa_tokenizer(py_exe: Path, m_dst: Path, tmp_dir: Path) -> None:
    """Fetch only the first 16 MiB (GGUF metadata header) of Inkling-2-Mini-Base-AD-IQ2_S.gguf
    and extract Mantissa's verified vocab.json / merges.txt / token_type.json / tokenizer.json."""
    gguf_url = "https://huggingface.co/AtomicChat/Inkling-2-Mini-Base-GGUF/resolve/main/Inkling-2-Mini-Base-AD-IQ2_S.gguf"
    hdr_bytes = 16 * 1024 * 1024
    hdr_path = tmp_dir / "ik2_header.gguf"
    print(f"[TOK] Fetching first 16 MiB GGUF header from {gguf_url} ...", flush=True)
    req = urllib.request.Request(gguf_url, headers={"Range": f"bytes=0-{hdr_bytes - 1}", "User-Agent": "inkling2-packager/1.0"})
    with urllib.request.urlopen(req, timeout=180) as r, open(hdr_path, "wb") as f:
        remaining = hdr_bytes
        while remaining > 0:
            chunk = r.read(min(1 << 20, remaining))
            if not chunk:
                break
            f.write(chunk)
            remaining -= len(chunk)
    print(f"[TOK] Header saved ({hdr_path.stat().st_size / (1024 * 1024):.1f} MiB); running strata_tokenizer.py ...", flush=True)
    ik2_dir = m_dst / "ik2"
    ik2_dir.mkdir(parents=True, exist_ok=True)
    tpl = m_dst / "tools" / "ik2" / "chat_template.jinja"
    cmd = [str(py_exe), str(m_dst / "tools" / "strata_tokenizer.py"), "--gguf", str(hdr_path), "--out", str(ik2_dir), "--check"]
    if tpl.exists():
        cmd += ["--chat-template", str(tpl)]
    subprocess.check_call(cmd)
    hdr_path.unlink(missing_ok=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="Root of inkling2-base-rtx3050-turbo")
    ap.add_argument("--mantissa-src", required=True)
    ap.add_argument("--mantissa-build", required=True)
    ap.add_argument("--llama-build", required=True)
    ap.add_argument("--cuda", required=True)
    ap.add_argument("--version", default="v1.0.0")
    ap.add_argument("--out", default="dist")
    a = ap.parse_args()

    repo = Path(a.repo).resolve()
    m_src = Path(a.mantissa_src).resolve()
    m_bld = Path(a.mantissa_build).resolve()
    l_bld = Path(a.llama_build).resolve()
    cuda = Path(a.cuda).resolve()
    out = Path(a.out).resolve()

    bundle_name = f"inkling2-base-rtx3050-win64-cuda128-sm86-{a.version}"
    dist = out / bundle_name
    if dist.exists():
        shutil.rmtree(dist)
    bin_dir = dist / "bin"
    bin_dir.mkdir(parents=True)

    print("[PACK] Copying built Windows CUDA sm_86 binaries + CUDA runtime DLLs...", flush=True)
    for exe in ("mantissa-ik2.exe", "ik2_cpu_test.exe", "ik2_turbo_test.exe"):
        copy_if_found(m_bld, exe, bin_dir, required=(exe == "mantissa-ik2.exe"))
    for exe in ("llama-server.exe", "llama-completion.exe", "llama-quantize.exe", "llama-bench.exe"):
        copy_if_found(l_bld, exe, bin_dir, required=True)
    # Copy EVERY llama.cpp / ggml / mtmd DLL (llama-common.dll, llama-*-impl.dll, mtmd.dll, ggml*.dll, llama.dll)
    copy_if_found(l_bld, "*.dll", bin_dir, required=True)
    for dll_pat in ("cublas64_*.dll", "cublasLt64_*.dll", "cudart64_*.dll"):
        copy_if_found(cuda, dll_pat, bin_dir, required=("cublas" in dll_pat))

    print("[PACK] Copying patched Mantissa server + tools...", flush=True)
    m_dst = dist / "mantissa"
    shutil.copytree(m_src / "serve", m_dst / "serve", ignore=SKIP)
    shutil.copytree(m_src / "tools", m_dst / "tools", ignore=SKIP)
    for f in ("mantissa.py", "setup.py", "VERSION", "LICENSE"):
        if (m_src / f).exists():
            shutil.copy2(m_src / f, m_dst / f)
    shutil.copytree(m_src / "docs" / "inkling2-mini", m_dst / "docs" / "inkling2-mini")

    print("[PACK] Copying configs, scripts, tools, docs, and 1-click launcher...", flush=True)
    shutil.copytree(repo / "configs", dist / "configs")
    shutil.copytree(repo / "scripts", dist / "scripts")
    shutil.copytree(repo / "tools", dist / "tools", ignore=SKIP)
    (dist / "eval").mkdir()
    for jf in (repo / "eval").glob("*.json"):
        shutil.copy2(jf, dist / "eval" / jf.name)
    (dist / "models").mkdir()
    (dist / "models" / "PUT_GGUF_HERE.txt").write_text(
        "Double-click RUN_ME_WINDOWS.bat to automatically download Inkling-2-Mini-Base-AD-IQ2_S.gguf here.\r\n",
        encoding="utf-8",
    )
    shutil.copy2(repo / "README.md", dist / "README.md")
    bat_text = (repo / "RUN_ME_WINDOWS.bat").read_text(encoding="utf-8")
    (dist / "RUN_ME_WINDOWS.bat").write_bytes(bat_text.replace("\r\n", "\n").replace("\n", "\r\n").encode("ascii"))

    install_embeddable_python(dist / "python")
    copy_msvc_runtime_dlls(dist / "python", bin_dir)
    extract_mantissa_tokenizer(dist / "python" / "python.exe", m_dst, out)

    zpath = out / "inkling2-base-rtx3050-win64-cuda128-sm86.zip"
    print(f"[ZIP] Creating {zpath} ...", flush=True)
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for p in sorted(dist.rglob("*")):
            if p.is_file():
                z.write(p, Path("inkling2-base-rtx3050-turbo") / p.relative_to(dist))
    h = hashlib.sha256()
    with open(zpath, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    digest = h.hexdigest()
    (out / "inkling2-base-rtx3050-win64-cuda128-sm86.zip.sha256").write_text(
        f"{digest}  {zpath.name}\n", encoding="utf-8"
    )
    print(f"[DONE] {zpath.name}: {zpath.stat().st_size / (1024 * 1024):.1f} MiB | sha256={digest}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
