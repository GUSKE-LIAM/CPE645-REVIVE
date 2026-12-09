"""Download the pretrained ONNX models used by AI repair into models/.

    python -m src.revive.download_models          download anything missing
    python -m src.revive.download_models --check  only report what's missing and why

About 1.1 GB in total. Every file is checked against its SHA-256 checksum.
Sources and licences:
  LaMa (Apache-2.0)            byte-identical mirror of Carve/LaMa-ONNX lama_fp32.onnx
  CodeFormer (S-Lab 1.0, non-commercial) and GFPGAN v1.4 (Apache-2.0), ONNX by facefusion
  YuNet (MIT)                  OpenCV Zoo
  U^2-Net human segmentation (Apache-2.0), via rembg
"""
import argparse
import hashlib
import ssl
import sys
import urllib.request
from pathlib import Path

MODELS = Path(__file__).resolve().parent.parent.parent / "models"
FILES = {
    "lama_fp32.onnx": (
        "https://github.com/neureps/carousel-fit-models/releases/download/lama-v1/lama-fp32-1faef5301d78.onnx",
        "1faef5301d78db7dda502fe59966957ec4b79dd64e16f03ed96913c7a4eb68d6"),
    "codeformer.onnx": (
        "https://github.com/facefusion/facefusion-assets/releases/download/models-3.0.0/codeformer.onnx",
        "21710e7ab61c82683576c428e9c1b6fe1ed419586b7b39e394c3449c294b550f"),
    "gfpgan_1.4.onnx": (
        "https://github.com/facefusion/facefusion-assets/releases/download/models-3.0.0/gfpgan_1.4.onnx",
        "accc4757b26bdb89b32b4d3500d4f79c9dff97c1dd7c7104bf9dcb95e3311385"),
    "face_detection_yunet_2023mar.onnx": (
        "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
        "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"),
    "u2net_human_seg.onnx": (
        "https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2net_human_seg.onnx",
        "01eb6a29a5c4d8edb30b56adad9bb3a2a0535338e480724a213e0acfd2d1c73c"),
}


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def ssl_context():
    """Python from python.org on macOS ships without root certificates; certifi fixes that."""
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


def fetch(url, target):
    tmp = target.with_suffix(".part")
    request = urllib.request.Request(url, headers={"User-Agent": "REVIVE-model-download"})
    with urllib.request.urlopen(request, context=ssl_context(), timeout=60) as response, \
            open(tmp, "wb") as out:
        total = int(response.headers.get("Content-Length") or 0)
        done, shown = 0, -1
        while block := response.read(1 << 20):
            out.write(block)
            done += len(block)
            if total and (pct := 100 * done // total) // 10 != shown:
                shown = pct // 10
                print(f"         {pct:3d}%  ({done >> 20} of {total >> 20} MB)", flush=True)
    return tmp


def check():
    print(f"Python running this: {sys.executable}")
    try:
        import onnxruntime
        print(f"onnxruntime:         {onnxruntime.__version__}  (ok)")
        runtime = True
    except Exception as exc:
        print(f"onnxruntime:         NOT USABLE ({type(exc).__name__}: {exc})")
        print(f"                     fix: {sys.executable} -m pip install onnxruntime")
        runtime = False
    print(f"Models folder:       {MODELS}")
    missing = [n for n in FILES if not (MODELS / n).exists()]
    for name in FILES:
        print(f"  {'ok     ' if name not in missing else 'MISSING'}  {name}")
    ready = runtime and "lama_fp32.onnx" not in missing
    print("\nREADY: AI repair will run." if ready else
          "\nNOT READY. Fix the lines above, then restart REVIVE (Control+C, then start it again).")
    return ready


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="only report what's missing")
    if parser.parse_args().check:
        sys.exit(0 if check() else 1)

    MODELS.mkdir(exist_ok=True)
    failed = []
    for name, (url, expected) in FILES.items():
        target = MODELS / name
        if target.exists() and sha256(target) == expected:
            print(f"ok       {name}")
            continue
        print(f"download {name}", flush=True)
        try:
            tmp = fetch(url, target)
        except ssl.SSLError as exc:
            failed.append(name)
            print(f"FAILED   {name}: SSL certificate error ({exc}).\n"
                  "         On a Mac, run: pip install certifi   then run this command again.\n"
                  "         (Or open Applications > Python 3.x > Install Certificates.command.)")
            continue
        except Exception as exc:
            failed.append(name)
            print(f"FAILED   {name}: {type(exc).__name__}: {exc}")
            continue
        if sha256(tmp) != expected:
            tmp.unlink()
            failed.append(name)
            print(f"FAILED   {name}: checksum mismatch; the file was deleted. Run the command again.")
            continue
        tmp.replace(target)
        print(f"ok       {name}")
    print()
    ready = check()
    if failed:
        sys.exit(f"\n{len(failed)} file(s) didn't download: {', '.join(failed)}. "
                 "Run the command again; finished files are kept.")
    sys.exit(0 if ready else 1)


if __name__ == "__main__":
    main()
