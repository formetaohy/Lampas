import argparse
import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def find_program(name):
    found = shutil.which(name)
    if found:
        return Path(found)
    sdk = os.environ.get("VULKAN_SDK")
    if sdk:
        for candidate in (Path(sdk) / "Bin" / f"{name}.exe", Path(sdk) / "Bin" / name):
            if candidate.exists():
                return candidate
    raise SystemExit(f"cannot find {name}: put it on PATH or set VULKAN_SDK")


def run(command, expect=()):
    print("+", " ".join(str(part) for part in command), flush=True)
    completed = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
    output = (completed.stdout or "") + (completed.stderr or "")
    print(output.strip()[-2000:] if output.strip() else "(no output)", flush=True)
    if completed.returncode != 0:
        raise SystemExit(f"failed ({completed.returncode}): {command[1] if len(command) > 1 else command[0]}")
    for needle in expect:
        if needle not in output:
            raise SystemExit(f"missing {needle!r} in output of: {' '.join(str(p) for p in command)}")
    return output


def hash_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description="Run the lampas regression matrix")
    parser.add_argument("--out", default=ROOT / "target" / "regression-verify")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    lampas = ROOT / "target" / "release" / ("lampas.exe" if os.name == "nt" else "lampas")
    if not lampas.exists():
        run(["cargo", "build", "--workspace", "--all-features", "--release", "--locked"])

    cube = out / "vkcube.lampas"
    run([str(lampas), "capture", "--out", str(cube), "--frames", "1..3",
         "--exit-after-capture", "--timeout", "60", "--", str(find_program("vkcube")), "--present_mode", "2"])
    run([str(lampas), "validate", str(cube)], expect=("valid", "warnings 0"))

    hashes = set()
    for index in range(3):
        png = out / f"replay{index + 1}.png"
        run([str(lampas), "replay", "--out", str(png), "--force", str(cube), "--frame", "3"],
            expect=("compare identical", "warnings 0"))
        hashes.add(hash_file(png))
    if len(hashes) != 1:
        raise SystemExit("independent replays are not byte-identical")

    run([str(lampas), "replay", "--validate", "--out", str(out / "replay-validate.png"),
         "--force", str(cube), "--frame", "2"],
        expect=("compare identical", "messages=0"))

    cubepp = out / "vkcubepp.lampas"
    run([str(lampas), "capture", "--out", str(cubepp), "--frames", "1",
         "--exit-after-capture", "--timeout", "60", "--", str(find_program("vkcubepp")), "--present_mode", "2"])
    run([str(lampas), "replay", "--validate", "--out", str(out / "replay-pp.png"),
         "--force", str(cubepp)], expect=("compare identical", "messages=0", "warnings 0"))

    print("regression matrix passed")


if __name__ == "__main__":
    main()
