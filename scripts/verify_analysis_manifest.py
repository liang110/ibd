"""Check the files used to score and tabulate the EstiScore study."""
import json
from pathlib import Path
from hashlib import sha256

ROOT = Path(__file__).resolve().parents[1]


def verify():
    manifest = json.loads((ROOT / "docs/analysis_manifest.json").read_text(encoding="utf-8"))
    errors = []
    for name, expected in manifest["files"].items():
        p = ROOT / name
        if not p.is_file():
            errors.append(name)
            continue
        data = p.read_bytes()
        if p.suffix != ".gz":
            data = data.replace(b"\r\n", b"\n")
        if sha256(data).hexdigest() != expected:
            errors.append(name)
    if errors:
        raise SystemExit("Missing or inconsistent files: " + ", ".join(errors))
    print("Verified", len(manifest["files"]), "analysis files.")


if __name__ == "__main__":
    verify()
