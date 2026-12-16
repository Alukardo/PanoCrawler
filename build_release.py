"""Export a pinned PanoCrawler tree with a deterministic deployment manifest."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile


def build(ref: str, output: Path) -> None:
    commit = subprocess.check_output(
        ["git", "rev-parse", "--verify", "--end-of-options", ref + "^{commit}"],
        text=True,
    ).strip()
    output.mkdir(parents=True, exist_ok=False)
    files = []
    with subprocess.Popen(["git", "archive", commit], stdout=subprocess.PIPE) as git:
        with tarfile.open(fileobj=git.stdout, mode="r|") as archive:
            for entry in archive:
                if entry.isdir() or entry.name in {".gitignore", ".apikey.example"}:
                    continue
                path = output / entry.name
                if not entry.isfile() or not path.resolve().is_relative_to(output.resolve()):
                    raise ValueError(entry.name)
                data = archive.extractfile(entry).read()
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
                files.append({
                    "path": entry.name,
                    "bytes": len(data),
                    "sha256": hashlib.sha256(data).hexdigest(),
                })
        if git.wait():
            raise RuntimeError("git archive failed")
    manifest = {"producer": "PanoCrawler", "source_git_head": commit, "files": files}
    payload = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
    (output / "release-manifest.json").write_bytes(payload)
    print(hashlib.sha256(payload).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ref")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build(args.ref, args.output)
