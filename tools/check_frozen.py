"""Audit existing local files. No model loading, downloads or device calls."""
import argparse
import hashlib
from pathlib import Path

import config
from src_clean.runtime.frozen_prompt_service import audit_assets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage-normalization", action="store_true",
                        help="Place an exact, verified copy of the stats at the frozen relative path")
    args = parser.parse_args()
    if args.stage_normalization:
        stats = next(r for r in audit_assets()["assets"] if r["role"] == "signal_normalization")
        target = Path(stats["path"])
        content = config.SIGNAL_NORMALIZATION.read_bytes()
        if hashlib.sha256(content).hexdigest() != stats["expected_sha256"]:
            raise SystemExit("The supplied statistics differ from the frozen reference.")
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as stream:
                stream.write(content)
    failed = False
    for item in audit_assets(hash_assets=True)["assets"]:
        ok = item["exists"] and item.get("sha256") == item["expected_sha256"]
        print("OK" if ok else "MISSING OR DIFFERENT", item["role"], item["path"])
        failed |= not ok
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
