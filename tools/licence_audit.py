"""List the licence of every installed Python dependency of this package (CPU, offline).

    python tools/licence_audit.py            # table
    python tools/licence_audit.py --strict   # exit 1 if a package has no licence field or a copyleft one

Covers pip packages only. Model weights and external programs (Seed-VC, ComfyUI) are in docs/LIMITATIONS.md.
"""
from __future__ import annotations

import re
import sys
from importlib import metadata

COPYLEFT = re.compile(r"\b(A?GPL|LGPL)\b", re.I)


def licence_of(dist) -> str:
    md = dist.metadata
    lic = (md.get("License-Expression") or md.get("License") or "").strip()
    if not lic or len(lic) > 80:   # long text = the full licence body; use the classifier instead
        cl = [c.split("::")[-1].strip() for c in md.get_all("Classifier") or [] if c.startswith("License ::")]
        lic = "; ".join(cl) or (lic.splitlines()[0][:60] if lic else "")
    return lic or "UNKNOWN"


def requirements(name: str = "onegpu-longvideo") -> list[str]:
    try:
        reqs = metadata.requires(name) or []
    except metadata.PackageNotFoundError:
        reqs = []
    return sorted({re.split(r"[ ;<>=!\[~]", r, 1)[0] for r in reqs})


def main(argv=None) -> int:
    strict = "--strict" in (argv or sys.argv[1:])
    bad = 0
    for pkg in requirements():
        try:
            lic = licence_of(metadata.distribution(pkg))
        except metadata.PackageNotFoundError:
            lic = "not installed"
        flag = "UNKNOWN" in lic or bool(COPYLEFT.search(lic))
        bad += flag
        print(f"{pkg:28} {lic}{'   <-- check' if flag else ''}")
    return 1 if strict and bad else 0


if __name__ == "__main__":
    sys.exit(main())
