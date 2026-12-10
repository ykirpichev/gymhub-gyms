"""Which platforms an environment task's image is built for, and whether a cached image has exactly those.

    python .github/scripts/task_platforms.py platforms <problem.json>            prints linux/amd64[,linux/arm64]
    python .github/scripts/task_platforms.py matches <problem.json> <raw.json>  exit 0 when the cached image
                                                                                 (docker buildx imagetools inspect --raw)
                                                                                 has exactly those platforms

problem.json env.requires.arch: absent means both amd64 and arm64; "amd64" or "arm64" means only that one
(for example Terminal-Bench 2 tasks, whose upstream images are amd64 only). Any other value, including an
explicit null or "", is an error: it is never read as "absent".
"""

from __future__ import annotations

import json
import sys

BOTH = ("linux/amd64", "linux/arm64")
ARCHES = ("amd64", "arm64")


def platforms(meta: dict) -> tuple[str, ...]:
    requires = ((meta.get("env") or {}).get("requires")) if isinstance(meta, dict) else None
    if requires is None:
        return BOTH
    if not isinstance(requires, dict):
        raise ValueError("env.requires must be an object")
    if "arch" not in requires:
        return BOTH
    arch = requires["arch"]
    if not isinstance(arch, str) or arch not in ARCHES:
        raise ValueError(f"env.requires.arch must be one of {', '.join(ARCHES)} (got {arch!r})")
    return (f"linux/{arch}",)


def manifest_platforms(raw: dict) -> set[str] | None:
    """The image platforms in an OCI index or Docker manifest list (attestation entries, platform
    unknown/unknown, are ignored). None when it is not a list: its platforms cannot be told."""
    entries = raw.get("manifests") if isinstance(raw, dict) else None
    if not isinstance(entries, list):
        return None
    found = set()
    for entry in entries:
        platform = entry.get("platform") if isinstance(entry, dict) else None
        if not isinstance(platform, dict):
            continue
        os_name, arch = platform.get("os"), platform.get("architecture")
        if os_name == "unknown" or arch == "unknown":
            continue
        found.add(f"{os_name}/{arch}")
    return found


def matches(meta: dict, raw: dict) -> bool:
    return manifest_platforms(raw) == set(platforms(meta))


def main(argv: list[str]) -> int:
    try:
        if argv[:1] == ["platforms"] and len(argv) == 2:
            print(",".join(platforms(json.load(open(argv[1])))))
            return 0
        if argv[:1] == ["matches"] and len(argv) == 3:
            return 0 if matches(json.load(open(argv[1])), json.load(open(argv[2]))) else 1
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
