"""Path-ownership guard enforcing disjoint Track 1-5 file permissions."""
from __future__ import annotations

import argparse
import fnmatch
from pathlib import Path, PurePosixPath
import subprocess
import sys

try:
    from tsum.schema import MEMBER_TO_TRACK, TRACK_OWNERSHIP
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from tsum.schema import MEMBER_TO_TRACK, TRACK_OWNERSHIP

_FORBIDDEN_SUFFIXES = frozenset({".npy", ".npz", ".parquet", ".ckpt", ".pkl", ".pt", ".pth", ".tar", ".txt", ".mp4"})
_OWNER_MEMBER = "김태형"
_OWNER_EXTRA_PATTERNS = ("docs/superpowers/", "docs/final-presentation-briefing.md")


def _normalize_cli(path: str) -> str:
    norm = path.replace("\\", "/")
    return norm[2:] if norm.startswith("./") else norm


def _is_forbidden(path: str) -> bool:
    p = PurePosixPath(path)
    if ".." in p.parts:
        return True
    if p.suffix.lower() in _FORBIDDEN_SUFFIXES:
        return True
    if p.name == "bundle.json" or p.name.endswith("_bundle.json"):
        return True
    if any(part in {"data", "tsum_data"} for part in p.parts):
        return True
    if p.parts and p.parts[0] == "labels":
        return True
    return p.suffix.lower() == ".csv" and not path.startswith("results/tables/")


def _is_allowed(path: str, patterns: tuple[str, ...]) -> bool:
    if _is_forbidden(path):
        return False
    p = PurePosixPath(path)
    for pat in patterns:
        if pat.endswith("/"):
            if path.startswith(pat):
                return True
        elif any(ch in pat for ch in "*?["):
            pat_p = PurePosixPath(pat)
            if p.parent == pat_p.parent and fnmatch.fnmatchcase(p.name, pat_p.name):
                return True
        elif path == pat:
            return True
    return False


def _git_changed_paths() -> list[str]:
    proc = subprocess.run(
        ["git", "-c", "core.quotePath=false", "status", "--porcelain=v1", "-z", "-uall", "--no-renames"],
        capture_output=True, check=True,
    )
    paths: list[str] = []
    for raw in proc.stdout.split(b"\x00"):
        if len(raw) < 4:
            continue
        path = raw[3:].decode("utf-8", errors="surrogateescape")
        paths.append(path[2:] if path.startswith("./") else path)
    return paths


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify changed files belong to member's track.")
    parser.add_argument("--member", required=True, help="Team member name")
    parser.add_argument("--paths", nargs="*", help="Explicit paths to check (defaults to git status)")
    parser.add_argument("--owner-integration", action="store_true", help="Allow repo owner full-track consolidation")
    args = parser.parse_args(argv)

    track = MEMBER_TO_TRACK.get(args.member)
    if track is None:
        valid = ", ".join(MEMBER_TO_TRACK)
        print(f"Unknown member '{args.member}'. Valid members: {valid}", file=sys.stderr)
        return 1

    if args.owner_integration:
        if args.member != _OWNER_MEMBER:
            print(f"--owner-integration is restricted to repo owner '{_OWNER_MEMBER}'.", file=sys.stderr)
            return 1
        patterns = tuple(p for group in TRACK_OWNERSHIP.values() for p in group) + _OWNER_EXTRA_PATTERNS
    else:
        patterns = TRACK_OWNERSHIP[track]

    paths = [_normalize_cli(p) for p in args.paths] if args.paths is not None else _git_changed_paths()
    disallowed = [p for p in paths if not _is_allowed(p, patterns)]
    if disallowed:
        print(f"[{track} / {args.member}] Disallowed paths:", file=sys.stderr)
        for p in disallowed:
            print(f"  - {p}", file=sys.stderr)
        return 1

    print(f"[{track} / {args.member}] Ownership check passed ({len(paths)} path(s)).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
