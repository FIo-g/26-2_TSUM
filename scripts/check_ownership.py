"""Path-ownership guard enforcing disjoint Track 1-5 file permissions."""
from __future__ import annotations

import argparse
import fnmatch
from pathlib import Path
import subprocess
import sys

try:
    from tsum.schema import MEMBER_TO_TRACK, TRACK_OWNERSHIP
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from tsum.schema import MEMBER_TO_TRACK, TRACK_OWNERSHIP


def _normalize(path: str) -> str:
    norm = path.strip()
    if len(norm) >= 2 and norm[0] == '"' and norm[-1] == '"':
        norm = norm[1:-1]
    norm = norm.replace("\\", "/")
    if norm.startswith("./"):
        norm = norm[2:]
    return norm


def _is_allowed(path: str, patterns: tuple[str, ...]) -> bool:
    for pat in patterns:
        if pat.endswith("/"):
            if path.startswith(pat):
                return True
        elif any(ch in pat for ch in "*?["):
            if fnmatch.fnmatchcase(path, pat):
                return True
        elif path == pat:
            return True
    return False


def _git_changed_paths() -> list[str]:
    proc = subprocess.run(
        ["git", "-c", "core.quotePath=false", "status", "--porcelain", "-uall"],
        capture_output=True, text=True, check=True,
    )
    paths: list[str] = []
    for line in proc.stdout.splitlines():
        if len(line) < 4:
            continue
        body = line[3:]
        if " -> " in body:
            old_p, new_p = body.split(" -> ", 1)
            paths.extend([_normalize(old_p), _normalize(new_p)])
        else:
            paths.append(_normalize(body))
    return paths


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify changed files belong to member's track.")
    parser.add_argument("--member", required=True, help="Team member name")
    parser.add_argument("--paths", nargs="*", help="Explicit paths to check (defaults to git status)")
    args = parser.parse_args(argv)

    track = MEMBER_TO_TRACK.get(args.member)
    if track is None:
        valid = ", ".join(MEMBER_TO_TRACK)
        print(f"Unknown member '{args.member}'. Valid members: {valid}", file=sys.stderr)
        return 1

    paths = [_normalize(p) for p in args.paths] if args.paths is not None else _git_changed_paths()
    patterns = TRACK_OWNERSHIP[track]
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
