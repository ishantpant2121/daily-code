"""Run with python -m backend_utils.manifest_cli."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
from .atomic_file import atomic_write
from .file_manifest import build_manifest
from .manifest_diff import compare_manifests

def _unique_entries(pairs):
    entries = {}
    for key, value in pairs:
        if key in entries:
            raise ValueError("duplicate manifest entry")
        entries[key] = value
    return entries

def main(argv=None) -> int:
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest="command",required=True)
    snapshot=commands.add_parser("snapshot")
    snapshot.add_argument("root",type=Path)
    snapshot.add_argument("--output",type=Path,required=True)
    diff=commands.add_parser("diff")
    diff.add_argument("before",type=Path)
    diff.add_argument("after",type=Path)
    verify=commands.add_parser("verify")
    verify.add_argument("root",type=Path)
    verify.add_argument("expected",type=Path)
    args=parser.parse_args(argv)
    try:
        if args.command=="snapshot":
            if args.output.resolve().is_relative_to(args.root.resolve()):
                raise ValueError("save snapshots outside the scanned directory")
            payload=json.dumps(build_manifest(args.root),indent=2,sort_keys=True)+"\n"
            atomic_write(args.output,payload.encode("utf-8"))
            return 0
        if args.command == "verify":
            if args.expected.resolve().is_relative_to(args.root.resolve()):
                raise ValueError("store expected manifest outside the scanned directory")
            before = json.loads(args.expected.read_text(encoding="utf-8"), object_pairs_hook=_unique_entries)
            after = build_manifest(args.root)
        else:
            before=json.loads(args.before.read_text(encoding="utf-8"), object_pairs_hook=_unique_entries)
            after=json.loads(args.after.read_text(encoding="utf-8"), object_pairs_hook=_unique_entries)
        if not isinstance(before,dict) or not isinstance(after,dict):
            raise ValueError("expected manifest objects")
        changes=compare_manifests(before,after)
        print(json.dumps(asdict(changes),sort_keys=True))
        return 1 if any(asdict(changes).values()) else 0
    except (OSError,ValueError) as exc:
        print(f"manifest: {exc}",file=sys.stderr)
        return 2

if __name__=="__main__":
    raise SystemExit(main())
