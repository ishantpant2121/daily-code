"""Compare schema fingerprints for two CSV exports."""
import argparse

from csv_inspector import profile_csv, schema_fingerprint


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", help="previous CSV export")
    parser.add_argument("current", help="current CSV export")
    args = parser.parse_args()

    previous = schema_fingerprint(profile_csv(args.previous))
    current = schema_fingerprint(profile_csv(args.current))
    print(f"previous: {previous}")
    print(f"current:  {current}")
    if previous == current:
        print("schema unchanged")
        return 0
    print("schema changed")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
