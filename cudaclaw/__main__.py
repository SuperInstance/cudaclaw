"""Command line: ``cudaclaw match`` and ``cudaclaw demo``."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from cudaclaw import CudaClaw


def demo() -> None:
    cc = CudaClaw()
    print(f"CUDA available: {cc.has_cuda}")
    phrases = ["The fleet sails at dawn", "Ships depart in the morning", "Crabs scuttle on the beach", "The fleet returns at dusk"]
    print("\n=== Similarity Search: 'when does the fleet sail' ===")
    for r in cc.batch_similarity("when does the fleet sail", phrases):
        print(f"  {r['similarity']:.3f} | {r['candidate']}")
    print("\n=== Device Info ===")
    print(cc.get_device_info())


def main() -> None:
    p = argparse.ArgumentParser(prog="cudaclaw", description="Text matching for agents. Runs on the CPU.")
    sub = p.add_subparsers(dest="cmd")
    sub.add_parser("demo", help="rank a few phrases (the default)")
    m = sub.add_parser("match", help="find the one candidate a query means; exits with 5 if there is none")
    m.add_argument("query")
    m.add_argument("--candidates", required=True, metavar="FILE", help="one per line, or - for standard input")
    m.add_argument("--threshold", type=float, default=0.6, help="lowest similarity that counts (default 0.6)")
    m.add_argument("--margin", type=float, default=0.1, help="how far ahead of the runner-up it must be (default 0.1)")
    m.add_argument("--json", action="store_true")
    a = p.parse_args()
    if a.cmd != "match":
        return demo()
    try:
        text = sys.stdin.read() if a.candidates == "-" else Path(a.candidates).read_text(encoding="utf-8")
    except OSError as e:
        sys.exit(f"cudaclaw: {e}")
    found = CudaClaw().match(a.query, [line.strip() for line in text.splitlines() if line.strip()], a.threshold, a.margin)
    if a.json:
        print(json.dumps({"matched": found is not None, **(asdict(found) if found else {})}))
    else:
        print(found.candidate if found else "No clear match")
    if not found:
        sys.exit(5)


if __name__ == "__main__":
    main()
