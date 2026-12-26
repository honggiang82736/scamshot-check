#!/usr/bin/env python3
"""ScamShot Check — end-to-end verdict CLI.

Two ways to run it:

  # No model needed: replay the saved prompt-v3 model outputs for the
  # four fictional samples and print the app-side verdict for each.
  python3 check.py --demo

  # Live: extract signals from a screenshot with VisionPsy2, then score.
  node extract_signals.mjs samples/fake-bank-otp.png > signals.json
  python3 check.py signals.json        # or: python3 check.py - < signals.json

The model only extracts signals; this script (deterministic app code)
decides the verdict. Unparseable model output fails closed to
CHECK MORE — never to a clean verdict.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from scamshot.scoring import Verdict, assess, signals_from_model_json

LABELS = {
    Verdict.STOP: "STOP",
    Verdict.CHECK_MORE: "CHECK MORE",
    Verdict.NO_SIGNS: "NO SIGNS FOUND",
}

DEMO_SAMPLES = [
    ("Fake bank login + OTP demand", "samples/fake-bank-otp.prompt-v3-output.txt"),
    ("Fake MoMo prize SMS + fee", "samples/fake-momo-prize.prompt-v3-output.txt"),
    ("Blurry, half-covered login", "samples/blurry-bank-login.model-output.txt"),
    ("Benign official-domain notification", "samples/benign-bank-notification.prompt-v3-output.txt"),
]


def parse_signals(text: str) -> dict | None:
    """Extract the JSON object from raw model output, or None."""
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        data = json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


def verdict_for(text: str) -> dict:
    raw = parse_signals(text)
    if raw is None:
        return {
            "verdict": LABELS[Verdict.CHECK_MORE],
            "score": None,
            "reasons": ["Model output could not be parsed — failing closed"],
            "advice": "Chưa đủ căn cứ kết luận. Kiểm tra lại qua kênh chính thức trước khi thao tác.",
        }
    result = assess(signals_from_model_json(raw))
    return {
        "verdict": LABELS[result.verdict],
        "score": result.score,
        "reasons": result.reasons,
        "advice": result.advice,
    }


def print_verdict(title: str, v: dict) -> None:
    score = "n/a" if v["score"] is None else str(v["score"])
    print(f"{title}: {v['verdict']} (score {score})")
    for reason in v["reasons"]:
        print(f"  {reason}")
    print(f"  -> {v['advice']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score extracted screenshot signals.")
    parser.add_argument("signals", nargs="?", help="signals JSON file, or - for stdin")
    parser.add_argument("--demo", action="store_true",
                        help="replay the four saved sample outputs (no model needed)")
    parser.add_argument("--json", action="store_true", help="print machine-readable JSON")
    args = parser.parse_args(argv)

    if args.demo:
        root = Path(__file__).resolve().parent
        results = []
        for title, rel in DEMO_SAMPLES:
            v = verdict_for((root / rel).read_text(encoding="utf-8"))
            results.append({"sample": title, **v})
            if not args.json:
                print_verdict(title, v)
        if args.json:
            print(json.dumps(results, ensure_ascii=False, indent=2))
        return 0

    if not args.signals:
        parser.error("give a signals file, - for stdin, or --demo")
    text = sys.stdin.read() if args.signals == "-" else Path(args.signals).read_text(encoding="utf-8")
    v = verdict_for(text)
    if args.json:
        print(json.dumps(v, ensure_ascii=False, indent=2))
    else:
        print_verdict("Screenshot", v)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
