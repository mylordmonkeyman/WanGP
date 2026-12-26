#!/usr/bin/env python3
"""Header-only comparison of a local Hunyuan 1.5 checkpoint and optional reference."""
import argparse
from collections import Counter
import json
import importlib.util
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
# Bypass the model package initializer: the audit needs neither Torch nor MMGP.
spec = importlib.util.spec_from_file_location("hunyuan_checkpoint_formats",
    Path(__file__).resolve().parents[1] / "models/hyvideo/checkpoint_formats.py")
fmt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fmt)
read_header, expand_metadata, validate_layout = fmt.read_header, fmt.expand_metadata, fmt.validate_layout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--native-fp16", action="store_true", help="Require dense FP16 candidate storage")
    parser.add_argument("--require-key-match", action="store_true")
    parser.add_argument("--json", action="store_true", help="JSON output (also the default)")
    args = parser.parse_args()
    if args.require_key_match and not args.reference:
        parser.error("--require-key-match requires --reference")
    candidate = read_header(args.candidate, native_fp16=args.native_fp16)
    expanded = expand_metadata(candidate)
    report = {"candidate": str(args.candidate), "storage_dtypes": dict(Counter(v["dtype"] for v in candidate.values())),
              "raw_keys": len(candidate), "expanded_keys": len(expanded)}
    if args.reference:
        reference = expand_metadata(read_header(args.reference))
        expected = {k: tuple(v["shape"]) for k, v in reference.items()}
        try:
            validated = validate_layout(expanded, expected, lambda v: v["shape"])
            report.update(keys_and_shapes_match=True, ignored_unused_meanflow_keys=sorted(set(expanded)-set(validated)))
        except ValueError as exc:
            report.update(keys_and_shapes_match=False, error=str(exc))
    print(json.dumps(report, indent=2))
    return int(args.require_key_match and not report.get("keys_and_shapes_match", False))


if __name__ == "__main__":
    sys.exit(main())
