"""CPU-only preview of automatic MSR face routing for an existing video."""
import argparse
import json
from pathlib import Path

from scripts import ltx25_motion_desmear as full
from shared.utils.ltx25_msr_faces import scan_faces


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video",type=Path,required=True)
    group=parser.add_mutually_exclusive_group()
    group.add_argument("--settings",type=Path)
    group.add_argument("--prompt",default="")
    parser.add_argument("--no-skip",action="store_true")
    args=parser.parse_args()
    prompt=json.loads(args.settings.read_text()).get("prompt","") if args.settings else args.prompt
    info=full.probe(args.video,limit=121)
    if info["frames"]!=121 or info["width"]!=832 or info["height"] not in (448,480):
        parser.error("Only the qualified 121-frame, 832x448/480 source geometry is supported")
    print(json.dumps(scan_faces(full.decode(args.video,info),info["width"],info["height"],
                                prompt,allow_skip=not args.no_skip),indent=2))


if __name__=="__main__":
    main()
