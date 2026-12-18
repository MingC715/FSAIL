"""Verify robotics sources, tokenizer assets and benchmark scenes against the runtime manifest."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
UPSTREAM_EQUIVALENTS={
    "RLBench/rlbench/backend/task.py":"d4fc4afea87068922e05cb2bc68ab4fc8859e473",
    "YARR/yarr/replay_buffer/uniform_replay_buffer_sequence.py":"e102e28117a8c222ace6636c566ccce7b4228e63"
}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("libs",type=Path,help="Path to samE/libs in the pinned upstream checkout")
    args=p.parse_args()
    expected=json.loads((ROOT/"third_party/runtime_files.json").read_text())
    equivalent=[]
    for rel,record in expected.items():
        data=(args.libs/rel).read_bytes()
        if hashlib.sha256(data).hexdigest()==record["sha256"]: continue
        git_id=hashlib.sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest()
        if git_id!=UPSTREAM_EQUIVALENTS.get(rel):
            raise SystemExit(f"Unexpected runtime source or scene: {rel}")
        equivalent.append(rel)
    print(f"Verified {len(expected)} runtime files ({len(equivalent)} pinned upstream variants).")

if __name__=="__main__":
    main()
