"""Take just the three original messages from each verified row, in verifier order."""
import argparse
import hashlib
import json
from pathlib import Path

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("verified", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    with a.verified.open() as src, a.output.open("x") as out:
        for line in src:
            row = json.loads(line)
            if [m["role"] for m in row["messages"]] != ["system", "user", "assistant"]:
                raise ValueError("Expected a single writer turn")
            out.write(json.dumps({"messages": row["messages"]}, ensure_ascii=False, separators=(",", ":")) + "\n")
    print(hashlib.sha256(a.output.read_bytes()).hexdigest())
