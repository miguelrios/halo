"""The scrub that turns a private record into the copy under competition/evidence/, and its check.

Every file here is either a byte-exact copy of a private source or a scrubbed one, and SCRUB.json says which, with
the source (``<commit>:<path>`` in the private work repository, the git blob id alone when that path names one of our
agents, or "scratch" for a file that was never committed),
the source's sha256 and the shipped file's sha256. Rows marked ``mechanical`` are exactly ``scrub(source bytes)``
below; rows marked ``by hand`` list what was replaced and are checked by their two sha256 only.

    python3 scrub.py check --repo <private work checkout>   # every git-sourced row: copy == scrub(blob) or the blob
    python3 scrub.py apply <source file> <out file>         # the same scrub on a file you hold (a scratch row)
    python3 scrub.py shas                                   # every shipped file against SCRUB.json, no repo needed

What the scrub replaces: machine paths (scratch and home directories become ``<scratch>/<last part>``,
``<home>/<last part>``, ``<work checkout>`` or ``<panel reads>/``; a home pyenv interpreter becomes its bare name), Modal app ids (a JSON ``app_id`` line is dropped; elsewhere the id
becomes ``<modal app>``), the path of a test bank's manifest (held back; ``<test bank manifest>``), paths in our private notes folder (``<notes>/<last part>``), the training image's code directory and the Modal cache
volume's name (``/opt/<code>``, ``<cache volume>``), our coding agents' and people's names (``peer``, ``coordinator``, ``owner``; matched by the
sha256 of the lowercase word, so this file does not spell them), and a few phrases that described our internal
development eval as never seen in training (PHRASES, written with escapes so a text scan of this file does not match them).
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

# sha256(lowercase word)[:16] -> its replacement (case follows the original's first letter, or all caps).
WORDS = {
    "e3456bc1f4d270f4": "coordinator",
    "1b6405d1ef5a8161": "peer",
    "693b286515bd1dd0": "peer",
    "3608e4bd0e693177": "peer",
    "5ef68465886fa04d": "owner",
}
ALLOW_BEFORE = ("gemini-4-",)  # a public model name that contains one of the words

PHRASES = [  # (exact text, replacement), applied first
    ("4 un\x73een worlds", "4 eval worlds"),
    ("sum of un\x73een-seed passes", "sum of eval-seed passes"),
    ("held\x2dout clears", "eval-split clears"),
    ("no held\x2dout probabilities", "no eval-split probabilities"),
    ("The held\x2dout split is BA4's", "The eval split is BA4's"),
    ("screens on held\x2dout panels", "screens on eval panels"),
    ("I opened no s\x65ssion__, g\x6fld, s\x65aled, held" "out, fr\x65sh or r5\x5fwf path", "I opened no fence-named path"),
]

PANEL = re.compile("/" + r"home/[^/\s]+/hal" + r"o-comp/transfer-runs/")  # the round-2 panel reads' output root
SHM = re.compile("/dev" + r"/shm/[^\s\"'`),;]*")
HOME_WORK = re.compile("/" + r"home/" + "ubu" + r"ntu/hal" + r"o-comp/work")
HOME_PY = re.compile("(?:/" + r"home/" + "ubu" + r"ntu|~)/\.pyenv/versions/[0-9.]+/bin/(python[0-9.]*)")  # an interpreter path becomes its name
HOME = re.compile("/" + r"home/[^\s\"'`)]*")
APP = re.compile(r"\bap-[A-Za-z0-9]{10,}")
NOTES = re.compile(r"(?:[A-Za-z0-9_-]+-)?\bre" + r"search/[^\s\"'`),;]*")  # our notes folder (and a branch named after it)
OPT_CODE = re.compile("/opt/hal" + r"o-comp\b")  # the training image's code directory
CACHE_VOL = re.compile(r"\bhal" + r"o-comp-cache\b")  # the Modal cache volume's name
BANK = re.compile(r"results/r[45]bank/manifest\.json")  # a test bank's manifest, held back from the fork
APP_LINE = re.compile(r"^[ \t]*\"app_id\": \"ap-[A-Za-z0-9]+\",?\n", re.M)
WORD = re.compile(r"[A-Za-z]+")


def _last(m: re.Match, root: str) -> str:
    tail = m.group(0).rstrip("/").split("/")[-1]
    return f"{root}/{tail}"


def _word(m: re.Match) -> str:
    w = m.group(0)
    new = WORDS.get(hashlib.sha256(w.lower().encode()).hexdigest()[:16])
    if new is None or any(m.string[max(0, m.start() - len(a)):m.start()] == a for a in ALLOW_BEFORE):
        return w
    if w.isupper() and len(w) > 1:
        return new.upper()
    return new[0].upper() + new[1:] if w[0].isupper() and new != "owner" else new


def _drop_app_lines(text: str) -> str:
    out, pos = [], 0
    for m in APP_LINE.finditer(text):
        out.append(text[pos:m.start()])
        if not m.group(0).rstrip("\n").endswith(","):  # it was the last key: the line before loses its comma
            prev = "".join(out).rstrip("\n")
            if prev.endswith(","):
                out = [prev[:-1] + "\n"]
        pos = m.end()
    out.append(text[pos:])
    return "".join(out)


def scrub(data: bytes, *, json_file: bool) -> bytes:
    text = data.decode("utf-8")
    for a, b in PHRASES:
        text = text.replace(a, b)
    if json_file:
        text = _drop_app_lines(text)
    text = BANK.sub("<test bank manifest>", text)
    text = OPT_CODE.sub("/opt/<code>", text)
    text = CACHE_VOL.sub("<cache volume>", text)
    text = NOTES.sub(lambda m: _last(m, "<notes>"), text)
    text = APP.sub("<modal app>", text)
    text = PANEL.sub("<panel reads>/", text)
    text = HOME_WORK.sub("<work checkout>", text)
    text = HOME_PY.sub(lambda m: m.group(1), text)
    text = HOME.sub(lambda m: _last(m, "<home>"), text)
    text = SHM.sub(lambda m: _last(m, "<scratch>"), text)
    text = WORD.sub(_word, text)
    if json_file:
        json.loads(text)
    return text.encode("utf-8")


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def main(argv: list[str]) -> int:
    rows = json.loads((HERE / "SCRUB.json").read_text())["files"]
    if argv[:1] == ["apply"] and len(argv) == 3:
        Path(argv[2]).write_bytes(scrub(Path(argv[1]).read_bytes(), json_file=argv[1].endswith(".json")))
        return 0
    if argv[:1] == ["shas"]:
        bad = [r["file"] for r in rows if _sha((HERE / r["file"]).read_bytes()) != r["sha256"]]
        print(json.dumps({"files": len(rows), "differ": bad}))
        return 1 if bad else 0
    if argv[:1] == ["check"] and len(argv) == 3 and argv[1] == "--repo":
        bad, checked = [], 0
        for r in rows:
            if ":" not in r["source"] and not re.fullmatch(r"[0-9a-f]{40}", r["source"]):
                continue  # scratch: checked by its two sha256 only
            blob = subprocess.run(["git", "-C", argv[2], "show", r["source"]], capture_output=True, check=True).stdout
            want = (HERE / r["file"]).read_bytes()
            if _sha(blob) != r["source_sha256"]:
                bad.append((r["file"], "source sha256"))
            elif r["mode"] == "exact" and blob != want:
                bad.append((r["file"], "not byte-exact"))
            elif r["mode"] == "mechanical" and scrub(blob, json_file=r["file"].endswith(".json")) != want:
                bad.append((r["file"], "not scrub(source)"))
            checked += 1
        print(json.dumps({"checked": checked, "bad": bad}))
        return 1 if bad else 0
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
