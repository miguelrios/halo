"""The submission overlay: the files our commit adds on top of Halo's base commit, built as a local directory.

    python -m halo_env.fork_tree --halo <Halo checkout> --out <new dir> [--commit HEAD]

The file set comes from one commit of this repo (``git ls-tree``), never from the working tree, filtered by the
committed path list ``configs/fork-paths.json``. The build refuses, and writes nothing, when:

- a path is a symlink or a submodule;
- a file is over 10 MB, or the overlay is 100 MB or more (the competition's repo limits; the overlay is pushed as one
  commit on the base, so its bytes are what history adds);
- a path exists in Halo at the base commit, unless the path list names it under ``replace`` with the sha256 of Halo's
  file there and a reason (a reviewed replacement, such as the filled competition templates); a ``replace`` entry
  whose file Halo lacks, whose Halo bytes differ, or that the overlay doesn't carry is refused too;
- Halo's ``.gitignore`` would drop a path and the path list doesn't name it under ``force_add``, by path or by a
  directory ending in ``/`` (the manifest carries that list: those files need ``git add -f``);
- a file names this machine (a home directory, a lane scratch directory, the host or its tailnet address), unless the
  path list exempts that exact token in that file, with a reason;
- GRADERPATH.md, or an eval_data file, is in the set;
- a file is held-out eval material: the gold file of a bank the eval card's bank table (``BANKS`` in
  ``cards/eval-q3b/evalspec.py`` at the commit, read as syntax, never run) has that the path list doesn't name under
  ``dev_banks``, a path under ``HELDOUT``, or a JSON file carrying such a bank's ``banks.<name>`` section, unless the path
  list names that file and rule under ``heldout_exempt`` with a reason. Every bank is held-out until ``dev_banks`` says
  otherwise, so a new bank is refused by default; an exemption or a dev bank that matches nothing is refused too.

The held-out ``eval_data`` is then generated into the tree by the tree's own code (``halo_env.eval_data``, which
refuses anything but held-out families), so the export doubles as a smoke test of the overlay. No git repository is
created and nothing is pushed: the manifest beside the tree says what a push would carry.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping

HALO_ENV = Path(__file__).resolve().parents[1]
ROOT = HALO_ENV.parent
PATHS = HALO_ENV / "configs" / "fork-paths.json"
MAX_FILE = 10_000_000
MAX_TOTAL = 100_000_000
NEVER = ("GRADERPATH.md",)
EVAL_DATA = re.compile(r"(^|/)eval_data[^/]*\.jsonl?$")
# The character classes keep these patterns from matching their own source. Besides absolute machine paths, a path
# under a home directory (a tilde, HOME or ${HOME} then a slash) is a hit: it names somebody's machine unless the path
# list exempts it for that file with a reason (a path on the grader's GPU box). So is this checkout's own directory as
# a relative path (what ``Path.home() / "<it>/..."`` writes); a container's ``/opt/<it>`` or a ``<it>-cache`` volume
# name is not. The lookbehinds keep a JavaScript ``/~/g`` and a path's inner segments from counting.
_END = rb"[^\s\"'`),;:\\<>]*"
SCAN = re.compile(rb"(?:/h[o]me/|/t[m]p/|/s[r]v/bulk)" + _END + rb"|(?<![\w/~])(?:~|\$H[O]ME|\$\{H[O]ME\})/[\w.-]" + _END
                  + rb"|(?<![\w/.-])hal[o]-comp/" + _END + rb"|[\w.-]*(?:ub[u]ntu|gr[e]ppy)[\w.-]*|100[.]101[.][\d.]*")  # fmt: skip
# Held-out eval material by path: the held-out gold scripts, the judge probe's held-out slice, and the eval items' hashes.
HELDOUT = ("worlds/gold_js_heldout/", "worlds/judge_rows/probe-items-heldout.jsonl", "worlds/tests/eval_items.sha256.json")
REGISTRY = "halo_env/cards/eval-q3b/evalspec.py"  # BANKS: bank name -> {"gold": path, ...}
# Tokens no exemption can cover: they name this machine, not a container or the grader's box.
HARD = re.compile(r"^/h[o]me/[^/]+|gr[e]ppy|^100[.]101[.]|^/t[m]p/(?:lane|ram)|^/s[r]v/bulk"
                  r"|^(?:~|\$H[O]ME|\$\{H[O]ME\})/hal[o]-comp|^hal[o]-comp/")  # fmt: skip


class ForkError(SystemExit):
    pass


def _git(repo: Path, *args: str, input: bytes | None = None) -> bytes:
    return subprocess.run(["git", "-C", str(repo), *args], input=input, capture_output=True, check=True).stdout


def tree(repo: Path, commit: str) -> list[dict[str, Any]]:
    """Every entry of ``commit``: mode, object, size and path."""
    out = []
    for rec in _git(repo, "ls-tree", "-r", "-l", "-z", commit).split(b"\0"):
        if rec:
            meta, path = rec.split(b"\t", 1)
            mode, kind, obj, size = meta.split()
            out.append({"path": path.decode(), "mode": mode.decode(), "type": kind.decode(), "object": obj.decode(),
                        "bytes": int(size) if size != b"-" else 0})  # fmt: skip
    return out


def _selected(path: str, paths: Mapping[str, Any]) -> bool:
    """Under an included path and not under an excluded one; a file named in ``include`` itself ships even inside an
    excluded directory (one data file out of ``halo_env/data/``)."""
    def under(prefixes):
        return any(path == p or (p.endswith("/") and path.startswith(p)) for p in prefixes)

    return path in paths["include"] or (under(paths["include"]) and not under(paths.get("exclude", [])))


def scan(path: str, data: bytes, exempt: Mapping[str, Mapping[str, str]]) -> list[str]:
    """Machine-path tokens in ``data`` that the path list doesn't exempt for this file."""
    allowed = exempt.get(path, {})
    hits = []
    for m in SCAN.finditer(data):
        token = m.group().decode("utf-8", "replace")
        if not any(token == a or token.startswith(a.rstrip("/") + "/") for a in allowed):
            hits.append(token)
    return sorted(set(hits))


def _exemptions(paths: Mapping[str, Any]) -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {}
    for e in paths.get("scrub_exempt", []):
        if HARD.search(e["token"]) or re.fullmatch(r"/(?:t[m]p|h[o]me|s[r]v)|~|\$H[O]ME|\$\{H[O]ME\}", e["token"].rstrip("/")):
            raise ForkError(f"fork-paths.json: {e['token']!r} names this machine and can't be exempted")
        if not e.get("reason"):
            raise ForkError(f"fork-paths.json: the exemption of {e['token']!r} in {e['path']} has no reason")
        out.setdefault(e["path"], {})[e["token"]] = e["reason"]
    # The path list names every token it exempts; those mentions are checked above, so they ship from it too.
    names = out.setdefault(PATHS.relative_to(ROOT).as_posix(), {})
    for e in paths.get("scrub_exempt", []):
        names.setdefault(e["token"], "the path list names the tokens it exempts")
    return out


def _replacements(paths: Mapping[str, Any]) -> dict[str, str]:
    """Halo files the overlay may write over: path to the sha256 of Halo's file that was reviewed."""
    out: dict[str, str] = {}
    for e in paths.get("replace", []):
        if not e.get("reason"):
            raise ForkError(f"fork-paths.json: the replacement of {e['path']} has no reason")
        if not re.fullmatch(r"[0-9a-f]{64}", e.get("base_sha256", "")):
            raise ForkError(f"fork-paths.json: the replacement of {e['path']} has no base_sha256 of Halo's file")
        out[e["path"]] = e["base_sha256"]
    return out


def provenance(repo: Path, entries: list[dict[str, Any]], paths: Mapping[str, Any]) -> list[str]:
    """Each copy listed under ``provenance`` ships as the blob at ``commit:source`` in this repo's history, byte for byte
    (the same git object). A fork checkout has none of those commits, so the build checks this, not the fork's tests."""
    objects = {e["path"]: e["object"] for e in entries}
    problems = []
    for e in paths.get("provenance", []):
        p, made = e["path"], f"{e['commit']}:{e['source']}"
        found = subprocess.run(["git", "-C", str(repo), "rev-parse", "--verify", "--quiet", made],
                               capture_output=True, text=True)  # fmt: skip
        if p not in objects:
            problems.append(f"{p}: listed under provenance, but the overlay doesn't carry it")
        elif found.returncode != 0:
            problems.append(f"{p}: provenance {made} is no file in this repo's history")
        elif found.stdout.strip() != objects[p]:
            problems.append(f"{p}: not the bytes of {made}, the commit the path list says made it")
    return problems


def bank_golds(repo: Path, commit: str) -> dict[str, str]:
    """The eval card's bank table at ``commit``, bank name -> gold path, read from the module's syntax (module-level
    string constants and the ``BANKS`` dict), never by running it. A commit without the card has no banks; a card
    whose table can't be read that way is refused, so the gate can't pass by not seeing it."""
    import ast

    got = subprocess.run(["git", "-C", str(repo), "show", f"{commit}:{REGISTRY}"], capture_output=True)
    if got.returncode:
        return {}
    consts: dict[str, Any] = {}
    table = None
    for node in ast.parse(got.stdout).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name, value = node.targets[0].id, node.value
            if isinstance(value, ast.Constant) and isinstance(value.value, str):
                consts[name] = value.value
            elif name == "BANKS":
                table = value

    def text(n: ast.AST) -> str:
        v = n.value if isinstance(n, ast.Constant) else consts.get(n.id) if isinstance(n, ast.Name) else None
        if not isinstance(v, str):
            raise ForkError(f"{REGISTRY} at {commit[:12]}: a BANKS name or gold is not a string constant")
        return v

    if not isinstance(table, ast.Dict):
        raise ForkError(f"{REGISTRY} at {commit[:12]}: no BANKS dict to read the banks from")
    out = {}
    for k, v in zip(table.keys, table.values):
        fields = dict(zip(map(text, v.keys), v.values)) if isinstance(v, ast.Dict) else {}
        if "gold" not in fields:
            raise ForkError(f"{REGISTRY} at {commit[:12]}: bank {text(k)} names no gold file")
        out[text(k)] = text(fields["gold"])
    return out


def _bank_sections(value: Any, held: set[str]) -> set[str]:
    """Held-out bank names under any ``banks`` mapping in a parsed JSON value, at any depth."""
    found: set[str] = set()
    if isinstance(value, dict):
        if isinstance(value.get("banks"), dict):
            found |= held & set(value["banks"])
        for v in value.values():
            found |= _bank_sections(v, held)
    elif isinstance(value, list):
        for v in value:
            found |= _bank_sections(v, held)
    return found


def heldout(repo: Path, commit: str, entries: list[dict[str, Any]], paths: Mapping[str, Any]) -> list[str]:
    """Held-out eval material in the overlay (see the module docstring), less what ``heldout_exempt`` names."""
    golds = bank_golds(repo, commit)
    dev = {e["bank"]: e for e in paths.get("dev_banks", [])}
    problems = [f"dev_banks: {b} has no reason" for b, e in dev.items() if not e.get("reason")]
    problems += [f"dev_banks: {b} is not a bank in {REGISTRY}" for b in dev if b not in golds]
    held = {b: g for b, g in golds.items() if b not in dev}
    exempt = {}
    for e in paths.get("heldout_exempt", []):
        if not (e.get("path") and e.get("rule") and e.get("reason")):
            problems.append(f"heldout_exempt: {e} needs a path, a rule and a reason")
        exempt[(e.get("path"), e.get("rule"))] = False
    hits: list[tuple[str, str, str]] = []
    for e in entries:
        p = e["path"]
        mine = [(p, "gold", f"the gold file of held-out bank {b}") for b, g in held.items() if p == g]
        mine += [(p, "path", "held-out eval material") for h in HELDOUT if p == h or (h.endswith("/") and p.startswith(h))]
        hits += mine
        if p.endswith(".json") and "data" in e and held and not mine:  # a file refused by path is never parsed
            try:
                value = json.loads(e["data"])
            except ValueError:
                continue
            if found := _bank_sections(value, set(held)):
                hits.append((p, "banks-section", f"carries the section of held-out bank {', '.join(sorted(found))}"))
    for p, rule, why in hits:
        if (p, rule) in exempt:
            exempt[(p, rule)] = True
        else:
            problems.append(f"{p}: {why} (rule {rule})")
    problems += [f"{p}: listed under heldout_exempt for rule {r}, but the overlay has no such hit" for (p, r), used in exempt.items() if not used]
    return problems


def plan(repo: Path, commit: str, halo: Path, base: str, paths: Mapping[str, Any], *, max_file: int = MAX_FILE,
         max_total: int = MAX_TOTAL) -> tuple[list[dict[str, Any]], list[str]]:  # fmt: skip
    """The overlay's entries and every reason to refuse it."""
    entries = [e for e in tree(repo, commit) if _selected(e["path"], paths)]
    exempt = _exemptions(paths)
    replace = _replacements(paths)
    base_entries = {e["path"]: e for e in tree(halo, base)}
    problems = []
    for e in entries:
        p = e["path"]
        if e["mode"] == "120000" or e["type"] == "commit":
            problems.append(f"{p}: {'symlink' if e['mode'] == '120000' else 'submodule'}")
        if Path(p).name in NEVER:
            problems.append(f"{p}: internal, never published")
        if EVAL_DATA.search(p):
            problems.append(f"{p}: eval_data is generated by the build, not taken from the commit")
        if e["bytes"] > max_file:
            problems.append(f"{p}: {e['bytes']:,} bytes, over the {max_file:,} per-file limit")
        if p in base_entries and p not in replace:
            problems.append(f"{p}: exists in Halo at {base[:12]}")
    shipped = {e["path"] for e in entries}
    for p, sha in replace.items():
        if p not in base_entries:
            problems.append(f"{p}: listed under replace, but Halo has no such file at {base[:12]}")
        elif p not in shipped:
            problems.append(f"{p}: listed under replace, but the overlay doesn't carry it")
        elif (got := hashlib.sha256(_contents(halo, [base_entries[p]])[0]).hexdigest()) != sha:
            problems.append(f"{p}: Halo's file at {base[:12]} is sha256 {got[:12]}, not the reviewed {sha[:12]}")
    problems += provenance(repo, entries, paths)
    total = sum(e["bytes"] for e in entries)
    if total >= max_total:
        problems.append(f"overlay is {total:,} bytes, not under {max_total:,}")
    names = "\n".join(e["path"] for e in entries).encode()
    ignored = subprocess.run(["git", "-C", str(halo), "check-ignore", "--no-index", "--stdin"], input=names, capture_output=True).stdout
    forced = paths.get("force_add", [])  # a path, or a directory ending in /
    problems += [f"{p}: Halo's .gitignore drops it (list it under force_add if it ships)" for p in ignored.decode().split()
                 if not any(p == f or (f.endswith("/") and p.startswith(f)) for f in forced)]  # fmt: skip
    blobs = [e for e in entries if e["type"] == "blob" and e["mode"] != "120000"]
    for e, data in zip(blobs, _contents(repo, blobs)):
        e["data"], e["sha256"] = data, hashlib.sha256(data).hexdigest()
        if e["path"].endswith(".gz"):  # scan what it unpacks to; the compressed bytes say nothing
            try:
                data = gzip.decompress(data)
            except (OSError, EOFError) as exc:
                problems.append(f"{e['path']}: not a gzip file the scan can read ({exc})")
                continue
        if hits := scan(e["path"], data, exempt):
            problems.append(f"{e['path']}: names this machine: {', '.join(hits[:5])}")
    problems += heldout(repo, commit, entries, paths)
    return entries, problems


def _contents(repo: Path, blobs: list[dict[str, Any]]) -> list[bytes]:
    raw = _git(repo, "cat-file", "--batch", input="".join(e["object"] + "\n" for e in blobs).encode())
    out, i = [], 0
    for _ in blobs:
        nl = raw.index(b"\n", i)
        size = int(raw[i:nl].split()[2])
        out.append(raw[nl + 1 : nl + 1 + size])
        i = nl + 2 + size
    return out


def build(repo: Path, commit: str, halo: Path, base: str, out: Path, paths: Mapping[str, Any], *, export: bool = True,
          **limits: int) -> dict[str, Any]:  # fmt: skip
    """Write the overlay into ``out`` (which must not exist yet) and return its manifest."""
    if out.exists():
        raise ForkError(f"{out} exists; the build writes a new directory")
    commit = _git(repo, "rev-parse", "--verify", f"{commit}^{{commit}}").decode().strip()
    base = _git(halo, "rev-parse", "--verify", f"{base}^{{commit}}").decode().strip()
    entries, problems = plan(repo, commit, halo, base, paths, **limits)
    if problems:
        raise ForkError("the overlay is refused:\n" + "\n".join(f"- {p}" for p in problems))
    for e in entries:
        dest = out / e["path"]
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(e.pop("data"))
        if e["mode"] == "100755":
            dest.chmod(0o755)
    generated = _export_eval_data(out, paths) if export else []
    files = [{"path": e["path"], "bytes": e["bytes"], "sha256": e["sha256"]} for e in entries] + generated
    extra = sorted({str(f.relative_to(out)) for f in out.rglob("*") if not f.is_dir()} - {f["path"] for f in files})
    if extra:
        raise ForkError(f"the tree holds files outside the overlay: {', '.join(extra[:10])}")
    return {"base_commit": base, "commit": commit, "files": len(files), "bytes": sum(f["bytes"] for f in files),
            "limits": {"file": limits.get("max_file", MAX_FILE), "total": limits.get("max_total", MAX_TOTAL)},
            "scrub_exempt": paths.get("scrub_exempt", []), "replace": paths.get("replace", []),
            "force_add": sorted(paths.get("force_add", [])),
            "pending_lead": paths.get("pending_lead", []),
            "dev_banks": paths.get("dev_banks", []), "heldout_exempt": paths.get("heldout_exempt", []),
            "push": "one commit on base_commit holding exactly these files; its history is these bytes",
            "listing": files}  # fmt: skip


def _export_eval_data(out: Path, paths: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Run the tree's own eval_data export into the tree, from outside any checkout."""
    target = out / paths["eval_data"]
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "HALO_ROOT")}
    env["PYTHONPATH"] = os.pathsep.join(str(out / d) for d in ("halo_env", "worlds", "bridge"))
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    run = subprocess.run([sys.executable, "-m", "halo_env.eval_data", "--out", str(target)], cwd=str(out.parent), env=env,
                         capture_output=True, text=True)  # fmt: skip
    if run.returncode:
        raise ForkError(f"eval_data export from the tree failed ({run.returncode}):\n{run.stderr[-2000:]}")
    files = []
    for f in sorted(target.iterdir()):
        data = f.read_bytes()
        if hits := scan(str(f.relative_to(out)), data, {}):
            raise ForkError(f"{f.name}: names this machine: {', '.join(hits[:5])}")
        files.append({"path": str(f.relative_to(out)), "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()})
    return files


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--halo", required=True, help="a Halo checkout holding the base commit (read only)")
    p.add_argument("--base", default="HEAD", help="Halo's base commit (default: the checkout's HEAD)")
    p.add_argument("--commit", default="HEAD", help="this repo's commit to take the files from")
    p.add_argument("--out", required=True, help="a new directory for the overlay")
    p.add_argument("--manifest", help="default: <out>.manifest.json, beside the tree")
    a = p.parse_args(argv)
    out = Path(a.out).resolve()
    paths = json.loads(PATHS.read_text())
    manifest = build(ROOT, a.commit, Path(a.halo), a.base, out, paths)
    Path(a.manifest or f"{out}.manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(json.dumps({k: manifest[k] for k in ("base_commit", "commit", "files", "bytes")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
