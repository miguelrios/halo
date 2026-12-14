#!/usr/bin/env python3
"""Run recipe/README.md on a rented Lambda 4 or 8 x H100 host through `docker compose`, as a grader would, then tear it down.

This is our verification runner, not part of the recipe. It exports a clean tree, rents one instance, follows the
README's setup and stage commands on it, writes one result file and terminates the instance.

    python3 recipe/verify/compose_lambda.py --dry-run          # the plan and cost estimate; no Lambda call
    python3 recipe/verify/compose_lambda.py --check            # one read-only call: 4 and 8 x H100 types, price, capacity
    python3 recipe/verify/compose_lambda.py --halo <Halo checkout at the inputs.json commit>   # the run

The API key is read from the LAMBDA_API_KEY environment variable and only ever placed in an HTTP header inside this
process. It is never printed, written to disk, passed in argv, or copied to the instance. A detached watchdog process
(same environment, so it reads the key the same way) terminates the instance at the hard deadline even if this process
is killed. The main process also terminates the instance in a `finally`, on SIGTERM, SIGHUP and SIGINT.

What gets copied to the instance: a Halo checkout at the pinned commit (`git archive`), this repository's committed
`halo_env/`, `worlds/`, `bridge/`, `modal_launch/` and `recipe/` (`git archive HEAD`, without `halo_env/results/`), and
the SFT rows (sha256 checked against inputs.json). The export is refused if any text file in it names a home directory.

The README stages run with short `--set` overrides (the README's own smoke form): SFT for --sft-steps steps, the
merge on that checkpoint (`--adapter`), env GRPO for --grpo-steps steps from the merge. Anything the run needs that
the README doesn't say is a README bug: the host prerequisites step records what it had to install.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

WORK = Path(__file__).resolve().parents[2]
INPUTS = json.loads((WORK / "recipe" / "qwen3.8-27b" / "inputs.json").read_text())
API = "https://cloud.lambda.com/api/v1"
KEY_VAR = "LAMBDA_API_KEY"
TYPE_PATTERN = re.compile(r"^gpu_(4|8)x_h100")  # 4x preferred; 8x runs the same README (GPUs 3+ idle)
FALLBACK_CENTS_PER_HOUR = 1876  # gpu_4x_h100_sxm5 as --check read it on 2026-12-02; a run reads the live price
OUR_DIRS = ["halo_env", "worlds", "bridge", "modal_launch", "recipe"]
EXCLUDE = ("halo_env/results/",)
MACHINE_PATH = re.compile(rb"/h[o]me/[a-z_][a-z0-9_-]*/|/Users/[A-Za-z]|~/halo[-]comp")  # [o]: the overlay scan
REMOTE_ROOT = "halo"  # under the instance user's home
SSH_USER = "ubuntu"

# Under `bash -s` the script is stdin: any command that reads stdin (`docker compose run` does) swallows the lines after
# it. Every such command here takes </dev/null.
PRELUDE = f"""set -uo pipefail
cd ~/{REMOTE_ROOT}
export PATH="$HOME/whv/bin:$PATH"
export HALO_SCRATCH="$HOME/scratch"
set -a; . recipe/qwen3.8-27b/compose.env; set +a
dc() {{ docker compose -f docker-compose.vllm.yml "$@"; }}
"""


def stages(sft_steps: int, grpo_steps: int) -> list[tuple[str, str, int]]:
    """(name, remote bash, timeout s). Everything after `prereq` is the README's text, with the smoke overrides."""
    sft_set = f"--set max_steps={sft_steps} --set save_strategy=steps --set save_steps={sft_steps} --set eval_strategy=no"
    return [
        ("prereq", """set -uo pipefail
nvidia-smi -L; nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1
df -h "$HOME" | tail -1
docker --version
python3 --version
installed=()
if ! docker compose version; then sudo apt-get update -qq && sudo apt-get install -y -qq docker-compose-plugin && installed+=(docker-compose-plugin); docker compose version; fi
if ! id -nG | grep -qw docker; then sudo usermod -aG docker "$USER" && installed+=("docker group for $USER"); fi
if ! command -v python3 >/dev/null || ! python3 -m venv --help >/dev/null 2>&1; then sudo apt-get install -y -qq python3-venv && installed+=(python3-venv); fi
sudo docker info 2>/dev/null | grep -i -E 'runtimes|default runtime' || true
echo "PREREQ_INSTALLED ${installed[*]:-none}"
""", 900),
        ("setup", f"""set -uo pipefail
cd ~/{REMOTE_ROOT}
if python3 -c 'import sys; sys.exit(sys.version_info < (3, 12))'; then
  python3 -m venv ~/whv && ~/whv/bin/pip install -q whitehalo==1.3.0 && export PATH="$HOME/whv/bin:$PATH"
else
  python3 -m venv ~/uvv && ~/uvv/bin/pip install -q uv==0.13.12 && ~/uvv/bin/uv tool install -q --python 3.12 whitehalo==1.3.0 \
    && export PATH="$HOME/.local/bin:$PATH"
fi && whitehalo setup --with-vllm
rc=$?
export HALO_SCRATCH="$HOME/scratch" && mkdir -p "$HALO_SCRATCH/tmp"
exit $rc
""", 3600),
        # recipe/prereq.py is the README's host check. On CUDA 802 only, this driver (not the recipe) starts
        # nvidia-fabricmanager and reruns the check, so the rest of the run can still be verified; the record says so.
        ("prereq_check", PRELUDE + """echo "DRIVER_FM_BEFORE $(systemctl is-active nvidia-fabricmanager 2>/dev/null || true)"
out=$(python3 recipe/prereq.py 2>&1); rc=$?
printf '%s\\n' "$out"
if [ $rc -ne 0 ] && printf '%s' "$out" | grep -q 'CUDA 802'; then
  echo "DRIVER_STEP sudo systemctl start nvidia-fabricmanager (our driver, not a recipe step)"
  sudo systemctl start nvidia-fabricmanager; sleep 5
  echo "DRIVER_FM_AFTER $(systemctl is-active nvidia-fabricmanager 2>/dev/null || true)"
  python3 recipe/prereq.py; rc=$?
fi
dc run --rm --no-deps -T training python3 -c "import sys; sys.path.insert(0, 'bridge')
from agentrun_bridge import _node
try:
    print('NODE_FOUND', _node.find_node(download=False))
except _node.NodeNotFound as e:
    print('NODE_DOWNLOAD_NEEDED', str(e)[:200])" </dev/null
exit $rc
""", 1800),
        ("data", PRELUDE + f"""rows={INPUTS['sft_rows']['path']}
[ -e "$rows" ] && echo "ROWS_PLAIN_BEFORE yes" || echo "ROWS_PLAIN_BEFORE no (the stage unpacks the shipped .gz)"
echo "ROWS_KEY_VARS_ON_HOST $(env | cut -d= -f1 | grep -c -i -E 'api_key|token' || true)"
dc run --rm --no-deps training python3 recipe/run_stage.py data </dev/null
rc=$?
echo "ROWS_SHA $(sha256sum "$rows" 2>/dev/null | cut -c1-64)"
exit $rc
""", 3600),
        ("sft", PRELUDE + f"dc run --rm --no-deps training python3 recipe/run_stage.py sft {sft_set} </dev/null\n", 3 * 3600),
        ("merge", PRELUDE + "dc run --rm --no-deps training python3 recipe/run_stage.py merge "
                            f"--adapter checkpoints/qwen3.8-27b/sft/checkpoint-{sft_steps} </dev/null\n", 3600),
        ("env_grpo", PRELUDE + f"""set -a; . recipe/qwen3.8-27b/compose.env; set +a
export VLLM_MODEL="$HALO_SCRATCH/qwen3.8-27b/merged"
export VLLM_EXTRA_ARGS="$VLLM_EXTRA_ARGS --served-model-name {INPUTS['model']}"
dc up -d --wait vllm-server
up=$?
rc=$up
if [ $up -eq 0 ]; then
  dc run --rm --no-deps training python3 recipe/run_stage.py env_grpo --set max_steps={grpo_steps} \
--set save_strategy=steps --set save_steps={grpo_steps} </dev/null
  rc=$?
fi
echo "SERVER_UP_RC $up"
dc logs --no-color vllm-server > "$HALO_SCRATCH/server.log" 2>&1
tail -c 4000 "$HALO_SCRATCH/server.log"
ls checkpoints/qwen3.8-27b/env-grpo/checkpoint-{grpo_steps} 2>/dev/null | sed 's/^/ENV_GRPO_CKPT /'
dc down
exit $rc
""", 3 * 3600),
    ]


# ---------------------------------------------------------------------------------------------------------- the API

def api(method: str, path: str, body: dict | None = None) -> dict:
    """One Lambda API call. The key goes into a header here and nowhere else."""
    key = os.environ.get(KEY_VAR)
    if not key:
        raise SystemExit(f"{KEY_VAR} is not set")
    req = urllib.request.Request(f"{API}{path}", method=method, data=json.dumps(body).encode() if body else None,
                                 headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json",
                                          "User-Agent": "halo-recipe-verify"})
    del key
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.loads(r.read() or b"{}")
        except urllib.error.HTTPError as e:
            text = e.read()[:2000].decode(errors="replace")
            if e.code == 429 or e.code >= 500:
                time.sleep(2 + 3 * attempt)
                continue
            raise RuntimeError(f"Lambda {method} {path}: HTTP {e.code}: {text}") from None
        except (urllib.error.URLError, TimeoutError) as e:
            time.sleep(2 + 3 * attempt)
            last = e
    raise RuntimeError(f"Lambda {method} {path}: no answer after 5 tries ({last!r})")


def h100_types() -> list[dict]:
    data = api("GET", "/instance-types")["data"]
    out = []
    for name, item in sorted(data.items(), key=lambda kv: (int(re.search(r"_(\d+)x_", kv[0]).group(1)), kv[0])):
        if TYPE_PATTERN.match(name):
            t = item["instance_type"]
            out.append({"name": name, "gpu": t.get("gpu_description"), "price_cents_per_hour": t["price_cents_per_hour"],
                        "specs": t.get("specs"),
                        "regions_with_capacity": [r["name"] for r in item.get("regions_with_capacity_available", [])]})
    return out


def terminate(instance_id: str) -> dict:
    return api("POST", "/instance-operations/terminate", {"instance_ids": [instance_id]})


WATCHDOG = r"""
import json, os, sys, time, urllib.request
iid, deadline = sys.argv[1], float(sys.argv[2])
while time.time() < deadline:
    time.sleep(min(30, max(1, deadline - time.time())))
for attempt in range(20):
    try:
        req = urllib.request.Request("API/instance-operations/terminate", method="POST",
            data=json.dumps({"instance_ids": [iid]}).encode(),
            headers={"Authorization": "Bearer " + os.environ["KEYVAR"], "Content-Type": "application/json",
                     "User-Agent": "halo-recipe-verify"})
        urllib.request.urlopen(req, timeout=60).read()
        print(f"watchdog: terminated {iid} at the deadline", flush=True)
        break
    except Exception as e:
        print(f"watchdog: terminate failed ({type(e).__name__}), retrying", flush=True)
        time.sleep(15)
""".replace("API", API).replace("KEYVAR", KEY_VAR)


# ------------------------------------------------------------------------------------------------------- the export

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_export(halo: Path, dest: Path, overlay: Path | None = None) -> dict:
    """The tree the instance gets, as a grader's checkout would hold it.

    With ``overlay`` (a directory `python -m halo_env.fork_tree` built, its manifest beside it), the tree is Halo at the
    pinned commit plus exactly the overlay's files: the submission fork. The SFT rows then come as the overlay ships
    them (gzipped), not copied in plain."""
    if overlay is not None:
        return build_overlay_export(halo, dest, overlay)
    commit = INPUTS["halo"]["commit"]
    head = subprocess.run(["git", "-C", str(halo), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    if not head.startswith(commit[:7]) and not commit.startswith(head[:7]):
        raise SystemExit(f"--halo is at {head[:10]}, inputs.json pins {commit[:10]}")
    dest.mkdir(parents=True)
    for repo, ref, paths in ((halo, commit, []), (WORK, "HEAD", OUR_DIRS)):
        tar = subprocess.run(["git", "-C", str(repo), "archive", ref, *paths], capture_output=True, check=True).stdout
        with tarfile.open(fileobj=io.BytesIO(tar)) as t:
            members = [m for m in t.getmembers() if not m.name.startswith(EXCLUDE)]
            t.extractall(dest, members=members, filter="data")
    rows = INPUTS["sft_rows"]
    src, out = WORK / rows["path"], dest / rows["path"]
    if sha256(src) != rows["sha256"]:
        raise SystemExit(f"{rows['path']} does not match inputs.json's sha256")
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, out)
    flagged, n, size = [], 0, 0
    for f in dest.rglob("*"):
        if f.is_file():
            n, size = n + 1, size + f.stat().st_size
            ours = f.relative_to(dest).parts[0] in OUR_DIRS  # Halo's own public tree is upstream's business
            if ours and f.stat().st_size < 50 << 20 and MACHINE_PATH.search(f.read_bytes()):
                flagged.append(str(f.relative_to(dest)))
    if flagged:
        raise SystemExit(f"export names a machine path in: {flagged[:10]}")
    work_head = subprocess.run(["git", "-C", str(WORK), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    return {"halo_commit": commit, "work_commit": work_head, "files": n, "bytes": size,
            "sft_rows_sha256": rows["sha256"], "excluded": list(EXCLUDE)}


def build_overlay_export(halo: Path, dest: Path, overlay: Path) -> dict:
    manifest = json.loads(overlay.with_name(overlay.name + ".manifest.json").read_text())
    commit = INPUTS["halo"]["commit"]
    if manifest["base_commit"] != commit:
        raise SystemExit(f"the overlay is on {manifest['base_commit'][:10]}, inputs.json pins {commit[:10]}")
    dest.mkdir(parents=True)
    tar = subprocess.run(["git", "-C", str(halo), "archive", commit], capture_output=True, check=True).stdout
    with tarfile.open(fileobj=io.BytesIO(tar)) as t:
        t.extractall(dest, filter="data")
    n = size = 0  # fork_tree's own scan is the gate for what the overlay may name
    for f in sorted(overlay.rglob("*")):
        if f.is_file():
            rel = f.relative_to(overlay)
            if (dest / rel).exists():
                raise SystemExit(f"the overlay's {rel} is already in Halo")
            (dest / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(f, dest / rel)
            n, size = n + 1, size + f.stat().st_size
    if n != manifest["files"]:
        raise SystemExit(f"the overlay has {n} files, its manifest says {manifest['files']}")
    rows = INPUTS["sft_rows"]
    if (dest / rows["path"]).exists() or not (dest / rows["packed"]).exists():
        raise SystemExit(f"the overlay should ship {rows['packed']} and not {rows['path']}")
    return {"halo_commit": commit, "work_commit": manifest["commit"], "overlay_files": n, "overlay_bytes": size,
            "sft_rows": f"shipped gzipped ({rows['packed']}); pinned {rows['sha256']}"}


# ----------------------------------------------------------------------------------------------------------- the run

class Stop(Exception):
    pass


def _on_signal(signum, frame):
    raise Stop(f"signal {signum}")


def ssh_base(key: Path, known: Path, ip: str) -> list[str]:
    return ["ssh", "-i", str(key), "-o", "IdentitiesOnly=yes", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15",
            "-o", "StrictHostKeyChecking=accept-new", "-o", f"UserKnownHostsFile={known}",
            "-o", "ServerAliveInterval=30", "-o", "ServerAliveCountMax=6", f"{SSH_USER}@{ip}"]


def scrub(text: str, ip: str) -> str:
    text = text.replace(ip, "<instance-ip>") if ip else text
    return re.sub(r"/h[o]me/[a-z_][a-z0-9_-]*", "~", text)


KEEP = re.compile(r"^(CHAIN_\w+|FOLD_DIAG|PREREQ_\w+|prereq: FAIL|DRIVER_\w+|NODE_\w+|ROWS_\w+|SERVER_UP_RC|ENV_GRPO_CKPT|"
                  r"\{\"run_stage\"|run_stage: FAIL)")


def run_remote(ssh: list[str], name: str, script: str, timeout: float, log_dir: Path, ip: str) -> dict:
    t = time.monotonic()
    log = log_dir / f"{name}.log"
    print(f"STAGE {name} start (timeout {int(timeout)} s)", flush=True)
    with log.open("w") as f:
        p = subprocess.Popen([*ssh, "bash", "-s"], stdin=subprocess.PIPE, stdout=f, stderr=subprocess.STDOUT,
                             start_new_session=True)
        try:
            p.communicate(script.encode(), timeout=max(60, timeout))
            rc: int | str = p.returncode
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            p.wait()
            rc = "timeout"
    text = log.read_text(errors="replace")
    kept = [scrub(l, ip)[:20000] for l in text.splitlines() if KEEP.match(l)]
    res = {"rc": rc, "wall_s": round(time.monotonic() - t, 1), "records": kept, "tail": scrub(text[-3000:], ip)}
    print(f"STAGE {name} rc={rc} wall={res['wall_s']}", flush=True)
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dry-run", action="store_true", help="print the plan and cost estimate; no Lambda call")
    ap.add_argument("--check", action="store_true", help="one read-only call: 4 and 8 x H100 types, price, capacity")
    ap.add_argument("--halo", type=Path, help="a Halo checkout at the inputs.json commit")
    ap.add_argument("--overlay", type=Path, help="ship the submission fork: Halo plus this fork_tree overlay directory")
    ap.add_argument("--region", default=None, help="default: the first region with capacity")
    ap.add_argument("--wait-capacity-min", type=float, default=0, help="poll for 4 or 8 x H100 capacity this long")
    ap.add_argument("--max-hours", type=float, default=3.0, help="hard cap from launch to terminate")
    ap.add_argument("--sft-steps", type=int, default=20)
    ap.add_argument("--grpo-steps", type=int, default=2)
    ap.add_argument("--out", type=Path, default=WORK / "results" / "recipe" / "compose__lambda.json")
    ap.add_argument("--log-dir", type=Path, default=None, help="full stage logs (local only; default a temp dir)")
    args = ap.parse_args(argv)
    plan = stages(args.sft_steps, args.grpo_steps)

    if args.check:
        print(json.dumps({"instance_types": h100_types()}, indent=1))
        return 0
    if args.dry_run:
        est = FALLBACK_CENTS_PER_HOUR / 100
        print(json.dumps({"api": API, "type_pattern": TYPE_PATTERN.pattern, "max_hours": args.max_hours,
                          "cost_cap_usd_at_list_price": round(est * args.max_hours, 2), "usd_per_hour_assumed": est,
                          "stages": [{"name": n, "timeout_s": s, "script": b} for n, b, s in plan]}, indent=1))
        if args.halo:
            with tempfile.TemporaryDirectory(prefix="compose-export-") as d:
                print(json.dumps({"export": build_export(args.halo, Path(d) / "tree", args.overlay)}, indent=1))
        return 0
    if not args.halo:
        ap.error("--halo is required for a run")
    if not os.environ.get(KEY_VAR):
        ap.error(f"{KEY_VAR} is not set")

    for s in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
        signal.signal(s, _on_signal)
    tmp = Path(tempfile.mkdtemp(prefix="compose-lambda-"))
    log_dir = args.log_dir or tmp / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    result: dict = {"what": "recipe/README.md through docker compose on a rented Lambda 4 or 8 x H100 host",
                    "sft_steps": args.sft_steps, "grpo_steps": args.grpo_steps, "max_hours": args.max_hours,
                    "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "stages": {}}
    instance_id = key_id = None
    watchdog = None
    ip = ""
    t0 = time.time()
    try:
        result["export"] = build_export(args.halo, tmp / "tree", args.overlay)
        until = time.time() + args.wait_capacity_min * 60
        while True:
            types = h100_types()
            pick = next(((t, r) for t in types for r in t["regions_with_capacity"]
                         if args.region in (None, r)), None)
            if pick or time.time() > until:
                break
            print("no 4 or 8 x H100 capacity yet; polling every 60 s", flush=True)
            time.sleep(60)
        if pick is None:
            raise RuntimeError(f"no 4 or 8 x H100 capacity{' in ' + args.region if args.region else ''}: "
                               f"{[(t['name'], t['regions_with_capacity']) for t in types]}")
        itype, region = pick
        result["instance_type"] = {k: itype[k] for k in ("name", "gpu", "price_cents_per_hour", "specs")}
        result["region"] = region
        sshkey = tmp / "id_ed25519"
        subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", "halo-recipe-verify", "-f", str(sshkey)],
                       check=True)
        kname = f"halo-recipe-verify-{int(time.time())}"
        key_id = api("POST", "/ssh-keys", {"name": kname, "public_key": (tmp / "id_ed25519.pub").read_text().strip()})["data"]["id"]
        t0 = time.time()
        launched = api("POST", "/instance-operations/launch",
                       {"region_name": region, "instance_type_name": itype["name"], "ssh_key_names": [kname],
                        "name": kname})
        instance_id = launched["data"]["instance_ids"][0]
        deadline = t0 + args.max_hours * 3600
        result["instance_id"] = instance_id
        print(f"INSTANCE {instance_id} launched ({itype['name']}, {region}); hard deadline "
              f"{time.strftime('%H:%M:%SZ', time.gmtime(deadline))}", flush=True)
        watchdog = subprocess.Popen([sys.executable, "-I", "-c", WATCHDOG, instance_id, str(deadline)],
                                    stdout=(tmp / "watchdog.log").open("w"), stderr=subprocess.STDOUT,
                                    stdin=subprocess.DEVNULL, start_new_session=True)
        result["watchdog_pid"] = watchdog.pid
        while True:
            inst = api("GET", f"/instances/{instance_id}")["data"]
            if inst["status"] == "active" and inst.get("ip"):
                ip = inst["ip"]
                break
            if inst["status"] in ("terminated", "terminating", "preempted", "unhealthy"):
                raise RuntimeError(f"instance went {inst['status']} before it was up")
            if time.time() > t0 + 1800:
                raise RuntimeError("instance not active after 30 min")
            time.sleep(10)
        result["active_after_s"] = round(time.time() - t0, 1)
        ssh = ssh_base(sshkey, tmp / "known_hosts", ip)
        for _ in range(60):
            if subprocess.run([*ssh, "true"], capture_output=True, timeout=60).returncode == 0:
                break
            time.sleep(10)
        else:
            raise RuntimeError("ssh never answered")
        result["ssh_after_s"] = round(time.time() - t0, 1)
        t = time.monotonic()
        pack = subprocess.Popen(["tar", "-C", str(tmp / "tree"), "-czf", "-", "."], stdout=subprocess.PIPE)
        up = subprocess.run([*ssh, f"mkdir -p ~/{REMOTE_ROOT} && tar -xzf - -C ~/{REMOTE_ROOT}"], stdin=pack.stdout,
                            capture_output=True, timeout=1800)
        pack.wait()
        if up.returncode != 0 or pack.returncode != 0:
            raise RuntimeError(f"copy failed: {scrub(up.stderr.decode(errors='replace')[-1000:], ip)}")
        result["copy_s"] = round(time.monotonic() - t, 1)
        for name, script, timeout in plan:
            left = deadline - time.time() - 600  # leave 10 min to collect and terminate
            if left < 120:
                result["stages"][name] = {"rc": "skipped", "why": "the hard deadline is too close"}
                break
            res = run_remote(ssh, name, script, min(timeout, left), log_dir, ip)
            result["stages"][name] = res
            if res["rc"] != 0:
                break
        result["ok"] = all(result["stages"].get(n, {}).get("rc") == 0 for n, _, _ in plan)
    except (Stop, Exception) as e:  # noqa: BLE001 - recorded, then the finally tears down
        result["error"] = scrub(f"{type(e).__name__}: {e}", ip)[:3000]
        result["ok"] = False
        print(f"ERROR {result['error']}", flush=True)
    finally:
        for s in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
            signal.signal(s, signal.SIG_IGN)
        if instance_id:
            for attempt in range(10):
                try:
                    terminate(instance_id)
                    result["terminated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                    print(f"INSTANCE {instance_id} terminate requested", flush=True)
                    break
                except Exception as e:  # noqa: BLE001
                    print(f"terminate failed ({type(e).__name__}: {e}); retrying", flush=True)
                    time.sleep(10)
            for _ in range(60):
                try:
                    status = api("GET", f"/instances/{instance_id}")["data"]["status"]
                except Exception:  # noqa: BLE001 - a terminated instance may 404
                    status = "gone"
                if status in ("terminated", "gone"):
                    result["final_status"] = status
                    print(f"INSTANCE {instance_id} {status}", flush=True)
                    break
                time.sleep(10)
            else:
                result["final_status"] = "NOT CONFIRMED TERMINATED: the watchdog stays armed"
                print(f"INSTANCE {instance_id} termination not confirmed; watchdog pid {watchdog and watchdog.pid} "
                      "left running", flush=True)
            if result.get("final_status") in ("terminated", "gone") and watchdog and watchdog.poll() is None:
                os.killpg(watchdog.pid, signal.SIGKILL)
            if "terminated_utc" in result:
                hours = (time.time() - t0) / 3600
                result["billed_hours_upper_bound"] = round(hours, 3)
                result["cost_usd_upper_bound"] = round(hours * result["instance_type"]["price_cents_per_hour"] / 100, 2)
        if key_id:
            try:
                api("DELETE", f"/ssh-keys/{key_id}")
            except Exception as e:  # noqa: BLE001
                print(f"ssh key delete failed: {e}", flush=True)
        result.pop("watchdog_pid", None)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=1) + "\n")
        print(f"RESULT {args.out} ok={result.get('ok')}", flush=True)
        if not args.log_dir:
            print(f"logs kept in {log_dir}", flush=True)
        shutil.rmtree(tmp / "tree", ignore_errors=True)
        for f in ("id_ed25519", "id_ed25519.pub"):
            (tmp / f).unlink(missing_ok=True)
    return 0 if result.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
