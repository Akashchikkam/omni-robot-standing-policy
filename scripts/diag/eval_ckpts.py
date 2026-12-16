"""Test a run's checkpoints on the 11 real robots WHILE it trains, and keep the best one (§5.73).

Watches runs/<name>/ckpt_*/ ; each new checkpoint gets check_robots.py (N starts x 10 s per robot, low CPU priority)
-> runs/<name>/ckpt_*/check.txt. When the run is done (runs/<name>/DONE) and every checkpoint is tested:
prints a table, picks the best checkpoint (most standing starts; a checkpoint where a robot that stood every time in
the starting policy now falls is only chosen if nothing better exists), copies it to runs/<name>_best (read-only).
    .venv/bin/python -u scripts/diag/eval_ckpts.py ppo_grid_v6 runs/ppo_grid_v5_backup [starts]
"""
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

name, base = sys.argv[1], sys.argv[2]
starts = int(sys.argv[3]) if len(sys.argv) > 3 else 5
run = Path("runs") / name
ROW = re.compile(r"^(\S+)\s+stood (\d+)/(\d+)")


def check(path, dest=None):
    out = subprocess.run(["nice", "-n", "10", ".venv/bin/python", "-u", "check_robots.py", str(path), f"--starts={starts}"],
                         capture_output=True, text=True).stdout
    lines = [l for l in out.splitlines() if ROW.match(l)]
    (Path(dest) if dest else Path(path) / "check.txt").write_text("\n".join(lines) + "\n")   # backups are read-only
    return {m.group(1): int(m.group(2)) for m in map(ROW.match, lines)}


SHOVE = re.compile(r"^(\S+)\s+shoves survived\s+(\d+)/(\d+)")
WITH_SHOVES = "--shoves" in sys.argv


def check_shoves(path):
    """§5.74: shove survivals per robot (scripts/diag/shove_check.py, 16 shoves each), scored with standing."""
    if (Path(path) / "shoves.txt").exists():
        txt = (Path(path) / "shoves.txt").read_text()
    else:
        txt = subprocess.run(["nice", "-n", "10", ".venv/bin/python", "-u", "scripts/diag/shove_check.py", str(path)],
                             capture_output=True, text=True).stdout
        txt = "\n".join(l for l in txt.splitlines() if SHOVE.match(l)) + "\n"
        try:
            (Path(path) / "shoves.txt").write_text(txt)
        except OSError:
            pass
    return {m.group(1): int(m.group(2)) for m in map(SHOVE.match, txt.splitlines()) if m}


def read(path):
    return {m.group(1): int(m.group(2)) for m in map(ROW.match, (Path(path) / "check.txt").read_text().splitlines()) if m}


print(f"testing the starting policy {base} ({starts} starts per robot) ...", flush=True)
ref_file = run / "start_check.txt"
while not run.exists():
    time.sleep(10)
if not ref_file.exists():
    ref = check(base, ref_file)
else:
    ref = {m.group(1): int(m.group(2)) for m in map(ROW.match, ref_file.read_text().splitlines()) if m}
print("start: " + "  ".join(f"{r} {v}/{starts}" for r, v in ref.items()), f"| total {sum(ref.values())}", flush=True)
results, shoves = {}, {}
while True:
    for ck in sorted(run.glob("ckpt_*")):
        if ck.name in results:
            continue
        if not (ck / "policy.pt").exists():
            continue
        results[ck.name] = read(ck) if (ck / "check.txt").exists() else check(ck)
        r = results[ck.name]
        shoves[ck.name] = check_shoves(ck) if WITH_SHOVES else {}
        lost = [b for b, v in ref.items() if v == starts and r.get(b, 0) < starts - 1]
        print(f"{ck.name}: " + "  ".join(f"{b} {v}" for b, v in r.items()) + f" | standing {sum(r.values())}"
              + (f" | shoves {sum(shoves[ck.name].values())}/{16 * len(shoves[ck.name])} ("
                 + " ".join(f"{b} {v}" for b, v in shoves[ck.name].items()) + ")" if WITH_SHOVES else "")
              + (f" | LOST: {', '.join(lost)}" if lost else ""), flush=True)
    if (run / "DONE").exists() and all(ck.name in results for ck in run.glob("ckpt_*") if (ck / "policy.pt").exists()):
        break
    time.sleep(30)
if not results:
    sys.exit("no checkpoints")
ok = {k: v for k, v in results.items() if not [b for b, x in ref.items() if x == starts and v.get(b, 0) < starts - 1]}
pool = ok or results
best = max(pool, key=lambda k: (sum(pool[k].values()) + sum(shoves.get(k, {}).values()), k))   # standing + shoves
dst = Path("runs") / f"{name}_best"
if dst.exists():
    shutil.rmtree(dst)
shutil.copytree(run / best, dst)
subprocess.run(["chmod", "-R", "a-w", str(dst)])
print(f"\nBEST: {best} - standing {sum(results[best].values())} / {starts * len(results[best])}, "
      f"shoves {sum(shoves.get(best, {}).values())} "
      f"(start {sum(ref.values())}){'' if ok else ' - every checkpoint lost a robot; best total kept'} -> {dst}", flush=True)
