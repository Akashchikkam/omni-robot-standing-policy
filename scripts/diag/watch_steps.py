"""§5.90 Watch a stepping run's log: one line every 250k steps, errors, and a warning when step counts fall.
    .venv/bin/python -u scripts/diag/watch_steps.py ppo_step_v5"""
import re
import subprocess
import sys
import time

run = sys.argv[1]
log, best, nxt, warned = f"logs/{run}.log", {}, 200_000, 0
script = "scripts/train_" + run.split("_", 1)[1] + ".sh"
time.sleep(8)
while True:
    try:
        lines = open(log, errors="ignore").read().split("\n")
    except OSError:
        lines = []
    if any("Traceback" in x or "Error" in x for x in lines):
        print("ERROR in training: " + " / ".join(x for x in lines[-4:])[:400]); break
    upd = [x for x in lines if x.startswith("[upd")]
    per = [x for x in lines if "per robot" in x]
    if upd and per:
        n = int(re.search(r"\| +([\d,]+) steps", upd[-1])[1].replace(",", ""))
        now = {r: (float(up), float(h), int(st) if st else None, sp, ok) for r, up, h, st, sp, ok in
               re.findall(r"([a-z0-9_]+) +([\d.]+)\|[\d.]+\|\d+%\|harness ([\d.]+)(?:\|steps (\d+)%)?(?:\|speed (-?\d+)%)?(?:\|no fall (\d+)%)?", per[-1])}
        low = []
        for r, (_, h, st, _, _) in now.items():
            if st is not None and n > 164_000:
                best[r] = max(best.get(r, 0), st)
                if st < best[r] - 30:
                    low.append(f"{r} {best[r]}->{st}%")
        if n >= nxt or (len(low) >= 3 and n > warned + 200_000):
            keep = re.search(r"keep [\d.]+", upd[-1])
            print(f"{'STEPS FALLING (' + ', '.join(low) + ') ' if len(low) >= 3 else ''}at {n} ({keep[0] if keep else ''}): "
                  + "; ".join(f"{r} up {u:.0f}s harness {h:.2f} steps {s}%" + (f" speed {sp}%" if sp else "") + (f" no fall {ok}%" if ok else "") for r, (u, h, s, sp, ok) in now.items()), flush=True)
            if len(low) >= 3:
                warned = n
            while nxt <= n:
                nxt = 250_000 * (n // 250_000 + 1)
    if subprocess.run(["pgrep", "-f", script], capture_output=True).returncode:
        print("script ended: " + next((x for x in reversed(lines) if x.strip()), "")[:200]); break
    time.sleep(5)
