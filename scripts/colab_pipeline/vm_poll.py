"""Executed inside Colab kernel (colab exec -f): read-only progress of GPU pipeline."""
import json
import os
import pathlib
import subprocess

out = pathlib.Path("/content/jobp/out")
s = json.loads((out / "status.json").read_text()) if (out / "status.json").exists() else {"events": []}
n1 = len(list((out / "gate1").glob("*.json"))) if (out / "gate1").exists() else 0
n2 = len(list((out / "gate2").glob("*.json"))) if (out / "gate2").exists() else 0
res = json.loads((out / "results.json").read_text()) if (out / "results.json").exists() else {}
print("patches done:", len(res), "| gate1 windows:", n1, "| gate2 windows:", n2, "| DONE:", (out / "DONE").exists())
for e in s["events"][-10:]:
    print("  ", json.dumps(e)[:330])
if "error" in s:
    print("ERROR:", s["error"])
    print(s.get("traceback", "")[-3000:])
log = pathlib.Path("/content/jobp/job.log")
if log.exists():
    tail = log.read_text(errors="replace").splitlines()[-6:]
    print("job.log tail:")
    for line in tail:
        print("    ", line[:300])
alive = subprocess.run(
    "pgrep -f '[j]ob_pipeline.py' | head -3", check=False, shell=True, capture_output=True, text=True
).stdout.split()
print("job process alive:", bool(alive))
print(
    subprocess.run(
        "nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader",
        check=False,
        shell=True,
        capture_output=True,
        text=True,
    ).stdout.strip(),
    "| load",
    os.getloadavg(),
)
