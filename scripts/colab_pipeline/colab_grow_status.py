"""Executed inside Colab kernel (colab exec -f): read-only status of VC3D growth runner."""
import json
import os
import pathlib

root = pathlib.Path("/content/growth")
status_path = root / "status.json"
if not status_path.exists():
    print(
        "no status yet; runner.log:",
        (root / "runner.log").read_text()[-1500:] if (root / "runner.log").exists() else "none",
    )
else:
    s = json.loads(status_path.read_text())
    print("stage:", s["stage"])
    for event in s["events"][-12:]:
        print("  ", json.dumps(event)[:300])
    if "error" in s:
        print("ERROR:", s["error"])
        print(s.get("traceback", "")[-3000:])
logs = root / "out" / "logs"
if logs.exists():
    for log in sorted(logs.glob("*.log")):
        lines = log.read_text(errors="replace").splitlines()
        print(f"--- {log.name}: {len(lines)} lines")
        for line in lines[-3:]:
            print("    ", line[:220])
done = root / "DONE.json"
if done.exists():
    print("DONE:", done.read_text())
print("load:", os.getloadavg())
with open("/proc/meminfo") as meminfo:
    info = dict(line.split(":", 1) for line in meminfo)
print("MemAvailable:", info["MemAvailable"].strip())
