"""Executed inside Colab kernel (colab exec -f): start colab_grow_runner.py detached."""
import pathlib
import shutil
import subprocess

root = pathlib.Path("/content/growth")
root.mkdir(parents=True, exist_ok=True)
for name in ("colab_grow_runner.py", "protocol.json"):
    src = pathlib.Path("/content") / name
    if src.exists():
        shutil.move(str(src), str(root / name))
missing = [n for n in ("colab_grow_runner.py", "protocol.json") if not (root / n).exists()]
if missing:
    print("missing:", missing)
elif (root / "status.json").exists() or (root / "runner.log").exists():
    print(
        "already launched; status:",
        (root / "status.json").read_text()[:800] if (root / "status.json").exists() else "none",
    )
else:
    with (root / "runner.log").open("w", encoding="utf-8") as log:
        proc = subprocess.Popen(
            ["python3", str(root / "colab_grow_runner.py")],
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            cwd=str(root),
        )
    print("launched runner pid", proc.pid)
