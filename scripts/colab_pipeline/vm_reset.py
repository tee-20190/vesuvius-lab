"""Executed inside Colab kernel (colab exec -f): move a packed/downloaded job aside for reuse."""
import pathlib
import subprocess
import time

jobp = pathlib.Path("/content/jobp")
alive = subprocess.run(
    "pgrep -f '[j]ob_pipeline.py' | head -1", check=False, shell=True, capture_output=True, text=True
).stdout.strip()
if alive:
    print("refused: a job is running (pid", alive + ")")
elif not pathlib.Path("/content/jobp_out.tar.gz").exists():
    print("refused: /content/jobp_out.tar.gz missing (pack and download first)")
elif jobp.exists():
    dest = pathlib.Path(f"/content/jobp_done_{int(time.time())}")
    jobp.rename(dest)
    pathlib.Path("/content/jobp_out.tar.gz").rename(dest.with_suffix(".out.tar.gz"))
    pathlib.Path("/content/jobp.tar.gz").unlink(missing_ok=True)
    print("moved to", dest)
else:
    print("nothing to reset")
