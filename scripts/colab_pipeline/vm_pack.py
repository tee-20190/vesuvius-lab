"""Executed inside Colab kernel (colab exec -f): pack GPU pipeline outputs with SHA-256."""
import hashlib
import os
import subprocess

subprocess.run(
    "cd /content/jobp && tar -czf /content/jobp_out.tar.gz out job.log patches.json",
    shell=True,
    check=True,
)
h = hashlib.sha256()
with open("/content/jobp_out.tar.gz", "rb") as fh:
    for block in iter(lambda: fh.read(1 << 20), b""):
        h.update(block)
print("packed", os.path.getsize("/content/jobp_out.tar.gz"), "bytes; sha256", h.hexdigest())
