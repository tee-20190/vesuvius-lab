"""Executed inside Colab kernel (colab exec -f): unpack /content/jobp.tar.gz and start job_pipeline.py."""
import hashlib
import os
import pathlib
import subprocess

tar = pathlib.Path("/content/jobp.tar.gz")
print("jobp.tar.gz sha256", hashlib.sha256(tar.read_bytes()).hexdigest() if tar.exists() else "MISSING")
if pathlib.Path("/content/jobp/job.log").exists():
    print("already started")
else:
    subprocess.run("tar -xzf /content/jobp.tar.gz -C /content", check=True, shell=True)
    dep = subprocess.run(
        'python -c "import torch, zarr, s3fs, tifffile, PIL; print(torch.__version__, torch.cuda.is_available())"',
        check=False,
        shell=True,
        capture_output=True,
        text=True,
    )
    if dep.returncode != 0:
        subprocess.run(
            "pip install -q 'zarr>=2.18,<3' s3fs fsspec tifffile",
            check=True,
            shell=True,
        )
    print(
        subprocess.run(
            'ls /content/jobp && python -c "import torch, zarr, s3fs, tifffile, PIL; '
            'print(torch.__version__, torch.cuda.is_available())"',
            check=False,
            shell=True,
            capture_output=True,
            text=True,
        )
    )
    env = dict(os.environ, PYTHONPATH="/content/jobp/repo_src")
    subprocess.Popen(
        "cd /content/jobp && nohup python job_pipeline.py > /content/jobp/job.log 2>&1 &",
        shell=True,
        env=env,
    )
    print("started")
