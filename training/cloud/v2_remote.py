"""Transport for one dedicated, already running H200. Only named artifacts cross SSH."""
import json
import os
import secrets
import shlex
import subprocess
import time
from pathlib import Path

from v2_data import file_sha256 as sha

ROOT = Path(__file__).resolve().parents[2]
CLOUD = ROOT / "training/cloud"
WORKER = ["external/OpenTSLM/.venv/bin/python", "training/cloud/v2_worker.py"]
ENV = ('export PATH="$HOME/.local/bin:$PATH" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 '
       'CUDA_MPS_PIPE_DIRECTORY="$PWD/mps/pipe" CUDA_MPS_LOG_DIRECTORY="$PWD/mps/log"; ')


def payload():
    files = ["training/" + f for f in ("setup.sh", "add_stage.py", "HAIAttackQADataset.py", "launch.py")]
    files.extend(str(p.relative_to(ROOT)) for p in sorted(CLOUD.glob("v2_*.py"))
                 if p.stem.startswith(("v2_worker", "v2_model")))
    return {name: sha(ROOT / name) for name in files}


class Remote:
    def __init__(self, host, key, results, deadline, watcher):
        self.ssh = ["ssh", "-T", "-oBatchMode=yes", "-oIdentitiesOnly=yes", "-oStrictHostKeyChecking=yes",
                    "-oForwardAgent=no", "-oConnectTimeout=20", "-oServerAliveInterval=20",
                    "-oServerAliveCountMax=3", "-i", str(key), host]
        self.root = "night-shift-" + secrets.token_hex(10)
        self.results, self.deadline, self.watcher = results, deadline, watcher
        (results / "remote-dir").write_text(self.root)

    def call(self, command, *, src=None, dest=None, initial=False, binary=False):
        left = self.deadline - time.time()
        if left <= 0 or self.watcher.poll() is not None:
            raise RuntimeError("stop deadline or inactive watchdog")
        prefix = "set -eu; umask 077; "
        if not initial:
            prefix += "cd " + self.root + "; " + ENV
        proc = subprocess.run([*self.ssh, prefix + command], check=True, timeout=left,
                              stdin=src if src is not None else subprocess.DEVNULL,
                              stdout=dest if dest is not None else subprocess.PIPE,
                              stderr=subprocess.STDOUT if dest is not None and not binary else None)
        return proc.stdout

    def put(self, path, dest, digest):
        with path.open("rb") as src:
            self.call(f"mkdir -p {os.path.dirname(dest)}; cat > {dest}; "
                      f"echo '{digest}  {dest}' | sha256sum --check --status", src=src)

    def checksum(self, name):
        return self.call("sha256sum " + name).decode().split()[0]

    def get(self, name, dest, digest=None):
        dest.parent.mkdir(exist_ok=True, parents=True)
        expected = digest or self.checksum(name)
        tmp = dest.with_suffix(dest.suffix + ".partial")
        with tmp.open("xb") as out:
            self.call("cat " + name, dest=out, binary=True)
        if sha(tmp) != expected:
            raise ValueError(f"download mismatch {name}")
        tmp.rename(dest)

    def setup(self, files):
        self.call("mkdir " + self.root, initial=True)
        for name, digest in files.items():
            self.put(ROOT / name, name, digest)
        info = self.call("nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader,nounits")
        name, total, used = info.decode().strip().split(",")
        if "H200" not in name or int(total) < 130000 or int(used) > 1024:
            raise ValueError("expected one idle H200")
        with (self.results / "setup.log").open("xb") as log:
            self.call("if ! command -v uv; then python3 -m pip install --target .tools uv==0.13.14; "
                      'export PATH="$PWD/.tools/bin:$PATH"; fi; '
                      "mkdir -p mps/pipe mps/log; nvidia-cuda-mps-control -d; "
                      "HAI_V2_SETUP=1 bash training/setup.sh; "
                      "external/OpenTSLM/.venv/bin/python -c 'import torch; assert torch.cuda.is_bf16_supported()'", dest=log)

    def resources(self):
        raw = self.call("nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits; "
                        "df -Pk . | tail -1")
        memory, disk = raw.decode().splitlines()
        total, used = map(int, memory.split(","))
        return total, used, int(disk.split()[3]) / 1024 ** 2

    def fit(self, split, view, seed, pilot=False, slot=""):
        name = f"{split}-{view}-{seed}{slot}"
        folder = self.results / "fits" / name
        folder.mkdir(parents=True)
        command = [*WORKER, "fit", "--data", "data/fit/" + split, "--work", "jobs/" + name,
                   "--seed", str(seed), "--view", view]
        if pilot:
            command.append("--pilot")
        before = time.monotonic()
        with (folder / "fit.log").open("xb") as log:
            self.call(shlex.join([*command, "--device", "cuda"]), dest=log)
        fit_seconds = time.monotonic() - before
        self.get(f"jobs/{name}/fit.json", folder / "fit.json")
        self.get(f"jobs/{name}/health.jsonl", folder / "health.jsonl")
        meta = json.loads((folder / "fit.json").read_text())
        expected = (seed, view, 1 if pilot else 4, pilot)
        if (meta["seed"], meta["view"], meta["epochs"], meta["pilot"]) != expected:
            raise ValueError(f"incomplete or wrong fit {name}")
        if meta["steps"] != meta["epochs"] * meta["data"]["train_rows"] or meta["device"] != "cuda":
            raise ValueError(f"wrong training steps or device in {name}")
        before = time.monotonic()
        if split == "final" or (pilot and slot.endswith("-0")):
            self.get(f"jobs/{name}/model.pt", folder / "model.pt", meta["model_sha256"])
            if split == "final":
                self.get(f"jobs/{name}/monitor_scores.jsonl", folder / "monitor_scores.jsonl")
        else:
            remote_sha = self.checksum(f"jobs/{name}/model.pt")
            if remote_sha != meta["model_sha256"]:
                raise ValueError("remote checkpoint changed")
        return dict(meta, wall=fit_seconds, transfer=time.monotonic() - before)

    def discard_pilots(self, width):
        # The unique private campaign folder contains only these just-created pilot files.
        paths = [f"jobs/pilot-main-0-{width}-{i}/model.pt" for i in range(width)]
        self.call(shlex.join(["rm", "--", *paths]))

    def score(self, split, view, seed, slot=""):
        fit = "final" if split in ("validation", "test") else split
        model = f"{fit}-{view}-{seed}{slot}"
        file = f"{view}-{seed}{slot}.jsonl"
        remote = f"jobs/{model}/{split}.jsonl"
        dest = self.results / "scores" / split / file
        args = [*WORKER, "score", "--data", f"data/fit/{fit}", "--work", f"jobs/{model}",
                "--inputs", f"data/inputs/{split}.jsonl", "--output", remote]
        expected = json.loads((self.results / "fits" / model / "fit.json").read_text())["model_sha256"]
        if self.checksum(f"jobs/{model}/model.pt") != expected:
            raise ValueError(f"changed model {model}")
        before = time.monotonic()
        with (self.results / "fits" / model / f"{split}.log").open("xb") as log:
            self.call(shlex.join([*args, "--device", "cuda"]), dest=log)
        self.get(remote, dest)
        return time.monotonic() - before
