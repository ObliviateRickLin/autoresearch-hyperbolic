import argparse
import os
import posixpath
import re
import shlex
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path


SUMMARY_KEYS = (
    "val_bpb",
    "training_seconds",
    "total_seconds",
    "peak_vram_mb",
    "mfu_percent",
    "total_tokens_M",
    "num_steps",
    "num_params_M",
    "depth",
)

EXCLUDE_NAMES = {
    ".git",
    ".remote",
    ".venv",
    "__pycache__",
    "queue",
    "remote_wheels",
    "remote_runs",
    "results",
    "run.log",
}


def require_env(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise SystemExit(f"Missing required environment variable: {name}")
    return value


def split_ssh_opts(raw: str | None) -> list[str]:
    return shlex.split(raw) if raw else []


def run(cmd: list[str], check: bool = True, capture_output: bool = False) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, check=check, text=True, capture_output=capture_output)


def ssh(host: str, ssh_opts: list[str], remote_command: str, capture_output: bool = False, check: bool = True):
    return run(["ssh", *ssh_opts, host, remote_command], check=check, capture_output=capture_output)


def scp(src: str, dst: str, ssh_opts: list[str]) -> None:
    run(["scp", "-O", "-o", "Compression=no", *ssh_opts, src, dst], check=True, capture_output=False)


def query_remote_gpus(host: str, ssh_opts: list[str]) -> list[dict[str, int]]:
    command = (
        "nvidia-smi --query-gpu=index,memory.used,utilization.gpu "
        "--format=csv,noheader,nounits"
    )
    result = ssh(host, ssh_opts, command, capture_output=True)
    gpus = []
    for line in result.stdout.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) != 3:
            continue
        gpus.append(
            {
                "index": int(parts[0]),
                "memory_used_mb": int(parts[1]),
                "util_percent": int(parts[2]),
            }
        )
    return gpus


def parse_visible_devices(raw: str) -> list[int]:
    return [int(part.strip()) for part in raw.split(",") if part.strip()]


def choose_free_gpus(
    gpus: list[dict[str, int]],
    nproc_per_node: int,
    max_gpu_memory_used_mb: int,
    max_gpu_util: int,
) -> list[int]:
    free = [
        gpu["index"]
        for gpu in gpus
        if gpu["memory_used_mb"] <= max_gpu_memory_used_mb and gpu["util_percent"] <= max_gpu_util
    ]
    return free[:nproc_per_node]


def wait_for_gpu_selection(
    host: str,
    ssh_opts: list[str],
    requested_devices: list[int] | None,
    nproc_per_node: int,
    poll_seconds: float,
    max_wait_seconds: float,
    max_gpu_memory_used_mb: int,
    max_gpu_util: int,
) -> list[int]:
    start = time.time()
    while True:
        gpus = query_remote_gpus(host, ssh_opts)
        if requested_devices is not None:
            selected = [
                gpu["index"]
                for gpu in gpus
                if gpu["index"] in requested_devices
                and gpu["memory_used_mb"] <= max_gpu_memory_used_mb
                and gpu["util_percent"] <= max_gpu_util
            ]
            chosen = selected[:nproc_per_node]
            enough = len(chosen) >= nproc_per_node
        else:
            chosen = choose_free_gpus(gpus, nproc_per_node, max_gpu_memory_used_mb, max_gpu_util)
            enough = len(chosen) >= nproc_per_node

        gpu_state = ", ".join(
            f"{gpu['index']}:mem={gpu['memory_used_mb']}MB util={gpu['util_percent']}%"
            for gpu in gpus
        )
        print(f"[remote] gpu state: {gpu_state}")
        if enough:
            return chosen

        if max_wait_seconds >= 0 and time.time() - start > max_wait_seconds:
            requested = requested_devices if requested_devices is not None else nproc_per_node
            raise SystemExit(
                f"Timed out waiting for free remote GPUs. Requested {requested}, saw: {gpu_state}"
            )
        time.sleep(poll_seconds)


def create_bundle(repo_root: Path, bundle_path: Path) -> None:
    with tarfile.open(bundle_path, "w:gz") as tar:
        for path in repo_root.rglob("*"):
            rel = path.relative_to(repo_root)
            if any(part in EXCLUDE_NAMES for part in rel.parts):
                continue
            if path.is_dir():
                continue
            tar.add(path, arcname=rel.as_posix(), recursive=False)


def parse_summary(log_text: str) -> dict[str, str]:
    summary = {}
    pattern = re.compile(r"^([a-z_]+):\s+(.+)$")
    for line in log_text.splitlines():
        match = pattern.match(line.strip())
        if match and match.group(1) in SUMMARY_KEYS:
            summary[match.group(1)] = match.group(2)
    return summary


def create_remote_launcher_script(
    launcher_path: Path,
    *,
    queue_on_remote: bool,
    poll_seconds: float,
    nproc_per_node: int,
    max_gpu_memory_used_mb: int,
    max_gpu_util: int,
    requested_cuda_visible: str | None,
    fixed_cuda_visible: str | None,
    venv_activate: str,
    remote_run_dir: str,
    remote_exit: str,
) -> None:
    if queue_on_remote:
        device_block = f"""
pick_devices() {{
  REQUESTED_CUDA_VISIBLE_DEVICES={shlex.quote(requested_cuda_visible or "")} \\
  NPROC_PER_NODE={nproc_per_node} \\
  MAX_GPU_MEMORY_USED_MB={max_gpu_memory_used_mb} \\
  MAX_GPU_UTIL={max_gpu_util} \\
  python3 - <<'PY'
import os
import subprocess
import sys

requested = [
    int(part.strip())
    for part in os.environ.get("REQUESTED_CUDA_VISIBLE_DEVICES", "").split(",")
    if part.strip()
]
need = int(os.environ["NPROC_PER_NODE"])
max_mem = int(os.environ["MAX_GPU_MEMORY_USED_MB"])
max_util = int(os.environ["MAX_GPU_UTIL"])
query = subprocess.check_output(
    [
        "nvidia-smi",
        "--query-gpu=index,memory.used,utilization.gpu",
        "--format=csv,noheader,nounits",
    ],
    text=True,
)
free = []
for line in query.splitlines():
    parts = [part.strip() for part in line.split(",")]
    if len(parts) != 3:
        continue
    idx, mem, util = int(parts[0]), int(parts[1]), int(parts[2])
    if requested and idx not in requested:
        continue
    if mem <= max_mem and util <= max_util:
        free.append(idx)
if len(free) < need:
    sys.exit(1)
print(",".join(str(idx) for idx in free[:need]))
PY
}}

while true; do
  if selected="$(pick_devices 2>/dev/null)"; then
    echo "[queue] selected CUDA_VISIBLE_DEVICES=$selected"
    export CUDA_VISIBLE_DEVICES="$selected"
    break
  fi
  echo "[queue] waiting for {nproc_per_node} free GPU(s)"
  sleep {poll_seconds}
done
"""
    elif fixed_cuda_visible:
        device_block = f"export CUDA_VISIBLE_DEVICES={shlex.quote(fixed_cuda_visible)}\n"
    else:
        device_block = ""

    launcher = f"""#!/usr/bin/env bash
set -uo pipefail

cd {shlex.quote(remote_run_dir)}
exec >> queue.log 2>&1

{device_block}
source {shlex.quote(venv_activate)}
set +e
python -m torch.distributed.run --standalone --nproc_per_node={nproc_per_node} train.py > run.log 2>&1
code=$?
set -e
echo $code > {shlex.quote(remote_exit)}
exit $code
"""
    launcher_path.write_text(launcher, encoding="utf-8", newline="\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Upload the current repo to a remote SSH host and run remote multi-GPU training.")
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--log-path", type=Path, default=None)
    parser.add_argument("--poll-seconds", type=float, default=15.0)
    parser.add_argument("--timeout-seconds", type=float, default=900.0)
    parser.add_argument("--max-gpu-wait-seconds", type=float, default=3600.0)
    parser.add_argument("--max-gpu-memory-used-mb", type=int, default=1024)
    parser.add_argument("--max-gpu-util", type=int, default=10)
    parser.add_argument("--skip-gpu-check", action="store_true")
    parser.add_argument("--queue-on-remote", action="store_true")
    parser.add_argument("--keep-remote", action="store_true")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--nproc-per-node", type=int, default=None)
    args = parser.parse_args()

    repo_root = args.repo_root.resolve()
    log_path = (args.log_path or (repo_root / "run.log")).resolve()
    log_path.parent.mkdir(parents=True, exist_ok=True)

    host = require_env("REMOTE_HOST")
    remote_root = require_env("REMOTE_ROOT_DIR")
    venv_activate = require_env("REMOTE_VENV_ACTIVATE")
    gpus = int(require_env("REMOTE_GPUS")) if args.nproc_per_node is None else args.nproc_per_node
    ssh_opts = split_ssh_opts(os.environ.get("REMOTE_SSH_OPTS"))
    requested_cuda_visible = os.environ.get("REMOTE_CUDA_VISIBLE_DEVICES")

    if requested_cuda_visible:
        requested_devices = parse_visible_devices(requested_cuda_visible)
        if len(requested_devices) < gpus:
            raise SystemExit("REMOTE_CUDA_VISIBLE_DEVICES has fewer devices than --nproc-per-node / REMOTE_GPUS.")
    else:
        requested_devices = None

    if args.queue_on_remote and args.skip_gpu_check:
        raise SystemExit("--queue-on-remote and --skip-gpu-check cannot be used together.")

    if args.skip_gpu_check:
        if not requested_cuda_visible:
            raise SystemExit("Skipping GPU checks requires REMOTE_CUDA_VISIBLE_DEVICES to be set explicitly.")
        cuda_visible = requested_cuda_visible
    elif args.queue_on_remote:
        cuda_visible = None
    else:
        selected_devices = wait_for_gpu_selection(
            host=host,
            ssh_opts=ssh_opts,
            requested_devices=requested_devices,
            nproc_per_node=gpus,
            poll_seconds=args.poll_seconds,
            max_wait_seconds=args.max_gpu_wait_seconds,
            max_gpu_memory_used_mb=args.max_gpu_memory_used_mb,
            max_gpu_util=args.max_gpu_util,
        )
        cuda_visible = ",".join(str(idx) for idx in selected_devices)
        print(f"[remote] selected CUDA_VISIBLE_DEVICES={cuda_visible}")

    run_name = args.run_name or time.strftime("%Y%m%d-%H%M%S")
    session_name = f"autoresearch_{run_name.replace('-', '_')}"
    remote_run_dir = posixpath.join(remote_root, f"run-{run_name}")
    remote_bundle = posixpath.join(remote_root, f"bundle-{run_name}.tar.gz")
    remote_log = posixpath.join(remote_run_dir, "run.log")
    remote_queue_log = posixpath.join(remote_run_dir, "queue.log")
    remote_exit = posixpath.join(remote_run_dir, "run.exitcode")
    remote_launcher = posixpath.join(remote_run_dir, "launch.sh")

    with tempfile.TemporaryDirectory() as tmpdir:
        bundle_path = Path(tmpdir) / f"{run_name}.tar.gz"
        launcher_path = Path(tmpdir) / "launch.sh"
        create_remote_launcher_script(
            launcher_path,
            queue_on_remote=args.queue_on_remote,
            poll_seconds=args.poll_seconds,
            nproc_per_node=gpus,
            max_gpu_memory_used_mb=args.max_gpu_memory_used_mb,
            max_gpu_util=args.max_gpu_util,
            requested_cuda_visible=requested_cuda_visible,
            fixed_cuda_visible=cuda_visible,
            venv_activate=venv_activate,
            remote_run_dir=remote_run_dir,
            remote_exit=remote_exit,
        )
        create_bundle(repo_root, bundle_path)
        print(f"[remote] uploading bundle to {host}:{remote_bundle}")
        ssh(host, ssh_opts, f"mkdir -p {shlex.quote(remote_root)}")
        scp(str(bundle_path), f"{host}:{remote_bundle}", ssh_opts)
        ssh(host, ssh_opts, f"mkdir -p {shlex.quote(remote_run_dir)}")
        scp(str(launcher_path), f"{host}:{remote_launcher}", ssh_opts)

    print(f"[remote] unpacking into {remote_run_dir}")
    ssh(
        host,
        ssh_opts,
        " && ".join(
            [
                f"mkdir -p {shlex.quote(remote_run_dir)}",
                f"tar -xzf {shlex.quote(remote_bundle)} -C {shlex.quote(remote_run_dir)}",
                f"chmod +x {shlex.quote(remote_launcher)}",
                f"rm -f {shlex.quote(remote_exit)}",
            ]
        ),
    )

    tmux_cmd = f"tmux new-session -d -s {shlex.quote(session_name)} {shlex.quote(remote_launcher)}"
    print(f"[remote] starting tmux session {session_name}")
    ssh(host, ssh_opts, tmux_cmd)

    if args.queue_on_remote:
        print("---")
        print(f"session_name:      {session_name}")
        print(f"remote_run_dir:    {remote_run_dir}")
        print(f"remote_log:        {remote_log}")
        print(f"remote_exit:       {remote_exit}")
        return

    start = time.time()
    last_tail = None
    exit_code = None
    while True:
        if time.time() - start > args.timeout_seconds:
            print("[remote] timeout reached, killing remote tmux session")
            ssh(host, ssh_opts, f"tmux kill-session -t {shlex.quote(session_name)} || true", check=False)
            exit_code = 124
            break

        exit_result = ssh(
            host,
            ssh_opts,
            f"if [ -f {shlex.quote(remote_exit)} ]; then cat {shlex.quote(remote_exit)}; fi",
            capture_output=True,
            check=False,
        )
        exit_text = exit_result.stdout.strip()
        if exit_text:
            exit_code = int(exit_text)
            break

        tail_result = ssh(
            host,
            ssh_opts,
            f"if [ -f {shlex.quote(remote_log)} ]; then tail -n 5 {shlex.quote(remote_log)}; fi",
            capture_output=True,
            check=False,
        )
        tail_text = tail_result.stdout.strip()
        if tail_text and tail_text != last_tail:
            print("[remote] log tail:")
            print(tail_text)
            last_tail = tail_text
        time.sleep(args.poll_seconds)

    remote_log_probe = ssh(
        host,
        ssh_opts,
        "if [ -f {run_log} ]; then echo run; elif [ -f {queue_log} ]; then echo queue; fi".format(
            run_log=shlex.quote(remote_log),
            queue_log=shlex.quote(remote_queue_log),
        ),
        capture_output=True,
        check=False,
    ).stdout.strip()
    log_text = ""
    if remote_log_probe == "run":
        print(f"[remote] downloading {remote_log} -> {log_path}")
        scp(f"{host}:{remote_log}", str(log_path), ssh_opts)
        log_text = log_path.read_text(encoding="utf-8", errors="replace")
    elif remote_log_probe == "queue":
        print(f"[remote] training log missing, downloading launcher log {remote_queue_log} -> {log_path}")
        scp(f"{host}:{remote_queue_log}", str(log_path), ssh_opts)
        log_text = log_path.read_text(encoding="utf-8", errors="replace")
    else:
        print("[remote] remote run produced no retrievable log")
    summary = parse_summary(log_text)

    if exit_code == 0 and summary:
        print("---")
        for key in SUMMARY_KEYS:
            if key in summary:
                print(f"{key}:".ljust(18) + summary[key])
    else:
        print("[remote] remote run did not produce a full summary")
        if exit_code is not None:
            print(f"[remote] exit_code: {exit_code}")

    if not args.keep_remote:
        print(f"[remote] cleaning remote directory {remote_run_dir}")
        ssh(
            host,
            ssh_opts,
            f"rm -rf {shlex.quote(remote_run_dir)} {shlex.quote(remote_bundle)}",
            check=False,
        )

    if exit_code not in (0, None):
        sys.exit(exit_code)


if __name__ == "__main__":
    main()
