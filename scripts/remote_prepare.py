import argparse
import os
import posixpath
import shlex
import subprocess
import tarfile
import tempfile
from pathlib import Path, PurePosixPath


REQUIRED_WHEEL_PATTERNS = (
    "geoopt-*.whl",
    "tiktoken-*.whl",
    "rustbpe-*.whl",
)

REQUIRED_CACHE_FILES = (
    "data/shard_00000.parquet",
    "data/shard_06542.parquet",
    "tokenizer/tokenizer.pkl",
    "tokenizer/token_bytes.pt",
)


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


def derive_runtime_paths(activate_path: str) -> tuple[str, str]:
    activate = PurePosixPath(activate_path)
    if activate.name != "activate" or activate.parent.name != "bin":
        raise SystemExit("REMOTE_VENV_ACTIVATE must point to a POSIX path ending in /bin/activate")
    venv_dir = str(activate.parent.parent)
    runtime_dir = str(activate.parent.parent.parent)
    return runtime_dir, venv_dir


def resolve_wheels(wheel_dir: Path) -> list[Path]:
    wheel_paths: list[Path] = []
    for pattern in REQUIRED_WHEEL_PATTERNS:
        matches = sorted(wheel_dir.glob(pattern))
        if not matches:
            raise SystemExit(f"Missing wheel matching {pattern} in {wheel_dir}")
        wheel_paths.append(matches[-1])
    return wheel_paths


def make_cache_bundle(local_cache_dir: Path, bundle_path: Path) -> None:
    with tarfile.open(bundle_path, "w:gz") as tar:
        tar.add(local_cache_dir, arcname="autoresearch")


def main() -> None:
    parser = argparse.ArgumentParser(description="Bootstrap the remote runtime and cache for autoresearch-hyperbolic.")
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--local-cache-dir", type=Path, default=Path.home() / ".cache" / "autoresearch")
    parser.add_argument("--remote-cache-parent", default="~/.cache")
    parser.add_argument("--wheel-dir", type=Path, default=None)
    parser.add_argument("--skip-cache", action="store_true")
    parser.add_argument("--skip-wheels", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()

    host = require_env("REMOTE_HOST")
    venv_activate = require_env("REMOTE_VENV_ACTIVATE")
    ssh_opts = split_ssh_opts(os.environ.get("REMOTE_SSH_OPTS"))
    runtime_dir, venv_dir = derive_runtime_paths(venv_activate)
    remote_wheel_dir = posixpath.join(runtime_dir, "wheelhouse")
    remote_cache_parent = (
        "${HOME}" + args.remote_cache_parent[1:]
        if args.remote_cache_parent.startswith("~")
        else args.remote_cache_parent
    )
    remote_cache_dir = posixpath.join(remote_cache_parent, "autoresearch")
    venv_python = posixpath.join(venv_dir, "bin", "python")

    ssh(
        host,
        ssh_opts,
        " && ".join(
            [
                f"mkdir -p {shlex.quote(runtime_dir)}",
                f"mkdir -p {shlex.quote(remote_wheel_dir)}",
                f"mkdir -p {shlex.quote(remote_cache_parent)}",
            ]
        ),
    )

    if not args.skip_wheels:
        wheel_dir = (args.wheel_dir or (args.repo_root / "remote_wheels")).resolve()
        wheel_paths = resolve_wheels(wheel_dir)
        remote_listing = ssh(
            host,
            ssh_opts,
            f"find {shlex.quote(remote_wheel_dir)} -maxdepth 1 -type f -printf '%f\\n' 2>/dev/null",
            capture_output=True,
            check=False,
        ).stdout.splitlines()
        existing = set(remote_listing)
        for wheel_path in wheel_paths:
            if wheel_path.name not in existing:
                print(f"[remote-prepare] uploading wheel {wheel_path.name}")
                scp(str(wheel_path), f"{host}:{posixpath.join(remote_wheel_dir, wheel_path.name)}", ssh_opts)

    if not args.verify_only:
        print(f"[remote-prepare] ensuring venv at {venv_dir}")
        ssh(
            host,
            ssh_opts,
            f"uv venv --allow-existing --system-site-packages {shlex.quote(venv_dir)}",
        )
        if not args.skip_wheels:
            install_cmd = " ".join(
                shlex.quote(posixpath.join(remote_wheel_dir, wheel.name))
                for wheel in resolve_wheels((args.wheel_dir or (args.repo_root / "remote_wheels")).resolve())
            )
            ssh(
                host,
                ssh_opts,
                f"{shlex.quote(venv_python)} -m pip install --no-deps {install_cmd}",
            )

    if not args.skip_cache:
        local_cache_dir = args.local_cache_dir.resolve()
        missing_local = [rel for rel in REQUIRED_CACHE_FILES if not (local_cache_dir / rel).exists()]
        if missing_local:
            raise SystemExit(f"Local cache is missing required files: {missing_local}")

        missing_remote = ssh(
            host,
            ssh_opts,
            " && ".join(
                [
                    "missing=''",
                    *[
                        f"test -f {shlex.quote(posixpath.join(remote_cache_dir, rel))} || missing=\"$missing {rel}\""
                        for rel in REQUIRED_CACHE_FILES
                    ],
                    "printf '%s' \"$missing\"",
                ]
            ),
            capture_output=True,
            check=False,
        ).stdout.strip()
        if missing_remote:
            print(f"[remote-prepare] uploading cache bundle to {remote_cache_dir}")
            with tempfile.TemporaryDirectory() as tmpdir:
                bundle_path = Path(tmpdir) / "autoresearch-cache.tar.gz"
                make_cache_bundle(local_cache_dir, bundle_path)
                remote_bundle = posixpath.join(runtime_dir, "autoresearch-cache.tar.gz")
                scp(str(bundle_path), f"{host}:{remote_bundle}", ssh_opts)
                ssh(
                    host,
                    ssh_opts,
                    " && ".join(
                        [
                            f"mkdir -p {shlex.quote(remote_cache_parent)}",
                            f"tar -xzf {shlex.quote(remote_bundle)} -C {shlex.quote(remote_cache_parent)}",
                            f"rm -f {shlex.quote(remote_bundle)}",
                        ]
                    ),
                )
        else:
            print(f"[remote-prepare] remote cache already present at {remote_cache_dir}")

    verify_cmd = (
        f"{shlex.quote(venv_python)} - <<'PY'\n"
        "import geoopt, rustbpe, tiktoken, torch\n"
        "from pathlib import Path\n"
        "print('python', __import__('sys').executable)\n"
        "print('torch', torch.__version__)\n"
        "print('geoopt', geoopt.__version__)\n"
        "print('tiktoken', tiktoken.__version__)\n"
        "print('rustbpe', 'ok')\n"
        f"cache_dir = Path({remote_cache_dir!r}).expanduser()\n"
        "print('cache_ready', all((cache_dir / rel).exists() for rel in [\n"
        "    'data/shard_00000.parquet',\n"
        "    'data/shard_06542.parquet',\n"
        "    'tokenizer/tokenizer.pkl',\n"
        "    'tokenizer/token_bytes.pt',\n"
        "]))\n"
        "PY"
    )
    ssh(host, ssh_opts, verify_cmd)


if __name__ == "__main__":
    main()
