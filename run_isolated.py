"""Run the fixed gridworld worker with Docker isolation and a wall time limit."""
import argparse
import subprocess
import sys
import uuid

from harness import MAX_PLAN_BYTES

IMAGE = "amp-gridworld-worker:local"
STARTUP_TIMEOUT = 15
WORKER_TIMEOUT = 5
CLEANUP_TIMEOUT = 10


def create_args(name: str, inject: bool) -> list[str]:
    return [
        "docker", "create", "--name", name, "--pull=never", "-i",
        "--network", "none", "--read-only", "--cap-drop", "ALL",
        "--security-opt", "no-new-privileges", "--user", "65534:65534",
        "--pids-limit", "32", "--memory", "128m", "--cpus", "0.5",
        IMAGE, *(["--inject-obstacle"] if inject else []),
    ]


def invoke_worker(data: bytes, inject: bool) -> int:
    if len(data) > MAX_PLAN_BYTES:
        print("plan exceeds 4096 bytes", file=sys.stderr)
        return 2
    name = "amp-gridworld-" + uuid.uuid4().hex
    created = False
    uncertain_create = False
    try:
        try:
            subprocess.run(
                create_args(name, inject), check=True, stdout=subprocess.DEVNULL,
                timeout=STARTUP_TIMEOUT,
            )
        except subprocess.TimeoutExpired:
            uncertain_create = True
            raise
        created = True
        return subprocess.run(
            ["docker", "start", "-ai", name], input=data, timeout=WORKER_TIMEOUT,
        ).returncode
    except subprocess.TimeoutExpired:
        print("Docker worker exceeded its time limit", file=sys.stderr)
        return 124
    except (FileNotFoundError, subprocess.CalledProcessError):
        print("Docker setup failed; install/start Docker and build the worker image first",
              file=sys.stderr)
        return 125
    finally:
        if created or uncertain_create:
            try:
                cleanup = subprocess.run(
                    ["docker", "rm", "-f", name], check=False,
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    timeout=CLEANUP_TIMEOUT,
                )
                if cleanup.returncode != 0:
                    print(f"Could not confirm cleanup of {name}", file=sys.stderr)
            except (OSError, subprocess.TimeoutExpired):
                print(f"Could not confirm cleanup of {name}", file=sys.stderr)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inject-obstacle", action="store_true")
    args = parser.parse_args()
    return invoke_worker(sys.stdin.buffer.read(MAX_PLAN_BYTES + 1), args.inject_obstacle)


if __name__ == "__main__":
    raise SystemExit(main())
