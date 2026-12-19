"""Stop a single, verified, dedicated VM. Runs on the controller host, outside the SSH session."""
import contextlib
import ipaddress
import json
import os
import select
import subprocess
import sys
import time
from pathlib import Path


def instance(instance_id):
    out = subprocess.check_output(
        ["nebius", "compute", "instance", "get", "--id", instance_id, "--format", "json"],
        timeout=30, stdin=subprocess.DEVNULL,
    )
    vm = json.loads(out)
    if vm["metadata"]["id"] != instance_id:
        raise ValueError("Nebius returned a different instance")
    return vm


def verify_target(instance_id, address):
    status = instance(instance_id)["status"]
    interfaces = status.get("network_interfaces", status.get("networkInterfaces", []))
    public = set()
    for interface in interfaces:
        ip = interface.get("public_ip_address") or interface.get("publicIpAddress")
        if ip and ip.get("address"):
            public.add(ipaddress.ip_interface(ip["address"]).ip)
    if status["state"] != "RUNNING" or ipaddress.ip_address(address) not in public:
        raise ValueError("expected a running VM with the specified public IP")


def record_stop(instance_id, folder):
    (folder / "stopped.json").write_text(json.dumps({
        "instance": instance_id, "state": "STOPPED", "at": time.time(),
    }))


def confirm(folder):
    """Read-only recovery after an interrupted stop confirmation."""
    instance_id = json.loads((folder / "budget.json").read_text())["instance"]
    if instance(instance_id)["status"]["state"] != "STOPPED":
        raise RuntimeError(f"STOP NOT CONFIRMED for {instance_id}. Check Nebius immediately.")
    if not (folder / "stopped.json").exists():
        record_stop(instance_id, folder)


def stop(instance_id, folder, deadline):
    """Retry transient API errors and require an external STOPPED observation."""
    state = "unknown"
    # Use the full shutdown reserve if the control plane is slow. After an early
    # stop request keep trying for an hour, without waiting until the scheduled end.
    now = time.time()
    until = max(now + 60, min(now, deadline) + 3600)
    attempt = 0
    while time.time() < until:
        try:
            state = instance(instance_id)["status"]["state"]
        except (OSError, subprocess.SubprocessError, json.JSONDecodeError):
            state = "unreachable"
        if state == "STOPPED":
            record_stop(instance_id, folder)
            return
        if state != "STOPPING" and attempt % 3 == 0:
            try:
                subprocess.run(["nebius", "compute", "instance", "stop", "--id", instance_id, "--async"],
                               check=True, timeout=30, stdin=subprocess.DEVNULL)
            except (OSError, subprocess.SubprocessError) as exc:
                print(f"Stop error {exc}", file=sys.stderr, flush=True)
        if attempt or state == "STOPPING":
            time.sleep(min(10, max(0, until - time.time())))
        attempt += 1
    raise RuntimeError(f"STOP UNCONFIRMED for {instance_id}, last state {state}. Check Nebius immediately.")


def watch(instance_id, address, folder, deadline, read_fd):
    verify_target(instance_id, address)
    (folder / "armed").touch(exist_ok=False)
    # EOF on controller death (including SIGKILL), explicit close, or wall clock deadline.
    while time.time() < deadline:
        if select.select([read_fd], [], [], min(5, max(0, deadline - time.time())))[0]:
            break
    stop(instance_id, folder, deadline)


@contextlib.contextmanager
def protected(instance_id, address, folder, deadline):
    verify_target(instance_id, address)
    child = None
    try:
        read_fd, write_fd = os.pipe()
        try:
            with (folder / "watchdog.log").open("xb") as log:
                child = subprocess.Popen(
                    [sys.executable, __file__, instance_id, address, str(folder), str(deadline), str(read_fd)],
                    pass_fds=(read_fd,), start_new_session=True, stdin=subprocess.DEVNULL,
                    stdout=log, stderr=subprocess.STDOUT,
                )
        finally:
            os.close(read_fd)
        for _ in range(600):
            if child.poll() is not None or time.time() >= deadline:
                break
            if (folder / "armed").exists():
                yield child
                return
            time.sleep(0.1)
        raise RuntimeError("watchdog failed to arm before work deadline")
    finally:
        if "write_fd" in locals():
            os.close(write_fd)
        if child is not None:
            child.wait()
        if not (folder / "stopped.json").exists():
            stop(instance_id, folder, deadline)


if __name__ == "__main__":
    watch(sys.argv[1], sys.argv[2], Path(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5]))
