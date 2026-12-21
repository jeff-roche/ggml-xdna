"""Run one benchmark arm with memory limits and live kernel fault detection."""

import argparse
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import time

MEMORY_FLOOR_KIB = 5 * 1024**2
SWAP_GROWTH_KIB = 1024**2
BO_LIMIT_BYTES = 18 * 1024**3
JOURNAL = ("journalctl", "-k", "-q", "--no-pager")
DEVICE_FAILURE = re.compile(
    rb"wait_error=|timeline wait failed|TDR timeout|ErrorDeviceLost|"
    rb"DRM_IOCTL_(?:AMDXDNA_WAIT_CMD|SYNCOBJ_TIMELINE_WAIT).*(?:timed out|timeout|os error (?:62|110)\b)|"
    rb"\b(?:amdxdna|amdgpu)\b.*(?:timed out|timeout|GPU reset)|"
    rb"\bring .+timeout",
    re.IGNORECASE,
)
PRIME_USAGE = re.compile(rb"PRIME window: (\d+) of (\d+) bytes mapped")


def memory():
    keys = {"MemAvailable:", "SwapTotal:", "SwapFree:"}
    fields = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        key, value, *_ = line.split()
        if key in keys:
            fields[key] = int(value)
    return fields["MemAvailable:"], fields["SwapTotal:"] - fields["SwapFree:"]


def check_log(log, *, final=False):
    while True:
        start = log.tell()
        line = log.readline()
        if not line:
            return
        if not final and not line.endswith(b"\n"):
            log.seek(start)
            return
        if DEVICE_FAILURE.search(line):
            raise RuntimeError(f"device fault in {log.name}: {line.decode(errors='replace').strip()}")
        if match := PRIME_USAGE.search(line):
            used, cap = map(int, match.groups())
            if not used <= cap <= BO_LIMIT_BYTES:
                raise RuntimeError(f"PRIME budget violation: {used} of {cap} bytes mapped")


def stop_group(worker):
    try:
        os.killpg(worker.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    worker.wait()


def run(directory, command, timeout):
    available, initial_swap = memory()
    if available < MEMORY_FLOOR_KIB:
        raise RuntimeError(f"only {available} KiB MemAvailable before launch")
    latest = subprocess.check_output((*JOURNAL, "-n", "1", "--show-cursor"), timeout=10)
    _, marker, cursor = latest.rpartition(b"-- cursor: ")
    if not marker or not cursor.strip():
        raise RuntimeError("cannot read the kernel journal; benchmark was not started")
    journal = (*JOURNAL, f"--after-cursor={cursor.strip().decode()}", "--no-tail")

    directory.mkdir()
    stdout = directory / "stdout.log"
    stderr = directory / "stderr.log"
    live = directory / "kernel-live.log"
    with (
        stdout.open("wb") as output,
        stderr.open("wb") as errors,
        stderr.open("rb") as app_log,
        live.open("wb") as journal_output,
        live.open("rb") as kernel_log,
        (directory / "memory.tsv").open("w", buffering=1) as samples,
    ):
        print("elapsed_s\tMemAvailable_KiB\tSwapGrowth_KiB", file=samples)
        with subprocess.Popen(
            (*journal, "--follow"), stdout=journal_output, stderr=subprocess.STDOUT
        ) as follower:
            try:
                with subprocess.Popen(
                    command, stdin=subprocess.DEVNULL, stdout=output, stderr=errors,
                    start_new_session=True,
                ) as worker:
                    try:
                        supervise(worker, follower, app_log, kernel_log, samples,
                                  timeout, available, initial_swap)
                    except BaseException:
                        stop_group(worker)
                        raise
            finally:
                follower.terminate()
                try:
                    follower.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    follower.kill()
                with (directory / "kernel.log").open("wb") as snapshot:
                    subprocess.run(journal, stdout=snapshot, stderr=subprocess.STDOUT,
                                   check=True, timeout=10)

    with (directory / "kernel.log").open("rb") as snapshot:
        check_log(snapshot, final=True)


def supervise(worker, follower, app_log, kernel_log, samples, timeout, available, initial_swap):
    print(f"0.000\t{available}\t0", file=samples)
    started = time.monotonic()
    while True:
        status = worker.poll()
        check_log(app_log, final=status is not None)
        check_log(kernel_log)
        if follower.poll() is not None:
            raise RuntimeError("lost the live kernel journal")

        elapsed = time.monotonic() - started
        available, swap = memory()
        growth = max(swap - initial_swap, 0)
        print(f"{elapsed:.3f}\t{available}\t{growth}", file=samples)
        if available < MEMORY_FLOOR_KIB or growth > SWAP_GROWTH_KIB:
            raise RuntimeError(f"memory limit: {available} KiB available, {growth} KiB swap growth")
        if elapsed >= timeout:
            raise RuntimeError(f"wall timeout after {timeout:g} s")
        if status is not None:
            if status != 0:
                raise RuntimeError(f"benchmark exited with status {status}")
            return
        time.sleep(0.25)


def interrupted(_signum, _frame):
    raise KeyboardInterrupt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timeout", type=float, default=600, help="wall timeout in seconds")
    parser.add_argument("directory", type=Path, help="new directory for this arm's evidence")
    parser.add_argument("command", nargs=argparse.REMAINDER, help="benchmark command after --")
    args = parser.parse_args()
    if not args.command or not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("a command and a finite, positive timeout are required")

    signal.signal(signal.SIGTERM, interrupted)
    try:
        run(args.directory, args.command, args.timeout)
    except (OSError, RuntimeError, subprocess.SubprocessError, KeyboardInterrupt) as error:
        parser.exit(1, f"Guard stopped: {error or 'interrupted'}; evidence: {args.directory}\n")


if __name__ == "__main__":
    main()
