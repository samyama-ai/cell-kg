#!/usr/bin/env python3
"""Record demo/demo_cli.py inside a 108x36 ANSI pseudo-terminal to asciicast v2
and render demo/demo.gif via agg."""

from __future__ import annotations

import errno
import fcntl
import json
import os
import pty
import select
import struct
import subprocess
import sys
import termios
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CAST_PATH = ROOT / "demo" / "demo.cast"
GIF_PATH = ROOT / "demo" / "demo.gif"
AGG_BIN = Path("/home/vm-1/.cargo/bin/agg")


def record_cast(cols: int = 108, rows: int = 36) -> None:
    master_fd, slave_fd = pty.openpty()
    winsize = struct.pack("HHHH", rows, cols, 0, 0)
    fcntl.ioctl(slave_fd, termios.TIOCSWINSZ, winsize)

    env = dict(os.environ)
    env["TERM"] = "xterm-256color"
    env["COLORTERM"] = "truecolor"
    env["FORCE_COLOR"] = "1"
    env["COLUMNS"] = str(cols)
    env["LINES"] = str(rows)
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONPATH"] = str(ROOT)

    t0 = time.monotonic()
    events: list[list[object]] = []

    proc = subprocess.Popen(
        [sys.executable, str(ROOT / "demo" / "demo_cli.py")],
        stdin=slave_fd,
        stdout=slave_fd,
        stderr=slave_fd,
        env=env,
        close_fds=True,
    )
    os.close(slave_fd)

    try:
        while True:
            rlist, _, _ = select.select([master_fd], [], [], 0.1)
            if master_fd in rlist:
                try:
                    chunk = os.read(master_fd, 8192)
                except OSError as e:
                    if e.errno == errno.EIO:
                        break
                    raise
                if not chunk:
                    break
                dt = round(time.monotonic() - t0, 6)
                events.append([dt, "o", chunk.decode("utf-8", errors="replace")])
            elif proc.poll() is not None:
                break
    finally:
        os.close(master_fd)
        proc.wait()
        if proc.returncode != 0:
            raise RuntimeError(f"demo_cli.py exited with {proc.returncode}")

    header = {
        "version": 2,
        "width": cols,
        "height": rows,
        "timestamp": int(time.time()),
        "env": {"SHELL": "/bin/bash", "TERM": "xterm-256color"},
    }
    with CAST_PATH.open("w", encoding="utf-8") as f:
        f.write(json.dumps(header) + "\n")
        for ev in events:
            f.write(json.dumps(ev) + "\n")
    print(f"[Cast] Wrote {len(events)} terminal events to {CAST_PATH}")


def render_gif() -> None:
    subprocess.run(
        [
            str(AGG_BIN),
            "--speed",
            "1.25",
            "--idle-time-limit",
            "1.4",
            "--font-size",
            "15",
            "--theme",
            "dracula",
            str(CAST_PATH),
            str(GIF_PATH),
        ],
        check=True,
    )
    print(f"[GIF] Rendered {GIF_PATH} ({GIF_PATH.stat().st_size:,} bytes)")


if __name__ == "__main__":
    record_cast()
    render_gif()
