#!/usr/bin/env python3
"""A small external driver for gripmap-bench, standard library only.

    gripmap-bench score --exec "python3 examples/bench/driver.py"

It follows the route with the shared pure-pursuit law (it sends a turn correction of 0) and only
chooses the target speed: slower in corners, slower towards the goal, and a cap that falls with the
caution knob. It knows nothing about the floor, so it is a driver of the kind "A". It is meant as
the smallest working example of protocol version 1 (docs/BENCHMARK.md), not as a good driver.

Protocol, in short (all numbers little-endian):
  driver -> bench, one line:  GRIPMAPDRIVER 1 name=NAME window=0 grip_known=0
  bench -> driver, one line:  GRIPMAPBENCH 1 obs=68 actions=2 robots=R hz=10 window=0 grip_known=0
  then per step, bench -> driver: u32 kind (1 step, 2 end), u32 step number; for a step also
      f32[R * obs] observations (robot 0 first) and f32[R] reset flags;
  driver -> bench: u32 step number (the same), f32[R * 2] actions in [-1, 1].
"""
import math
import struct
import sys
from array import array

OBS = 68
# Layout of one observation row (docs/BENCHMARK.md)
ROUTE, GOAL, MOTION, PREV, CAUTION, STOP = 0, 36, 40, 51, 53, 67
V_MAX = 1.5


def read_exact(stream, n):
    """Read exactly n bytes; None at a clean end of input."""
    chunks, got = [], 0
    while got < n:
        b = stream.read(n - got)
        if not b:
            if got == 0:
                return None
            raise EOFError("input ended in the middle of a block")
        chunks.append(b)
        got += len(b)
    return b"".join(chunks)


def target_speed(row):
    c = (row[CAUTION] + 1.0) / 2.0  # caution knob in [0, 1]
    v = 0.40 + 1.10 * (1.0 - c)  # cap that falls with caution
    # corners: curvature of the route points within about 2 m ahead (obs is curvature / 2 per m)
    k = max(abs(row[ROUTE + 3 * i + 2]) * 2.0 for i in range(6))
    if k > 0.05:
        v = min(v, math.sqrt((0.45 + 1.0 * (1.0 - c)) / k))
    # goal: brake so that the robot stops at it (distance is obs / 10 m)
    d = row[GOAL] * 10.0
    v = min(v, max(0.12, math.sqrt(2.0 * 0.45 * max(d - 0.05, 0.0))))
    return min(max(v, 0.0), V_MAX)


def main():
    out = sys.stdout.buffer
    out.write(b"GRIPMAPDRIVER 1 name=python_example window=0 grip_known=0\n")
    out.flush()
    line = sys.stdin.buffer.readline().decode().split()
    if not line or line[0] != "GRIPMAPBENCH" or line[1] != "1":
        sys.exit("python_example: unexpected line from the bench: %r" % line)
    info = dict(kv.split("=") for kv in line[2:])
    width, robots = int(info["obs"]), int(info["robots"])
    if width != OBS or int(info["actions"]) != 2:
        sys.exit("python_example: needs obs=68 actions=2, got obs=%d" % width)
    while True:
        head = read_exact(sys.stdin.buffer, 8)
        if head is None:
            return
        kind, step = struct.unpack("<II", head)
        if kind == 2:
            return
        body = read_exact(sys.stdin.buffer, 4 * (robots * width + robots))
        data = array("f")
        data.frombytes(body)
        if sys.byteorder == "big":
            data.byteswap()
        acts = array("f", bytes(8 * robots))
        for i in range(robots):
            row = data[i * width:(i + 1) * width]
            acts[2 * i] = 2.0 * target_speed(row) / V_MAX - 1.0
            # acts[2 * i + 1] stays 0: no correction of the turn rate
            # data[robots * width + i] is 1.0 if robot i was replaced (clear its memory); no memory here
        if sys.byteorder == "big":
            acts.byteswap()
        out.write(struct.pack("<I", step) + acts.tobytes())
        out.flush()


if __name__ == "__main__":
    main()
