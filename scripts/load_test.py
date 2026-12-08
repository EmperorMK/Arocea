#!/usr/bin/env python3
"""M3 load test measuring startup time, /proc RSS, 500-token latency, and 20-concurrency stability."""
import argparse
import concurrent.futures
import json
import os
import socket
import struct
import subprocess
import time
import statistics


def read_proc_status(pid: int) -> dict:
    out = {}
    with open(f"/proc/{pid}/status", "r") as f:
        for line in f:
            if line.startswith(("VmRSS:", "VmHWM:", "VmSize:", "Threads:")):
                k, v = line.split(":", 1)
                out[k] = v.strip()
    return out


def uds_call(sock_path: str, payload: dict, timeout: float = 5.0) -> dict:
    body = json.dumps(payload).encode()
    frame = struct.pack(">I", len(body)) + body
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(timeout)
    s.connect(sock_path)
    try:
        s.sendall(frame)
        hdr = b""
        while len(hdr) < 4:
            chunk = s.recv(4 - len(hdr))
            if not chunk:
                raise RuntimeError("EOF reading header")
            hdr += chunk
        n = struct.unpack(">I", hdr)[0]
        buf = bytearray()
        while len(buf) < n:
            chunk = s.recv(n - len(buf))
            if not chunk:
                raise RuntimeError("EOF reading body")
            buf.extend(chunk)
        return json.loads(bytes(buf))
    finally:
        s.close()


def percentile(vals, p):
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return s[idx]


def run_benchmark(workers: int, intra_threads: int, no_arena: bool):
    sock_path = f"/tmp/ceraa_load_{workers}_{intra_threads}_{int(no_arena)}.sock"
    if os.path.exists(sock_path):
        os.unlink(sock_path)

    cmd = [
        "ceraa-embed/build/ceraa-embedd",
        "--model", "ceraa-embed/models/model_int8.onnx",
        "--vocab", "ceraa-embed/models/vocab.txt",
        "--socket", sock_path,
        "--workers", str(workers),
        "--intra-threads", str(intra_threads),
        "--max-queue", "64",
        "--queue-timeout-ms", "5000",
    ]
    if not no_arena:
        cmd.append("--enable-arena")

    t_start = time.perf_counter()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        ready_ms = None
        for _ in range(400):
            if os.path.exists(sock_path):
                try:
                    res = uds_call(sock_path, {"op": "health"}, timeout=1.0)
                    if res.get("ok"):
                        ready_ms = (time.perf_counter() - t_start) * 1000.0
                        break
                except Exception:
                    pass
            time.sleep(0.01)

        if ready_ms is None:
            raise RuntimeError("ceraa-embedd failed to become ready within 4s")

        idle_proc = read_proc_status(proc.pid)

        # 500-token query (~500 WordPiece tokens)
        query_500 = " ".join(["memory matching vector index patch deployment daemon latency"] * 62)
        query_short = "So the patch for session_id=sess_9f8a7b2c?"

        lat_500 = []
        for _ in range(25):
            t0 = time.perf_counter()
            r = uds_call(sock_path, {"op": "embed", "texts": [query_500]})
            assert r["ok"] and len(r["embeddings"][0]) == 384
            lat_500.append((time.perf_counter() - t0) * 1000.0)

        lat_short = []
        for _ in range(30):
            t0 = time.perf_counter()
            r = uds_call(sock_path, {"op": "embed", "texts": [query_short]})
            assert r["ok"] and len(r["embeddings"][0]) == 384
            lat_short.append((time.perf_counter() - t0) * 1000.0)

        # 20 concurrent requests sustained load (200 total requests across 20 threads)
        conc_lat = []
        errors = 0

        def worker_req(idx: int):
            q = query_short if idx % 2 == 0 else "Why did resident memory climb above 145 MB during load?"
            t0 = time.perf_counter()
            r = uds_call(sock_path, {"op": "embed", "texts": [q]}, timeout=5.0)
            dt = (time.perf_counter() - t0) * 1000.0
            if not r.get("ok"):
                return None
            return dt

        t_load0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=20) as ex:
            futs = [ex.submit(worker_req, i) for i in range(200)]
            mid_proc = read_proc_status(proc.pid)
            for f in concurrent.futures.as_completed(futs):
                v = f.result()
                if v is None:
                    errors += 1
                else:
                    conc_lat.append(v)
        total_load_s = time.perf_counter() - t_load0
        post_proc = read_proc_status(proc.pid)

        print(f"\n=== Config: workers={workers} intra_threads={intra_threads} no_arena={no_arena} ===")
        print(f"  Startup-to-ready: {ready_ms:.1f} ms")
        print(f"  Proc status idle: {idle_proc}")
        print(f"  Proc status load: {mid_proc}")
        print(f"  Proc status post: {post_proc}")
        print(f"  500-tok single query: p50={percentile(lat_500,50):.2f} ms  p95={percentile(lat_500,95):.2f} ms  max={max(lat_500):.2f} ms")
        print(f"  Short single query:   p50={percentile(lat_short,50):.2f} ms  p95={percentile(lat_short,95):.2f} ms  max={max(lat_short):.2f} ms")
        print(f"  20-conc (200 reqs):   errors={errors}  throughput={200/total_load_s:.1f} req/s  p50={percentile(conc_lat,50):.2f} ms  p95={percentile(conc_lat,95):.2f} ms")
    finally:
        proc.terminate()
        proc.wait(timeout=3)
        if os.path.exists(sock_path):
            os.unlink(sock_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    run_benchmark(workers=2, intra_threads=1, no_arena=True)
    run_benchmark(workers=1, intra_threads=2, no_arena=True)
    if not args.quick:
        run_benchmark(workers=2, intra_threads=1, no_arena=False)
