"""RX 6750 XT (gfx1031, RDNA2) micro-benchmarks: what the card actually delivers through torch-ROCm.
  gemm   : square + tall-skinny matmul TFLOPS in fp32 / fp16 / bf16 (and int8 via torch._int_mm if supported)
  bw     : read+write bandwidth vs working-set size (finds the 96 MB Infinity Cache knee)
  launch : per-op overhead of tiny kernels, eager vs HIP graph
  small  : GRU-sized linear (256x256) throughput vs batch -> how much batching fills the card
Usage: python hwbench.py [--only gemm,bw,launch,small] --out FILE.json   (GPU only)"""
import argparse
import json
import os
import time

import torch


def timeit(fn, it=20, warm=3):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(it):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / it


def gemm():
    out = []
    shapes = [(n, n, n) for n in (256, 512, 1024, 2048, 4096)] + [(64, 256, 256), (4096, 256, 256), (65536, 256, 256),
                                                                   (65536, 1024, 1024), (8, 4096, 4096)]
    for dt in ("float32", "float16", "bfloat16"):
        for m, k, n in shapes:
            a = torch.randn(m, k, device="cuda", dtype=getattr(torch, dt))
            b = torch.randn(k, n, device="cuda", dtype=getattr(torch, dt))
            s = timeit(lambda: a @ b, it=10 if m * k * n > 2 ** 33 else 50)
            out.append({"dtype": dt, "m": m, "k": k, "n": n, "us": round(s * 1e6, 1), "tflops": round(2 * m * k * n / s / 1e12, 3)})
            print(json.dumps(out[-1]), flush=True)
    for m, k, n in [(4096, 4096, 4096), (65536, 256, 256)]:
        try:
            a = torch.randint(-8, 8, (m, k), device="cuda", dtype=torch.int8)
            b = torch.randint(-8, 8, (k, n), device="cuda", dtype=torch.int8)
            s = timeit(lambda: torch._int_mm(a, b), it=10)
            out.append({"dtype": "int8_int_mm", "m": m, "k": k, "n": n, "us": round(s * 1e6, 1), "tops": round(2 * m * k * n / s / 1e12, 3)})
        except Exception as e:  # noqa: BLE001
            out.append({"dtype": "int8_int_mm", "m": m, "k": k, "n": n, "error": str(e)[:200]})
        print(json.dumps(out[-1]), flush=True)
    return out


def bw():
    out = []
    for mb in (1, 4, 16, 32, 64, 96, 128, 256, 512, 1024, 2048):
        n = mb * 2 ** 20 // 4
        x = torch.empty(n, device="cuda")
        y = torch.empty(n, device="cuda")
        x.uniform_()
        s = timeit(lambda: y.copy_(x), it=max(10, 2000 // mb))
        out.append({"op": "copy", "mb_each": mb, "gbps_rw": round(2 * n * 4 / s / 1e9, 1)})
        s = timeit(lambda: x.sum(), it=max(10, 2000 // mb))
        out.append({"op": "sum_read", "mb_each": mb, "gbps": round(n * 4 / s / 1e9, 1)})
        print(json.dumps(out[-2:]), flush=True)
        del x, y
    return out


def launch():
    out = []
    x = torch.zeros(256, device="cuda")

    def chain():
        y = x
        for _ in range(100):
            y = y + 1.0
        return y
    s = timeit(chain, it=50)
    out.append({"mode": "eager", "ops": 100, "us_per_op": round(s * 1e6 / 100, 2)})
    g = torch.cuda.CUDAGraph()
    st = torch.cuda.Stream()
    st.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(st):
        chain()
    torch.cuda.current_stream().wait_stream(st)
    with torch.cuda.graph(g):
        chain()
    s = timeit(g.replay, it=50)
    out.append({"mode": "graph", "ops": 100, "us_per_op": round(s * 1e6 / 100, 2)})
    print(json.dumps(out), flush=True)
    return out


def small():
    out = []
    lin = torch.nn.Linear(256, 768, device="cuda")
    for dt in ("float32", "float16"):
        for bsz in (48, 192, 768, 3072, 12288, 49152):
            xx = torch.randn(bsz, 256, device="cuda")
            ctx = torch.autocast("cuda", dtype=torch.float16, enabled=dt == "float16")

            def f():
                with ctx:
                    return torch.tanh(lin(xx))
            s = timeit(f, it=50)
            out.append({"dtype": dt, "batch_rows": bsz, "us": round(s * 1e6, 1), "tflops": round(2 * bsz * 256 * 768 / s / 1e12, 3)})
            print(json.dumps(out[-1]), flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="gemm,bw,launch,small")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.cuda.set_per_process_memory_fraction(0.6)
    res = {"device": torch.cuda.get_device_name(0), "torch": torch.__version__,
           "props": str(torch.cuda.get_device_properties(0))}
    for k in a.only.split(","):
        res[k] = globals()[k]()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
