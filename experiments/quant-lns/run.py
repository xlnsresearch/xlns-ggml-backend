#!/usr/bin/env python3

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.dirname(HERE))
import runlib  # noqa: E402

LLAMA = os.environ.get("LLAMA_ROOT", os.path.join(REPO, "build", "llama.cpp"))
WORK = os.environ.get("WORK_DIR", os.path.join(REPO, "build", "exp-quant"))
MODELS_DIR = os.environ.get("MODELS_DIR", os.path.join(REPO, "build", "models"))

MODELS = {
    "smollm2": "SmolLM2-135M-Instruct",
    "qwen05": "Qwen2.5-0.5B-Instruct",
}
QUANTS = ["F16", "Q8_0", "Q4_K_M"]
CONFIGS = [
    ("native", "ref", None),
    ("base", "lns-base", "cuda16"),
    ("monte", "lns-monte", "cuda16"),
    ("lpvip", "lns-lpvip", "cuda16"),
    ("sum32", "lns-sum32", "cuda16"),
    ("xlns32", "lns-base", "cuda32"),
]


def probe(tree):
    exe = os.path.join(WORK, f"quant-probe-{tree}")
    src = os.path.join(HERE, "quant-probe.cpp")
    lib = os.path.join(LLAMA, f"build-{tree}", "bin")
    if not os.path.exists(os.path.join(lib, "libllama.so")):
        raise SystemExit(f"{lib} is missing: build the trees first (./setup.sh --cuda, or this experiment's run.sh)")
    if not (os.path.exists(exe) and os.path.getmtime(exe) > os.path.getmtime(src)):
        runlib.run(["g++", "-O2", "-std=c++17", "-I", os.path.join(LLAMA, "include"), "-I", os.path.join(LLAMA, "ggml", "include"),
                    src, "-o", exe + ".part", "-L", lib, "-lllama", "-lggml", "-lggml-base", f"-Wl,-rpath,{lib}"], check=True)
        runlib.publish(exe + ".part", exe)
    return exe


def quantize_bin():
    exe = os.path.join(LLAMA, "build-ref", "bin", "llama-quantize")
    if not os.path.exists(exe):
        runlib.run(["cmake", "--build", os.path.join(LLAMA, "build-ref"), "--target", "llama-quantize",
                    "-j", os.environ.get("JOBS", "4")], stdout=False, check=True)
    return exe


def gguf(name, fmt):
    return os.path.join(MODELS_DIR, f"{name}-{fmt}.gguf")


def quantize(src, dst, fmt, requant=False):
    tmp = dst + ".part"
    runlib.remove(tmp)
    cmd = [quantize_bin()] + (["--allow-requantize"] if requant else []) + [src, tmp, fmt]
    runlib.run(cmd, stdout=False, check=True)
    runlib.publish(tmp, dst)


def prepare(name, quants):
    f16 = gguf(name, "F16")
    if not os.path.exists(f16):
        raise SystemExit(f"{f16} is missing: run experiments/quant-lns/download.sh")
    for fmt in quants:
        if fmt != "F16" and not os.path.exists(gguf(name, fmt)):
            print(f"  quantizing {name} to {fmt}", flush=True)
            quantize(f16, gguf(name, fmt), fmt)


def reference(name, fmt, prompts):
    ref = os.path.join(WORK, f"{name}-{fmt}.f32-logits.bin")
    if os.path.exists(ref):
        return ref
    print(f"  F32 reference on {fmt} weights", flush=True)
    tmp = os.path.join(WORK, f"{name}-{fmt}-dequant-F32.gguf")
    quantize(gguf(name, fmt), tmp, "F32", requant=True)
    try:
        runlib.run([probe("ref"), tmp, prompts, os.path.join(WORK, "ref.json"), "--save", ref + ".part"],
                   stdout=False, check=True)
        runlib.publish(ref + ".part", ref)
    finally:
        runlib.remove(tmp)
    return ref


def main():
    ap = argparse.ArgumentParser(description="Weight quantization x LNS arithmetic: quadrature, compounding or cancellation")
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--quants", default=",".join(QUANTS))
    ap.add_argument("--prompts", default=os.path.join(HERE, "prompts.txt"))
    args = ap.parse_args()
    os.makedirs(WORK, exist_ok=True)
    quants = args.quants.split(",")
    runlib.on_cleanup(lambda: runlib.remove(os.path.join(WORK, "*.part"), os.path.join(WORK, "*-dequant-F32.gguf*"),
                                            os.path.join(WORK, "*.json"), os.path.join(MODELS_DIR, "*.part")))
    for key in args.models.split(","):
        name = MODELS[key]
        print(f"==> {name}", flush=True)
        prepare(name, quants)
        out_dir = os.path.join(HERE, "results", name)
        os.makedirs(out_dir, exist_ok=True)
        jsonl = os.path.join(out_dir, "runs.jsonl")
        done = {r["id"] for r in runlib.load_jsonl(jsonl)}
        truth = reference(name, "F16", args.prompts)
        for fmt in quants:
            if all(f"{fmt}/{c}" in done for c, _, _ in CONFIGS):
                continue
            ref = reference(name, fmt, args.prompts)
            for cname, tree, backend in CONFIGS:
                rid = f"{fmt}/{cname}"
                if rid in done:
                    continue
                env = {k: v for k, v in os.environ.items() if k not in ("GGML_LNS_BACKEND", "LNS_ENABLE_OPS", "LNS_DISABLE_OPS")}
                if backend:
                    env["GGML_LNS_BACKEND"] = backend
                out = os.path.join(WORK, "last.json")
                runlib.remove(out)
                t0 = time.time()
                p = runlib.run([probe(tree), gguf(name, fmt), args.prompts, out, "--ref", truth, "--ref2", ref],
                               env=env, stdout=False)
                if p.returncode != 0:
                    sys.stderr.write(p.stderr[-3000:])
                    raise SystemExit(f"run {rid} failed")
                with open(out) as f:
                    r = json.load(f)
                r.update(id=rid, quant=fmt, config=cname, seconds=round(time.time() - t0, 2))
                runlib.append_jsonl(jsonl, r)
                print(f"  {rid:16s} rel q={r['rel_quant']:.4f} lns={r['rel_lns']:.4f} total={r['rel_total']:.4f} "
                      f"cos={r['cos_quant_lns']:+.3f} kl={r['kl_total']:.4f} ({r['seconds']}s)", flush=True)


if __name__ == "__main__":
    runlib.main(main)
