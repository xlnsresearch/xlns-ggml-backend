#!/usr/bin/env python3

import argparse
import glob
import hashlib
import json
import os
import shutil
import sys
import time
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.dirname(HERE))
import runlib  # noqa: E402

LLAMA = os.environ.get("LLAMA_ROOT", os.path.join(REPO, "build", "llama.cpp"))
WORK = os.environ.get("WORK_DIR", os.path.join(REPO, "build", "exp-acc"))
XLNSCPP = os.path.join(REPO, "xlnscpp")
XLNSCUDA = os.path.join(REPO, "xlnscuda")
OPS = os.path.join(REPO, "experiments", "op-sensitivity")
KERNEL = os.path.join(LLAMA, "ggml", "src", "ggml-lnscuda", "lns-cuda-xlns16.cu")
TREE = os.path.join(WORK, "tree")
TABLES = ["truncated", "rounded"]
WIDE = [9, 11, 13, 15, 23]
NEAREST = [9, 11, 13]
FLOATS = {"f32": (32, 23), "bf16-F7": (16, 7), "bf16-F11": (16, 11), "bf16-F13": (16, 13), "bf16-F23": (16, 23)}
WIKITEXT = os.environ.get("WIKITEXT_ZIP", os.path.join(REPO, "build", "models", "wikitext-2-raw-v1.zip"))
WINDOW = 512
WINDOWS = 24
BLOCK = 4
REDUCTIONS = ["MUL_MAT", "SOFT_MAX", "RMS_NORM"]
JOBS = os.environ.get("JOBS", "4")
KERNEL_JOBS = os.environ.get("KERNEL_JOBS", "3")
ENV_KEYS = ("LNS_ENABLE_OPS", "LNS_DISABLE_OPS", "LNS16_SUM_POLICY", "GGML_LNS_BACKEND", "LD_LIBRARY_PATH")

EDITS = [
    ('#include "xlns32.cpp"        //', '#include ACC_HDR\n#include "xlns32.cpp"        //'),
    ("return ((xlns32) v) << 16; }", "return ((xlns32) v) << (ACC_F - 7); }"),
    ("((xlns32) t) << 16)", "((xlns32) t) << (ACC_F - 7))"),
    ("(xlns32) 0x7FFF8000u", "(xlns32) (xlns32_logmask + 1u - (1u << (ACC_F - 8)))"),
    ("(s >> 16) | xlns16_logmask", "(s >> (ACC_F - 7)) | xlns16_logmask"),
    ('#include "xlns32d.cu"', '#include "xlns32d.cu"\n#ifdef ACC_NEAREST\n#include "nearest-add.h"\n#define ACC_ADD nearest_add\n'
     '#else\n#define ACC_ADD xlns32d_add\n#endif'),
    ("return xlns32d_add(a, ", "return ACC_ADD(a, "),
    ("(s + 0x8000u) >> 16", "(s + (1u << (ACC_F - 8))) >> (ACC_F - 7)"),
]


def snapshot(table):
    return os.path.join(WORK, table)


def lib_dir(table, f):
    return os.path.join(snapshot(table), "bin" if f == 7 else f"bin-F{f}")


def float_dir(name):
    return os.path.join(snapshot("rounded"), f"bin-{name}")


def nearest_dir(f):
    return os.path.join(snapshot("rounded"), f"bin-F{f}-nearest")


def xlnscpp_dir(table):
    return XLNSCPP if table == "truncated" else os.path.join(WORK, "xlnscpp-rounded")


def write_kernel():
    with open(KERNEL) as fh:
        text = fh.read()
    for old, new in EDITS:
        if text.count(old) != 1:
            raise SystemExit(f"{KERNEL}: expected exactly one '{old}'; update EDITS in run.py")
        text = text.replace(old, new)
    path = os.path.join(WORK, "accumulator.cu")
    with open(path, "w") as fh:
        fh.write(text)
    return path


def build_tables():
    dst = xlnscpp_dir("rounded")
    if os.path.exists(os.path.join(dst, ".done")):
        return
    runlib.remove(dst)
    shutil.copytree(XLNSCPP, dst, ignore=shutil.ignore_patterns(".git"))
    name = "xlns16revcvtbl.h"
    p = runlib.run([sys.executable, os.path.join(HERE, "round-table.py"), os.path.join(XLNSCPP, name), os.path.join(dst, name)],
                   check=True)
    print(p.stdout, end="", flush=True)
    open(os.path.join(dst, ".done"), "w").close()


def host_compiler():
    with open(os.path.join(LLAMA, "build-lns-base", "CMakeCache.txt")) as fh:
        for line in fh:
            if line.startswith("CMAKE_CUDA_HOST_COMPILER:"):
                return line.strip().split("=", 1)[1]
    raise SystemExit("build-lns-base has no CMAKE_CUDA_HOST_COMPILER: run ./setup.sh --cuda first")


def build_tree(table):
    out = snapshot(table)
    if os.path.exists(os.path.join(out, ".done")):
        return
    print(f"==> building the backend with the {table} conversion table", flush=True)
    runlib.remove(out)
    off = ["GGML_BLAS", "GGML_METAL", "GGML_CUDA", "GGML_CPU_REPACK", "GGML_LNS16_MONTE_BYLPVIP", "LLAMA_BUILD_TESTS",
           "LLAMA_BUILD_TOOLS", "LLAMA_BUILD_EXAMPLES", "LLAMA_BUILD_SERVER", "LLAMA_BUILD_APP", "LLAMA_BUILD_UI"]
    on = ["GGML_LNS", "GGML_LNS32", "GGML_LNSCUDA", "GGML_LNSCUDA16_MIXED", "CMAKE_SKIP_BUILD_RPATH"]
    runlib.run(["cmake", "-S", LLAMA, "-B", TREE, "-DCMAKE_BUILD_TYPE=Release", "-DGGML_LNS16_SUM=base",
                f"-DXLNSCPP_DIR={xlnscpp_dir(table)}", f"-DXLNSCUDA_DIR={XLNSCUDA}",
                f"-DCMAKE_CUDA_HOST_COMPILER={host_compiler()}"]
               + [f"-D{k}=OFF" for k in off] + [f"-D{k}=ON" for k in on], check=True)
    runlib.run(["cmake", "--build", TREE, "--target", "llama", "-j", JOBS], check=True)
    shutil.copytree(os.path.join(TREE, "bin"), os.path.join(out, "bin"), symlinks=True)
    shutil.copytree(os.path.join(TREE, "ggml", "src", "ggml-lnscuda", "CMakeFiles", "ggml-lnscuda.dir"), os.path.join(out, "obj"))
    open(os.path.join(out, ".done"), "w").close()


def flag(table, name):
    with open(os.path.join(snapshot(table), "obj", "flags.make")) as fh:
        for line in fh:
            if line.startswith(name + " = "):
                return line.split(" = ", 1)[1].strip()
    raise SystemExit(f"{name} not found in flags.make")


def soname_file(directory, name):
    path = os.path.realpath(os.path.join(directory, name))
    if not os.path.isfile(path):
        raise SystemExit(f"{path} is missing")
    return path


def build_variants():
    kernel = write_kernel()
    ccbin = host_compiler()
    rules, targets = [], []
    for table in TABLES:
        obj = os.path.join(snapshot(table), "obj")
        base = lib_dir(table, 7)
        lib = os.path.basename(soname_file(base, "libggml-lnscuda.so"))
        others = [p for p in sorted(glob.glob(os.path.join(obj, "*.o"))) if not p.endswith("lns-cuda-xlns16.cu.o")]
        for f, d, extra in [(f, lib_dir(table, f), "") for f in WIDE] + [(f, nearest_dir(f), " -DACC_NEAREST") for f in NEAREST if table == "rounded"]:
            acc = os.path.join(d, "accumulator.o")
            so = os.path.join(d, lib)
            acc_flags = f"-DACC_F={f} '-DACC_HDR=\"xlns32F{f}.h\"' -I{HERE}{extra}"
            if not os.path.exists(d):
                shutil.copytree(base, d, symlinks=True)
                os.remove(so)
            rules.append(f"{acc}: {kernel} {os.path.join(HERE, 'nearest-add.h')}\n\tnvcc -forward-unknown-to-host-compiler -ccbin={ccbin} {flag(table, 'CUDA_DEFINES')} "
                         f"-DGGML_LNS16_SUM_SUM32 -Dxlns32_alt {acc_flags} -I{os.path.dirname(KERNEL)} "
                         f"--options-file {os.path.join(obj, 'includes_CUDA.rsp')} {flag(table, 'CUDA_FLAGS')} -x cu -c {kernel} -o $@.tmp\n"
                         f"\tmv $@.tmp $@\n")
            rules.append(f"{so}: {acc}\n\tnvcc -ccbin={ccbin} -shared -Xlinker -soname=libggml-lnscuda.so.0 -o $@.tmp {' '.join(others)} {acc} "
                         f"{os.path.join(d, 'libggml-lns.so')} {os.path.join(d, 'libggml-base.so')}\n\tmv $@.tmp $@\n")
            targets.append(so)
    obj = os.path.join(snapshot("rounded"), "obj")
    base = lib_dir("rounded", 7)
    lib = os.path.basename(soname_file(base, "libggml-lnscuda.so"))
    others = [p for p in sorted(glob.glob(os.path.join(obj, "*.o"))) if not p.endswith("lns-cuda-xlns16.cu.o")]
    src = os.path.join(HERE, "float-kernels.cu")
    for name, (bits, f) in FLOATS.items():
        d = float_dir(name)
        acc = os.path.join(d, "accumulator.o")
        so = os.path.join(d, lib)
        if not os.path.exists(d):
            shutil.copytree(base, d, symlinks=True)
            os.remove(so)
        rules.append(f"{acc}: {src} {os.path.join(HERE, 'float-round.h')}\n\tnvcc -forward-unknown-to-host-compiler -ccbin={ccbin} "
                     f"{flag('rounded', 'CUDA_DEFINES')} -DVALUE_BITS={bits} -DACC_F={f} -I{os.path.dirname(KERNEL)} "
                     f"--options-file {os.path.join(obj, 'includes_CUDA.rsp')} {flag('rounded', 'CUDA_FLAGS')} -x cu -c {src} -o $@.tmp\n"
                     f"\tmv $@.tmp $@\n")
        rules.append(f"{so}: {acc}\n\tnvcc -ccbin={ccbin} -shared -Xlinker -soname=libggml-lnscuda.so.0 -o $@.tmp {' '.join(others)} {acc} "
                     f"{os.path.join(d, 'libggml-lns.so')} {os.path.join(d, 'libggml-base.so')}\n\tmv $@.tmp $@\n")
        targets.append(so)
    check_src = os.path.join(HERE, "adder-check.cu")
    for f, suffix, extra in [(f, "", "") for f in WIDE] + [(f, "-nearest", " -DACC_NEAREST") for f in NEAREST]:
        exe = os.path.join(WORK, f"adder-check-F{f}{suffix}")
        rules.append(f"{exe}: {check_src} {os.path.join(HERE, 'nearest-add.h')}\n\tnvcc -ccbin={ccbin} -O2 -w -std=c++14 -DACC_F={f} '-DACC_HDR=\"xlns32F{f}.h\"' "
                     f"-I{HERE}{extra} -I{XLNSCPP} -I{XLNSCUDA} {check_src} -o $@.tmp\n\tmv $@.tmp $@\n")
        targets.append(exe)
    makefile = os.path.join(WORK, "variants.mk")
    with open(makefile, "w") as fh:
        fh.write(f"all: {' '.join(targets)}\n\n" + "\n".join(rules))
    print("==> building the accumulator widths", flush=True)
    runlib.run(["make", "-f", makefile, "-j", KERNEL_JOBS, "all"], check=True)
    built = {f"{table}/F{f}": lib_dir(table, f) for table in TABLES for f in [7] + WIDE}
    built.update({f"nearest/F{f}": nearest_dir(f) for f in NEAREST})
    built.update({name: float_dir(name) for name in FLOATS})
    digests = {}
    for name, d in built.items():
        with open(soname_file(d, "libggml-lnscuda.so"), "rb") as fh:
            h = hashlib.sha256(fh.read()).hexdigest()
        if h in digests:
            raise SystemExit(f"{name} and {digests[h]} are the same library: a build was not applied")
        digests[h] = name


def check_adders(path):
    rows = []
    for name in [f"F{f}" for f in WIDE] + [f"F{f}-nearest" for f in NEAREST]:
        p = runlib.run([os.path.join(WORK, f"adder-check-{name}")])
        if p.returncode != 0:
            raise SystemExit(f"adder {name}: a wrong result or the check failed\n{p.stdout}{p.stderr}")
        rows.append(json.loads(p.stdout))
    print(f"  adders: CPU and GPU agree on {rows[0]['additions']} additions for F = {', '.join(map(str, WIDE))}; "
          f"the nearest adder is never off by more than half a unit for F = {', '.join(map(str, NEAREST))}", flush=True)
    with open(path + ".tmp", "w") as fh:
        fh.write("".join(json.dumps(r) + "\n" for r in rows))
    runlib.publish(path + ".tmp", path)


def build_probes():
    lib = os.path.join(LLAMA, "build-ref", "bin")
    for name, src in (("probe", os.path.join(OPS, "logit-probe.cpp")), ("window-probe", os.path.join(HERE, "window-probe.cpp"))):
        runlib.run(["g++", "-O2", "-std=c++17", "-pthread", "-I", os.path.join(LLAMA, "include"), "-I", os.path.join(LLAMA, "ggml", "include"),
                    src, "-o", os.path.join(WORK, name), "-L", lib, "-lllama", "-lggml", "-lggml-base"], check=True)


def measured_sums(path):
    done = {(r["id"], r["dist"]) for r in runlib.load_jsonl(path)}
    variants = [(f"lns-F{f}", lib_dir("rounded", f)) for f in [7] + WIDE] + [(name, float_dir(name)) for name in ("bf16-F7", "bf16-F13")]
    variants += [(f"nearest-F{f}", nearest_dir(f)) for f in NEAREST]
    todo = [(rid, lib, dist) for rid, lib in variants for dist in ("positive", "signed") if (rid, dist) not in done]
    if not todo:
        return
    exe = os.path.join(WORK, "dot-bench")
    ref = os.path.join(LLAMA, "build-ref", "bin")
    runlib.run(["g++", "-O2", "-std=c++17", "-I", os.path.join(LLAMA, "include"), "-I", os.path.join(LLAMA, "ggml", "include"),
                os.path.join(REPO, "experiments", "dot-product-scaling", "dot-bench.cpp"), "-o", exe, "-L", ref,
                "-lllama", "-lggml", "-lggml-base"], check=True)
    for rid, lib, dist in todo:
        env = {k: v for k, v in os.environ.items() if k not in ENV_KEYS}
        env.update(LD_LIBRARY_PATH=lib, GGML_LNS_BACKEND="cuda16")
        p = runlib.run([exe, "synth", "--device", "LNSCUDA16", "--dist", dist, "--kmax", "65536", "--outputs", "1024"], env=env)
        rows = [json.loads(line) for line in p.stdout.splitlines() if line.startswith("{")]
        if p.returncode != 0 or [r["K"] for r in rows] != [16 << i for i in range(13)]:
            sys.stderr.write(p.stderr[-3000:])
            raise SystemExit(f"dot-bench failed for {rid} {dist}")
        runlib.append_jsonl_many(path, [dict(r, id=rid) for r in rows])
    print(f"  sums of 16 to 65536 terms measured on the backend for {len(todo)} cases", flush=True)


def length_rule(path):
    if os.path.exists(path):
        return
    exe = os.path.join(WORK, "length-rule")
    runlib.run(["g++", "-O2", "-std=c++17", "-pthread", os.path.join(HERE, "length-rule.cpp"), "-o", exe], check=True)
    p = runlib.run([exe], check=True)
    with open(path + ".tmp", "w") as fh:
        fh.write(p.stdout)
    runlib.publish(path + ".tmp", path)
    print("  length rule: simulated", flush=True)


def probe(lib, model, extra, env=None):
    e = {k: v for k, v in os.environ.items() if k not in ENV_KEYS}
    e.update(env or {})
    e["LD_LIBRARY_PATH"] = lib
    out = os.path.join(WORK, "last.json")
    runlib.remove(out)
    p = runlib.run([os.path.join(WORK, "probe"), model, os.path.join(OPS, "prompts.txt"), out] + extra, env=e, stdout=False)
    if p.returncode != 0:
        sys.stderr.write(p.stderr[-3000:])
        raise SystemExit("the probe failed")
    if env and "LNS16_SUM_POLICY" in env and "LNS16_SUM_POLICY with 1 rules" not in p.stderr:
        raise SystemExit("LNS16_SUM_POLICY was not acknowledged by the backend")
    with open(out) as fh:
        return json.load(fh)


def reference(name, model):
    ref = os.path.join(WORK, f"{name}.f32-logits.bin")
    if os.path.exists(ref):
        return ref
    print("  F32 reference on the dequantized weights", flush=True)
    quantize = os.path.join(LLAMA, "build-ref", "bin", "llama-quantize")
    if not os.path.exists(quantize):
        runlib.run(["cmake", "--build", os.path.join(LLAMA, "build-ref"), "--target", "llama-quantize", "-j", JOBS], check=True)
    f32 = os.path.join(WORK, f"{name}-dequant-F32.gguf")
    try:
        runlib.run([quantize, "--allow-requantize", model, f32, "F32"], stdout=False, check=True)
        probe(os.path.join(LLAMA, "build-ref", "bin"), f32, ["--save", ref + ".part"])
        runlib.publish(ref + ".part", ref)
    finally:
        runlib.remove(f32)
    return ref


def check_stock(model):
    cuda = {"GGML_LNS_BACKEND": "cuda16"}
    logits = os.path.join(WORK, "stock.part")
    for f, tree in ((7, "build-lns-base"), (23, "build-lns-sum32")):
        probe(os.path.join(LLAMA, tree, "bin"), model, ["--save", logits], cuda)
        r = probe(lib_dir("truncated", f), model, ["--ref", logits], cuda)
        runlib.remove(logits)
        if r["logit_rel"] != 0:
            raise SystemExit(f"F={f} with the stock table differs from {tree}: relative logit error {r['logit_rel']}")
        print(f"  F={f} with the stock table is bit-identical to {tree}", flush=True)


def configs():
    for table in TABLES:
        for f in [7] + WIDE:
            yield f"{table}/F{f}", table, f, {}
        yield f"{table}/F7-rms_norm-F23", table, 7, {"LNS16_SUM_POLICY": "RMS_NORM=sum32"}


def wikitext():
    path = os.path.join(WORK, "wiki.test.raw")
    if not os.path.exists(path):
        with zipfile.ZipFile(WIKITEXT) as z, open(path + ".part", "wb") as fh:
            fh.write(z.read("wikitext-2-raw/wiki.test.raw"))
        runlib.publish(path + ".part", path)
    return path


def wiki_configs():
    for f in [7] + WIDE:
        yield f"rounded/F{f}", lib_dir("rounded", f), {}
    for f in NEAREST:
        yield f"nearest/F{f}", nearest_dir(f), {}
    for op in REDUCTIONS:
        yield f"rounded/F7-{op.lower()}-F23", lib_dir("rounded", 7), {"LNS16_SUM_POLICY": f"{op}=sum32"}
    for f in (7, 13):
        yield f"truncated/F{f}", lib_dir("truncated", f), {}
    for name in FLOATS:
        if name != "f32":
            yield name, float_dir(name), {}


def run_windows(lib, model, first, mode, logits, extra=None):
    env = {k: v for k, v in os.environ.items() if k not in ENV_KEYS}
    env.update(extra or {}, LD_LIBRARY_PATH=lib, GGML_LNS_BACKEND="cuda16")
    out = os.path.join(WORK, "windows.part")
    p = runlib.run([os.path.join(WORK, "window-probe"), model, wikitext(), out, str(WINDOW), str(WINDOWS), str(first), str(BLOCK),
                    mode, logits], env=env, stdout=False)
    if p.returncode != 0:
        sys.stderr.write(p.stderr[-3000:])
        raise SystemExit("the window probe failed")
    if extra and "LNS16_SUM_POLICY with 1 rules" not in p.stderr:
        raise SystemExit("LNS16_SUM_POLICY was not acknowledged by the backend")
    rows = runlib.load_jsonl(out)
    if any(r["kl"] > 10 for r in rows):
        raise SystemExit("KL above 10 nats: the arithmetic of this configuration is broken")
    return rows


def run_wikitext(model, path):
    done = {(r["id"], r["window"]) for r in runlib.load_jsonl(path)}
    logits = os.path.join(WORK, "windows-ref.part")
    for first in range(0, WINDOWS, BLOCK):
        block = range(first, first + BLOCK)
        todo = [c for c in wiki_configs() if any((c[0], w) not in done for w in block)]
        if not todo:
            continue
        t0 = time.time()
        run_windows(float_dir("f32"), model, first, "--save", logits)
        for rid, lib, extra in todo:
            rows = run_windows(lib, model, first, "--ref", logits, extra)
            if [r["window"] for r in rows] != list(block):
                raise SystemExit(f"{rid}: windows {first}..{first + BLOCK - 1} are incomplete")
            runlib.append_jsonl_many(path, [dict(r, id=rid) for r in rows if (rid, r["window"]) not in done])
        runlib.remove(logits)
        print(f"  windows {first} to {first + BLOCK - 1} of {WINDOWS}: {len(todo)} configurations ({time.time() - t0:.0f}s)", flush=True)


def check_reference(name, model, ref, path):
    if any(r["model"] == name for r in runlib.load_jsonl(path)):
        return
    r = probe(float_dir("f32"), model, ["--ref", ref], {"GGML_LNS_BACKEND": "cuda16"})
    if r["kl"] > 1e-4:
        raise SystemExit(f"the F32 kernels do not reproduce the CPU reference: KL {r['kl']}")
    runlib.append_jsonl(path, dict(r, model=name))
    print(f"  F32 kernels against the CPU reference: kl={r['kl']:.2e} top1={r['top1']:.3f} logit_rel={r['logit_rel']:.2e}", flush=True)


def main():
    ap = argparse.ArgumentParser(description="How many fraction bits does the LNS accumulator need when everything else is xlns16?")
    ap.add_argument("-m", "--model", action="append", required=True)
    args = ap.parse_args()
    os.makedirs(WORK, exist_ok=True)
    results = os.path.join(HERE, "results")
    os.makedirs(results, exist_ok=True)
    runlib.on_cleanup(lambda: runlib.remove(os.path.join(WORK, "*.part"), os.path.join(WORK, "*-dequant-F32.gguf*"),
                                            os.path.join(WORK, "last.json")))
    build_tables()
    for table in TABLES:
        build_tree(table)
    build_variants()
    check_adders(os.path.join(results, "adders.jsonl"))
    build_probes()
    length_rule(os.path.join(results, "length-rule.jsonl"))
    measured_sums(os.path.join(results, "sums.jsonl"))
    check_stock(args.model[0])
    for model in args.model:
        name = os.path.basename(model)[:-len(".gguf")]
        print(f"==> {name}", flush=True)
        out_dir = os.path.join(results, name)
        os.makedirs(out_dir, exist_ok=True)
        jsonl = os.path.join(out_dir, "runs.jsonl")
        done = {r["id"] for r in runlib.load_jsonl(jsonl)}
        todo = [c for c in configs() if c[0] not in done]
        checked = os.path.join(results, "reference.jsonl")
        if todo or not any(r["model"] == name for r in runlib.load_jsonl(checked)):
            ref = reference(name, model)
            check_reference(name, model, ref, checked)
        for rid, table, f, env in todo:
            t0 = time.time()
            r = probe(lib_dir(table, f), model, ["--ref", ref], dict(env, GGML_LNS_BACKEND="cuda16"))
            r.update(id=rid, table=table, F=f, policy=env.get("LNS16_SUM_POLICY", ""), seconds=round(time.time() - t0, 2))
            runlib.append_jsonl(jsonl, r)
            print(f"  {rid:28s} kl={r['kl']:.5f} top1={r['top1']:.3f} ppl={r['ppl']:.3f} "
                  f"({100 * (r['ppl'] / r['ppl_ref'] - 1):+.2f}%) ({r['seconds']}s)", flush=True)
        run_wikitext(model, os.path.join(out_dir, "wikitext.jsonl"))


if __name__ == "__main__":
    runlib.main(main)
