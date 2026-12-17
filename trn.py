"""trn.py -- small helpers shared by this reproduction (copied verbatim into each repo).

Three ways to run one NKI kernel on the same inputs:

    simulate(kernel, *args)              nki.simulate, the NumPy interpreter shipped with nki
    compile_trn2(kernel, *args, ...)     compile for trn2; optionally run the compiler-side
                                         simulation of the compiled program
    Device(core).run(neff, inputs)       load the NEFF on one NeuronCore and execute it (nrtpy)

compile_trn2 drives the same internal steps nki.execute() uses and stops before the hardware,
so the NEFF can be loaded once and launched directly. It uses private names of nki 0.8.0; on
another release, adjust this file only.
"""
from __future__ import annotations

import ctypes
import io
import json
import os
import platform
import re
import sys
import tarfile
import tempfile
from dataclasses import replace

os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "1")
os.environ.setdefault("NKI_LNC1_SHARED_HBM", "0")

import numpy as np  # noqa: E402

LIBNRT = "/opt/aws/neuron/lib/libnrt.so.1"


def versions() -> dict:
    out = {"python": platform.python_version(), "numpy": np.__version__}
    from importlib import metadata
    for pkg in ("nki", "neuronx-cc", "nrtpy"):
        try:
            out[pkg] = metadata.version(pkg)
        except Exception:
            out[pkg] = "not installed"
    try:
        out["libnrt"] = os.path.basename(os.path.realpath(LIBNRT))
    except Exception:
        pass
    return out


def header(title: str):
    print("=" * 78)
    print(title)
    print("versions:", json.dumps(versions()))
    print("=" * 78)


def verdict(reproduced: bool, detail: str = ""):
    print()
    print("VERDICT: " + ("REPRODUCED" if reproduced else "NOT REPRODUCED") + (f" -- {detail}" if detail else ""))
    return 0


def simulate(kernel, *args):
    import nki
    return nki.simulate(kernel)(*[np.array(a, copy=True) for a in args])


def compile_trn2(kernel, *args, artifacts_dir=None, simulate_compiled=False):
    """Compile `kernel` for trn2. Returns (neff_path, outputs of the compiled-program simulation or None)."""
    from nki._standalone.execute import _resolve_framework_and_get_kernel_frontend
    from nki.compiler.driver import _build_nki_return_value, _compile_bir_to_neff, _tensor_inputs
    from nki.compiler.ncc_driver import copy_to_outputs
    from nki.framework.compiled import compile_kernel_to_nir

    bindir = os.path.dirname(os.path.abspath(sys.executable))
    if bindir not in os.environ.get("PATH", "").split(os.pathsep):
        os.environ["PATH"] = bindir + os.pathsep + os.environ.get("PATH", "")
    art = artifacts_dir or tempfile.mkdtemp(prefix="nki_")
    os.makedirs(art, exist_ok=True)
    k, frontend = _resolve_framework_and_get_kernel_frontend(kernel, sys._getframe(1), *args)
    inputs = k._bind_args(args, {})
    opts = replace(k._compile_opts(), artifacts_dir=art, output_path=os.path.join(art, "kernel.neff"),
                   enable_simulation=simulate_compiled)
    nir = compile_kernel_to_nir(k, inputs=inputs, compile_opts=opts, frontend=frontend, enable_cache=False)
    compiled = _compile_bir_to_neff(nir, opts, _tensor_inputs(inputs))
    outs = None
    if simulate_compiled:
        arrays = compiled.prepare_outputs()
        copy_to_outputs(compiled.birsim_outputs, compiled.output_specs, arrays)
        outs = _build_nki_return_value(compiled, arrays)
    neff = None
    for root, _, files in os.walk(art):
        for f in files:
            if f.endswith(".neff"):
                neff = os.path.join(root, f)
    if neff is None:
        raise RuntimeError("no NEFF produced; see log-neuron-cc.txt in " + art)
    return neff, outs


def instruction_counts(artifacts_dir: str) -> dict:
    """{opcode: count} from sg00/instruction_stats.txt of a finished compile."""
    path = None
    for root, _, files in os.walk(artifacts_dir):
        if "instruction_stats.txt" in files:
            path = os.path.join(root, "instruction_stats.txt")
    out = {}
    if path:
        for line in open(path, encoding="utf-8"):
            cells = [c.strip() for c in re.split(r"[|\u2502]", line) if c.strip()]
            if len(cells) == 2 and cells[1].isdigit():
                out[cells[0]] = int(cells[1])
    return out


def neff_io(neff: str) -> dict:
    """Input and output names, shapes and dtypes, read from the NEFF's own metadata."""
    raw = open(neff, "rb").read()
    tar = tarfile.open(fileobj=io.BytesIO(raw[1024:]), mode="r:*")
    meta = next(json.load(tar.extractfile(m)) for m in tar.getmembers() if os.path.basename(m.name) == "neff.json")
    shapes, dtypes, row = meta["attrs"]["shape"][1], meta["attrs"]["dltype"][1], meta["node_row_ptr"]
    inputs = {n["name"]: (tuple(shapes[row[i]]), dtypes[row[i]]) for i, n in enumerate(meta["nodes"]) if n["op"] == "null"}
    outputs = {}
    for h in meta["heads"]:
        idx = row[h[0]] + h[1]
        outputs[meta["nodes"][h[0]]["output_names"][h[1]]] = (tuple(shapes[idx]), dtypes[idx])
    return {"inputs": inputs, "outputs": outputs}


class Device:
    """One NeuronCore through the runtime's Python binding (nrtpy). Starting it takes ~10 s, once per process."""

    def __init__(self, core: int = 0):
        ctypes.CDLL(LIBNRT, mode=ctypes.RTLD_GLOBAL)
        import nrtpy
        self.rt, self.s, self.core, self.keep = nrtpy, nrtpy.get_nrtpy_singleton(), core, []

    def tensor(self, name, array):
        t = self.rt.NrtpyTensor.from_numpy(np.ascontiguousarray(array), name, core_id=self.core)
        self.keep.append(t)
        return t

    def load(self, neff):
        m = self.rt.NrtpyModel.load_from_neff(neff, core_id=self.core)
        self.keep.append(m)
        return m

    def read(self, t, shape, dtype):
        out = np.empty(shape, dtype)
        self.s.tensor_read_to_pybuffer(t.tensor_ref, out.reshape(-1))
        return out

    def run(self, neff, inputs: dict, model=None, fill=np.nan):
        """Launch once. inputs: {argument name: array}. Outputs are pre-filled with `fill`.
        Returns {output name: array}."""
        io_ = neff_io(neff)
        model = model or self.load(neff)
        ins = {n: self.tensor(n, inputs[n]).tensor_ref for n in io_["inputs"]}
        outs, keep = {}, {}
        for n, (shape, dt) in io_["outputs"].items():
            dtype = np.dtype(dt)
            init = np.full(shape, fill if dtype.kind == "f" else 0, dtype)
            keep[n] = (self.tensor(n, init), shape, dtype)
            outs[n] = keep[n][0].tensor_ref
        self.s.execute(model.model_ref, ins, outs)
        return {n: self.read(t, shape, dtype) for n, (t, shape, dtype) in keep.items()}


def ulp_diff(a, b):
    """Distance in float32 units in the last place, elementwise (NaN/Inf pairs give 0)."""
    a = np.asarray(a, np.float32)
    b = np.asarray(b, np.float32)
    ia, ib = (v.view(np.int32).astype(np.int64) for v in (a, b))
    ia, ib = (np.where(v < 0, -(v & 0x7FFFFFFF), v) for v in (ia, ib))
    fin = np.isfinite(a) & np.isfinite(b)
    return np.where(fin, np.abs(ia - ib), 0)


def core_from_env(default=0):
    """NEURON_RT_VISIBLE_CORES restricts what the process sees; the first visible core is index 0."""
    return default
