#!/usr/bin/env python3
"""A tensor allocated with NRT_TENSOR_PLACEMENT_HOST cannot be used as a model input or output:
the call fails with NRT_RESOURCE (4), while the same code with NRT_TENSOR_PLACEMENT_DEVICE works.

    python run.py            # needs a trn2 instance (one NeuronCore)
"""
import sys
import numpy as np
import trn
import nrt_ctypes as C
import nki
import nki.isa as nisa
import nki.language as nl

P, F = 128, 16


@nki.jit
def add_one(x):
    out = nl.ndarray(x.shape, nl.float32, buffer=nl.shared_hbm)
    t = nl.ndarray(x.shape, nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=t, src=x)
    nisa.tensor_scalar(dst=t, data=t, op0=nl.add, operand0=1.0)
    nisa.dma_copy(dst=out, src=t)
    return out


def attempt(L, model, in_name, out_name, x, placement):
    label = "DEVICE" if placement == C.DEVICE else "HOST"
    st_a, a = C.tensor(L, x.nbytes, "x_" + label, placement)
    st_b, b = C.tensor(L, x.nbytes, "y_" + label, placement)
    print(f"[{label}] nrt_tensor_allocate x2           -> {C.name(st_a)}, {C.name(st_b)}")
    if st_a or st_b:
        return st_a or st_b
    print(f"[{label}] nrt_tensor_write                 -> {C.name(L.nrt_tensor_write(a, x.ctypes.data, 0, x.nbytes))}")
    ins, outs = C.tensor_set(L, [(in_name, a)]), C.tensor_set(L, [(out_name, b)])
    st = L.nrt_execute(model, ins, outs)
    y = np.full_like(x, np.nan)
    L.nrt_tensor_read(b, y.ctypes.data, 0, y.nbytes)
    print(f"[{label}] nrt_execute                      -> {C.name(st)}, output[0,0] = {y[0, 0]} (expected 1.0)")
    return st


def main():
    trn.header("model inputs/outputs in host-placed tensors")
    x = np.zeros((P, F), np.float32)
    neff, _ = trn.compile_trn2(add_one, x)
    io = trn.neff_io(neff)
    (in_name,), (out_name,) = list(io["inputs"]), list(io["outputs"])
    L = C.lib()
    C.init(L)
    model = C.load(L, neff)
    dev = attempt(L, model, in_name, out_name, x, C.DEVICE)
    host = attempt(L, model, in_name, out_name, x, C.HOST)
    return trn.verdict(dev == 0 and host != 0, f"device placement works, host placement fails with {C.name(host)}")


if __name__ == "__main__":
    sys.exit(main())
