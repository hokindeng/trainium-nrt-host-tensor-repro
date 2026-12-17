# NRT_TENSOR_PLACEMENT_HOST: tensor allocation fails with NRT_RESOURCE

**Area:** runtime · **Status:** reproduces on the latest Neuron releases (2026-12-17) · **Run time:** under a minute

`nrt_tensor_allocate(NRT_TENSOR_PLACEMENT_HOST, core 0, 8 KiB)` fails with `NRT_RESOURCE` (4) and the log line `Can not allocate tensor ... on Host for NC:0`. The same call with `NRT_TENSOR_PLACEMENT_DEVICE` works, and the model runs.

## Expected

Host placement works as the public enum suggests, or the header documents when it is unavailable and returns a status that says so.

## Why it matters

Zero-copy host input/output paths described by the API cannot be used, and the status code ("failed to allocate a resource") points the wrong way.

## Run

Needs a trn2 instance; uses one NeuronCore.

```bash
pip install --extra-index-url https://pip.repos.neuron.amazonaws.com \
    nki==0.8.0 neuronx-cc==2.29.16866.0 nrtpy==2.36.8 numpy
python run.py
```

The last line is `VERDICT: REPRODUCED` or `VERDICT: NOT REPRODUCED`. To pick a core: `NEURON_RT_VISIBLE_CORES=3 python run.py`.

Files: `run.py` (the kernel and the check), `trn.py` nrt_ctypes.py (small helpers: compile once, run in `nki.simulate`, in the compiled-program simulation and on the device). `trn.py` uses private names of nki 0.8.0 to compile without executing; it is the only file to adapt on another release.

## Output on trn2

```text
model inputs/outputs in host-placed tensors
[DEVICE] nrt_tensor_allocate x2           -> 0 (NRT_SUCCESS), 0 (NRT_SUCCESS)
[DEVICE] nrt_tensor_write                 -> 0 (NRT_SUCCESS)
[DEVICE] nrt_execute                      -> 0 (NRT_SUCCESS), output[0,0] = 1.0 (expected 1.0)
[HOST] nrt_tensor_allocate x2           -> 4 (NRT_RESOURCE), 4 (NRT_RESOURCE)

VERDICT: REPRODUCED -- device placement works, host placement fails with 4 (NRT_RESOURCE)
```

Full log: [`results/2026-12-17_trn2.log`](results/2026-12-17_trn2.log).

## Environment

| | |
|---|---|
| Instance | trn2.48xlarge, one NeuronCore, `NEURON_LOGICAL_NC_CONFIG=1` (also seen on trn2.3xlarge, 2026-12-10) |
| OS / driver | Ubuntu 24.04.5, aws-neuronx-dkms 2.32.6.0 |
| Packages | nki 0.8.0, neuronx-cc 2.29.16866.0, nrtpy 2.36.8, libnrt 2.36.8, numpy 2.5.5, Python 3.12.3 |

These are the newest releases on pip.repos.neuron.amazonaws.com as of 2026-12-17.

## Context

Found while writing numerical NKI kernels for Trainium2. Reported to the AWS Neuron team.

Author: Hokin Deng <hokinxqdeng@gmail.com> · License: Apache-2.0
