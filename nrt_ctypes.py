"""nrt_ctypes.py -- the few libnrt C calls this reproduction needs, through ctypes."""
import ctypes

LIBNRT = "/opt/aws/neuron/lib/libnrt.so.1"
STATUS = {0: "NRT_SUCCESS", 1: "NRT_FAILURE", 2: "NRT_INVALID", 3: "NRT_INVALID_HANDLE", 4: "NRT_RESOURCE",
          5: "NRT_TIMEOUT", 6: "NRT_HW_ERROR", 7: "NRT_QUEUE_FULL"}
DEVICE, HOST = 0, 1          # nrt_tensor_placement_t


def lib():
    L = ctypes.CDLL(LIBNRT, mode=ctypes.RTLD_GLOBAL)
    vp, sz, ci = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int
    PP = ctypes.POINTER(vp)
    sigs = {"nrt_init": [ci, ctypes.c_char_p, ctypes.c_char_p],
            "nrt_load": [vp, sz, ctypes.c_int32, ctypes.c_int32, PP],
            "nrt_tensor_allocate": [ci, ci, sz, ctypes.c_char_p, PP],
            "nrt_tensor_write": [vp, vp, sz, sz], "nrt_tensor_read": [vp, vp, sz, sz],
            "nrt_allocate_tensor_set": [PP], "nrt_add_tensor_to_tensor_set": [vp, ctypes.c_char_p, vp],
            "nrt_execute": [vp, vp, vp], "nrt_execute_repeat": [vp, vp, vp, ci]}
    for name, argtypes in sigs.items():
        getattr(L, name).argtypes, getattr(L, name).restype = argtypes, ci
    return L


def name(status):
    return f"{status} ({STATUS.get(status, '?')})"


def check(status, what):
    if status != 0:
        raise RuntimeError(f"{what}: status {name(status)}")


def init(L):
    check(L.nrt_init(1, b"", b""), "nrt_init")            # 1 = NRT_FRAMEWORK_TYPE_NO_FW


def load(L, neff, core=0):
    blob = open(neff, "rb").read()
    m = ctypes.c_void_p()
    check(L.nrt_load(blob, len(blob), core, 1, ctypes.byref(m)), "nrt_load")
    return m


def tensor(L, nbytes, label, placement=DEVICE, core=0):
    t = ctypes.c_void_p()
    st = L.nrt_tensor_allocate(placement, core, nbytes, label.encode(), ctypes.byref(t))
    return st, t


def tensor_set(L, pairs):
    s = ctypes.c_void_p()
    check(L.nrt_allocate_tensor_set(ctypes.byref(s)), "nrt_allocate_tensor_set")
    for n, t in pairs:
        check(L.nrt_add_tensor_to_tensor_set(s, n.encode(), t), "nrt_add_tensor_to_tensor_set " + n)
    return s
