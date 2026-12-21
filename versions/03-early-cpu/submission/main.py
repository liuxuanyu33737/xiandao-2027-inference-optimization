"""Prepare official input and packed weights while loading the unchanged HIP model library."""
import ctypes
import os
_queue_pages=None
def main(input_path, output_path, device):
    kind,sep,index=device.partition(":")
    if kind!="cuda" or (sep and int(index)!=0):raise ValueError("single allocated DCU required")
    root=os.path.dirname(os.path.realpath(__file__))
    pre=ctypes.CDLL(os.path.join(root,"lib/libprepare_cpu.so"))
    pre.prep_start.argtypes=[ctypes.c_char_p,ctypes.c_char_p,ctypes.c_uint]
    pre.prep_start.restype=ctypes.c_void_p
    pre.prep_wait.argtypes=[ctypes.c_void_p];pre.prep_wait.restype=ctypes.c_int
    pre.prep_destroy.argtypes=[ctypes.c_void_p];pre.prep_destroy.restype=None
    weights=os.fsencode(os.path.join(root,"weights/model.bin"))
    state=pre.prep_start(os.fsencode(input_path),weights,2)
    if not state:raise RuntimeError("CPU preparation failed")
    try:
        pass
        global _queue_pages
        if _queue_pages is None:
            _queue_pages=ctypes.CDLL(os.path.join(root,"lib/libqueue_prefault.so"),mode=os.RTLD_NOW|os.RTLD_LOCAL|os.RTLD_DEEPBIND)
        lib=ctypes.CDLL(os.path.join(root,"lib/libearly_host.so"))
        fn=lib.run_early;fn.argtypes=[ctypes.c_char_p]*4+[ctypes.c_void_p];fn.restype=ctypes.c_int
        rc=fn(os.fsencode(input_path),os.fsencode(output_path),weights,b"",state)
        if rc:raise RuntimeError("run_early failed: "+str(rc))
    finally:
        pre.prep_destroy(state)
