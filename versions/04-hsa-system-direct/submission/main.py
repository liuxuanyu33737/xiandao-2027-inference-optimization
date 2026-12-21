import ctypes,os
_queue_pages=None
def main(input_path,output_path,device):
    kind,sep,index=device.partition(":")
    if kind!="cuda" or (sep and int(index)!=0):raise ValueError("single allocated DCU required")
    root=os.path.dirname(os.path.realpath(__file__))
    pre=ctypes.CDLL(os.path.join(root,"lib/libprepare_cpu.so"))
    pre.prep_start.argtypes=[ctypes.c_char_p,ctypes.c_char_p,ctypes.c_uint];pre.prep_start.restype=ctypes.c_void_p
    pre.prep_destroy.argtypes=[ctypes.c_void_p];pre.prep_destroy.restype=None
    weights=os.fsencode(os.path.join(root,"weights/model.bin"))
    state=pre.prep_start(os.fsencode(input_path),weights,2)
    if not state:raise RuntimeError("CPU prepare failed")
    try:
        global _queue_pages
        if _queue_pages is None:
            _queue_pages=ctypes.CDLL(os.path.join(root,"lib/libqueue_prefault.so"),mode=os.RTLD_NOW|os.RTLD_LOCAL|os.RTLD_DEEPBIND)
        lib=ctypes.CDLL(os.path.join(root,"lib/libhsa_engine.so"))
        f=lib.run_hsa;f.argtypes=[ctypes.c_char_p]*4+[ctypes.c_void_p];f.restype=ctypes.c_int
        rc=f(os.fsencode(input_path),os.fsencode(output_path),weights,os.fsencode(os.path.join(root,"lib/model.hsaco")),state)
        if rc:raise RuntimeError("run_hsa failed: "+str(rc))
    finally:
        pre.prep_destroy(state)
