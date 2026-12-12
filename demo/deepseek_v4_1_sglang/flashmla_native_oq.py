"""Opt-in staged native-arithmetic reference; not the stock FlashMLA kernel."""
import ctypes
import fcntl
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import torch
from flashmla_kv_unpack import prepare, prepare_window


@lru_cache(maxsize=1)
def _load():
    source = Path(__file__).with_suffix('.cu')
    tool = shutil.which('nvcc') or '/usr/local/cuda-13.5/bin/nvcc'
    flags = ['-O3', '-arch=sm_103a', '--shared', '-Xcompiler=-fPIC']
    version = subprocess.check_output([tool, '--version'])
    key = hashlib.sha256(source.read_bytes() + version + repr(flags).encode()).hexdigest()[:16]
    cache = Path(os.environ.get('MIRAGE_STATIC_BUILD_CACHE', str(source.parent / '.build'))) / 'native_oq'
    cache.mkdir(parents=True, exist_ok=True)
    library = cache / f'{key}.so'
    with (cache / f'{key}.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not library.is_file():
            with tempfile.TemporaryDirectory(dir=cache) as tmp:
                output = Path(tmp) / 'native_oq.so'
                subprocess.run([tool, *flags, str(source), '-o', str(output)], check=True)
                os.replace(output, library)
    lib = ctypes.CDLL(str(library.resolve()))
    lib.dsv41_native_oq.argtypes = [ctypes.c_void_p] * 9 + [ctypes.c_float, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    lib.dsv41_native_oq.restype = ctypes.c_int
    return lib


class NativeAttention:
    def __init__(self, rows, n_comp, device):
        if n_comp not in (0, 512) or torch.cuda.get_device_capability(device) != (10, 3):
            raise ValueError('native arithmetic probe requires SM103 and 0 or 512 compressed keys')
        assert rows in (6,8)
        self.rows, self.splits = rows, 1 + n_comp // 128
        self.library = _load()
        def alloc(shape, dtype):
            return torch.empty(shape, dtype=dtype, device=device)
        self.kv = alloc((rows, self.splits * 128, 512), torch.bfloat16)
        self.idx = alloc((rows, self.splits * 128), torch.int32)
        shape = (rows, self.splits, 8, 128)
        self.scores = alloc(shape, torch.float32)
        self.prob = alloc(shape, torch.bfloat16)
        self.stats = alloc((rows, self.splits, 8, 4), torch.float32)
        self.partial = alloc((rows, self.splits, 8, 512), torch.float32)
        self.output = alloc((rows, 1, 8, 512), torch.bfloat16)
        self._buffers = [t.data_ptr() for t in (self.scores, self.prob, self.stats, self.partial, self.output)]

    def run(self, q, sink, window, rows, compressed, lut, scale):
        if compressed is None:
            prepare_window(window, rows, self.kv, self.idx)
        else:
            cache, selected, pages = compressed
            prepare(window, (selected, cache), pages, rows, lut, self.kv, self.idx, row_major=True)
        rc = self.library.dsv41_native_oq(q.data_ptr(), self.kv.data_ptr(), self.idx.data_ptr(), sink.data_ptr(),
            *self._buffers, scale, self.rows, self.splits, torch.cuda.current_stream(q.device).cuda_stream)
        if rc:
            raise RuntimeError(f'native attention launch failed with CUDA error {rc}')
        return self.output
