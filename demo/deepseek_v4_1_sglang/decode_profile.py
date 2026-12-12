"""Opt-in decode-only profiling; no change to numerical inputs or state.
Full interval starts before draft/refill and ends after required host bookkeeping.
Stage durations are CPU enqueue/wait spans, NOT additive GPU execution times.
"""
from contextlib import contextmanager
from functools import wraps
import json
import os
from pathlib import Path
import time

import torch
import torch.distributed as dist


def _faults():
    """(13.ar.499) the process's page-fault counters: a read of a file-backed page that is not in
    the page cache is a major fault, i.e. a disk read inside whatever touched the page."""
    import resource
    r = resource.getrusage(resource.RUSAGE_SELF)
    return r.ru_majflt, r.ru_minflt


def _fault_delta(before):
    if before is None:
        return {}
    maj, mn = _faults()
    return dict(majflt=maj - before[0], minflt=mn - before[1])


class DecodeProfile:
    def __init__(self, out, rank, world, total_blocks):
        self.out, self.rank, self.world = Path(out), rank, world
        self.start = int(os.environ.get('DSV41_DECODE_PROFILE_START', '4'))
        self.count = int(os.environ.get('DSV41_DECODE_PROFILE_BLOCKS', '8'))
        assert self.start >= 0 and self.count > 0 and self.start+self.count <= total_blocks
        self.nsys = os.environ.get('DSV41_DECODE_NSYS', '0') == '1'
        self.nvtx = os.environ.get('DSV41_DECODE_NVTX', '0') == '1' or self.nsys
        self.active = False
        self.finished = False
        self.spans = []
        self.blocks = []
        self.block = -1
        self.tokens = 0
        self.begin_wall = None

    def begin_block(self, block):
        self.block = block
        if block == self.start:
            torch.cuda.synchronize()
            if self.world > 1:
                dist.barrier()
            if self.nsys:
                torch.cuda.cudart().cudaProfilerStart()
            if self.nvtx:
                torch.cuda.nvtx.range_push('decode_measure')
            self.begin_wall = time.perf_counter()
            self.active = True
        if self.active:
            if self.nvtx:
                torch.cuda.nvtx.range_push('spec_block_%d' % block)
            self.block_wall = time.perf_counter()
            self.block_faults = _faults()

    def end_block(self, emitted):
        if not self.active:
            return
        self.tokens += emitted
        self.blocks.append(dict(block=self.block, tokens=emitted, host_wall_ms=(time.perf_counter()-self.block_wall)*1000,
                              **_fault_delta(getattr(self, 'block_faults', None))))
        if self.nvtx:
            torch.cuda.nvtx.range_pop()
        if self.block+1 == self.start+self.count:
            self.finish(completed=True)

    @contextmanager
    def span(self, name):
        if not self.active:
            yield
            return
        begin = time.perf_counter()
        if self.nvtx:
            torch.cuda.nvtx.range_push(name)
        try:
            yield
        finally:
            if self.nvtx:
                torch.cuda.nvtx.range_pop()
            self.spans.append(dict(block=self.block, name=name, host_ms=(time.perf_counter()-begin)*1000))

    def wrap(self, name, fn):
        @wraps(fn)
        def run(*args, **kwargs):
            with self.span(name):
                return fn(*args, **kwargs)
        return run

    def finish(self, completed=False):
        if self.finished:
            return
        if not self.active:
            self.finished = True
            return
        torch.cuda.synchronize()
        elapsed = time.perf_counter()-self.begin_wall
        if self.nvtx:
            if not completed:
                # An exception may leave the current block open; stage wrappers
                # close their own ranges in finally before this method runs.
                torch.cuda.nvtx.range_pop()
            torch.cuda.nvtx.range_pop()
        if self.nsys:
            torch.cuda.cudart().cudaProfilerStop()
        self.active = False
        self.finished = True
        report = dict(rank=self.rank, completed=completed, blocks=len(self.blocks), tokens=self.tokens,
                      elapsed_s=elapsed, tokens_per_s=self.tokens/elapsed if completed else None,
                      profiler_enabled=self.nsys, nvtx_enabled=self.nvtx,
                      scope='decode_only_including_draft_refill_markov_verify_accept_commit_host',
                      stage_semantics='nested_host_spans_do_not_sum_as_gpu_time', block_records=self.blocks, spans=self.spans)
        (self.out/('decode_profile_rank%d.json' % self.rank)).write_text(json.dumps(report, indent=2)+'\n')
