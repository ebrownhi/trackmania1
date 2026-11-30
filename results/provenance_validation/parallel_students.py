"""Use spare CPU slots for Exp 32's final seeds without racing its normal job queue.

Runs the identical worker/identity in a separate staging root, validates the sealed
job, then uses macOS atomic no-replace rename. An already-started destination is
never replaced, including an empty destination. The normal runner either loads
this complete job later or computes its own result if it has already started.
"""
import ctypes
import errno
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'real_sim'),str(ROOT/'code')]
from exp32_frozen_adaptation import student_job, LEVELS
from provenance import RunStore, atomic_json, plain


def no_replace(src,dst):
    libc=ctypes.CDLL(None,use_errno=True)
    fn=libc.renamex_np
    fn.argtypes=[ctypes.c_char_p,ctypes.c_char_p,ctypes.c_uint]
    fn.restype=ctypes.c_int
    # macOS SDK sys/stdio.h: RENAME_EXCL=0x00000004.
    if fn(os.fsencode(src),os.fsencode(dst),4)!=0:
        err=ctypes.get_errno()
        if err in (errno.EEXIST,errno.ENOTEMPTY):return False
        raise OSError(err,os.strerror(err),str(dst))
    return True


if __name__=='__main__':
    output=ROOT/'results/exp32'
    latest=json.loads((output/'latest.json').read_text())
    main=output/latest['run']
    identity=json.loads((main/'manifest.json').read_text())['identity']
    assert identity['config']['seeds']==list(range(5))
    staging=ROOT/'results/exp32_staging'
    store=RunStore(staging,None,identity=identity)
    assert store.run_id==latest['run_id']
    jobs=[(staging,identity,l,4) for l in LEVELS]
    promotions=[]
    with mp.get_context('spawn').Pool(3) as pool:
        for result in pool.imap_unordered(student_job,jobs):
            key=f'student_{result["level"]}_s4'
            assert store.load(key)==plain(result)
            moved=no_replace(store.path/key,main/key)
            promotions.append({'job':key,'promoted_without_replacement':moved})
            atomic_json(ROOT/'results/provenance_validation/parallel_execution.json',
                        {'run_id':store.run_id,'same_worker_and_protocol':True,'promotions':promotions})
            print(key,'promoted' if moved else 'destination already started; kept staging copy',flush=True)
