"""Reproduce in a separate output tree, including from a clone without local weights.

Example: python results/provenance_validation/run_fresh.py --experiment 31
         --output results/reproductions/exp31 -- --workers 8
For 32, first generate Exp 30 into a fresh folder, then pass that folder as --inputs.
The inherited environment initializes the same output/input paths in spawned workers.
"""
import argparse
import importlib
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'real_sim'),str(ROOT/'code')]
MODULES={30:'exp30_final_matrix',31:'exp31_corrected_thrust_dr',32:'exp32_frozen_adaptation'}


def setup():
    experiment=int(os.environ['ROBOT_REPRO_EXPERIMENT'])
    import common
    output=Path(os.environ['ROBOT_REPRO_OUTPUT'])
    if experiment==30:
        output.mkdir(parents=True,exist_ok=True)
        common.OUT=str(output)
    elif os.environ.get('ROBOT_REPRO_INPUTS'):
        common.OUT=os.environ['ROBOT_REPRO_INPUTS']
    module=importlib.import_module(MODULES[experiment])
    if experiment!=30:module.OUTPUT=output
    if experiment==32 and os.environ.get('ROBOT_REPRO_INPUTS'):
        # The legacy-input names in Exp 32's default manifest are rooted at
        # results/real_sim. With an explicit input tree, record the actual files
        # being loaded, so the identity/validator never points at another tree.
        store_type=module.RunStore
        def anchored_store(root,config,inputs=None,identity=None):
            if inputs is not None:
                inputs={str(Path(common.OUT)/Path(k).name):v for k,v in inputs.items()}
            return store_type(root,config,inputs=inputs,identity=identity)
        module.RunStore=anchored_store
    return module


if os.environ.get('ROBOT_REPRO_EXPERIMENT'):
    setup()  # Spawned workers initialize module globals before unpickling the worker.

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment',type=int,choices=list(MODULES),required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--inputs',type=Path)
    args,forward=parser.parse_known_args()
    output=args.output.resolve()
    if output in [(ROOT/'results/real_sim').resolve(),(ROOT/'results/exp31').resolve(),(ROOT/'results/exp32').resolve()]:
        parser.error('Choose a separate reproduction directory; historical/production outputs are preserved')
    os.environ['ROBOT_REPRO_EXPERIMENT']=str(args.experiment)
    os.environ['ROBOT_REPRO_OUTPUT']=str(output)
    if args.inputs:os.environ['ROBOT_REPRO_INPUTS']=str(args.inputs.resolve())
    if forward and forward[0]=='--':forward=forward[1:]
    sys.argv=[MODULES[args.experiment]+'.py']+forward
    setup().main()
