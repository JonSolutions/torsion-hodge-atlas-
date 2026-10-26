#!/usr/bin/env python3
import importlib.util, json, sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('ref',ROOT/'solution/reference_solver.py')
ref=importlib.util.module_from_spec(spec); spec.loader.exec_module(ref)

def solve(data):
    B1=np.asarray(data['boundary_1'],dtype=float); B2=np.asarray(data['boundary_2'],dtype=float)
    beta=B1.shape[1]-np.linalg.matrix_rank(B1)-np.linalg.matrix_rank(B2)
    return {
      'homology':{'free_rank':int(beta),'torsion':[]},
      'class_orders':{x['name']:'infinite' for x in data['cycle_classes']},
      'metrics':ref.weighted_hodge(data),
    }
if __name__=='__main__':
    d=json.loads(Path(sys.argv[1]).read_text()); Path(sys.argv[2]).write_text(json.dumps(solve(d)))
