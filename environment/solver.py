#!/usr/bin/env python3
"""Legacy chain-complex report solver."""
import json, sys
from pathlib import Path
import numpy as np


def main():
    if len(sys.argv) != 3:
        raise SystemExit('usage: solver.py INPUT.json OUTPUT.json')
    data=json.loads(Path(sys.argv[1]).read_text())
    B1=np.asarray(data['boundary_1'],dtype=float)
    B2=np.asarray(data['boundary_2'],dtype=float)
    P=np.asarray(data['periods'],dtype=float)
    beta=B1.shape[1]-np.linalg.matrix_rank(B1)-np.linalg.matrix_rank(B2)
    out={
      'homology':{'free_rank':int(beta),'torsion':[]},
      'class_orders':{c['name']:'infinite' for c in data['cycle_classes']},
      'metrics':[],
      'robust_fillings':[],
      'group_fillings':[]
    }
    A=np.vstack([B1,B2.T])
    _,_,vh=np.linalg.svd(A,full_matrices=True)
    N=vh[-beta:,:].T if beta else np.zeros((B1.shape[1],0))
    H=N@np.linalg.solve(P@N,np.eye(beta)) if beta else N
    for metric in data['metrics']:
      ds=[]
      for sig in metric['signals']:
        x=np.asarray(sig['vector'],dtype=float)
        ab,*_=np.linalg.lstsq(B2,x,rcond=None)
        b=B2@ab
        C=B1.T
        ac,*_=np.linalg.lstsq(C,x,rcond=None)
        c=C@ac
        h=x-b-c
        ds.append({'name':sig['name'],'boundary':b.tolist(),'harmonic':h.tolist(),'coboundary':c.tolist()})
      out['metrics'].append({'name':metric['name'],'harmonic_basis':[H[:,j].tolist() for j in range(beta)],'decompositions':ds,'fillings':[{'name':z['name'],'coefficients':None,'energy':None} for z in data['cycle_classes']]})
    Path(sys.argv[2]).write_text(json.dumps(out))

if __name__=='__main__': main()
