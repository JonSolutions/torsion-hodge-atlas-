#!/usr/bin/env python3
import importlib.util, json, sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('ref',ROOT/'solution/reference_solver.py')
ref=importlib.util.module_from_spec(spec); spec.loader.exec_module(ref)

def solve(data):
    topo=ref.exact_topology(data)
    B1=np.asarray(data['boundary_1'],dtype=float); B2=np.asarray(data['boundary_2'],dtype=float); P=np.asarray(data['periods'],dtype=float)
    beta=P.shape[0]; n1=B1.shape[1]
    A=np.vstack([B1,B2.T]); _,_,vh=np.linalg.svd(A,full_matrices=True)
    N=vh[-beta:,:].T if beta else np.zeros((n1,0)); H=N@np.linalg.solve(P@N,np.eye(beta)) if beta else N
    ms=[]
    for m in data['metrics']:
      ds=[]
      for s in m['signals']:
        x=np.asarray(s['vector'],dtype=float)
        ab,*_=np.linalg.lstsq(B2,x,rcond=None); b=B2@ab
        C=B1.T; ac,*_=np.linalg.lstsq(C,x,rcond=None); c=C@ac
        h=x-b-c
        ds.append({'name':s['name'],'boundary':b.tolist(),'harmonic':h.tolist(),'coboundary':c.tolist()})
      ms.append({'name':m['name'],'harmonic_basis':[H[:,j].tolist() for j in range(beta)],'decompositions':ds})
    return {'homology':topo['homology'],'class_orders':topo['class_orders'],'metrics':ms}
if __name__=='__main__':
    d=json.loads(Path(sys.argv[1]).read_text()); Path(sys.argv[2]).write_text(json.dumps(solve(d)))
