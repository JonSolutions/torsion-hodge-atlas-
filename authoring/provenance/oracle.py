#!/usr/bin/env python3
"""Independent exact topology oracle used only while authoring sealed cases."""
import json, math, sys
from pathlib import Path
import sympy as sp
from sympy import ZZ
from sympy.matrices.normalforms import smith_normal_form


def nonzero_smith_diagonal(A):
    D=smith_normal_form(A,domain=ZZ)
    return [abs(int(D[i,i])) for i in range(min(D.rows,D.cols)) if D[i,i] != 0]


def solve(case):
    B1=sp.Matrix(case['boundary_1'])
    B2=sp.Matrix(case['boundary_2'])
    if B1*B2 != sp.zeros(B1.rows,B2.cols):
        raise ValueError('not a chain complex')
    d2=nonzero_smith_diagonal(B2)
    r1=B1.rank(); r2=len(d2)
    hom={'free_rank':int(B1.cols-r1-r2),'torsion':[d for d in d2 if d>1]}
    lattice_index=math.prod(d2) if d2 else 1
    orders={}
    for item in case['cycle_classes']:
        z=sp.Matrix(item['vector'])
        if B1*z != sp.zeros(B1.rows,1):
            raise ValueError(f"{item['name']} is not a cycle")
        Aug=B2.row_join(z)
        if Aug.rank()>r2:
            orders[item['name']]='infinite'
        else:
            da=nonzero_smith_diagonal(Aug)
            aug_index=math.prod(da) if da else 1
            if lattice_index % aug_index:
                raise AssertionError('index ratio is not integral')
            orders[item['name']]=lattice_index//aug_index
    return {'homology':hom,'class_orders':orders}


def main():
    if len(sys.argv)!=2:
        raise SystemExit('usage: oracle.py CASE.json')
    case=json.loads(Path(sys.argv[1]).read_text())
    print(json.dumps(solve(case),indent=2))

if __name__=='__main__': main()
