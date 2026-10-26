#!/usr/bin/env python3
"""Regenerate the synthetic chain-complex inputs from fixed seeds."""
from pathlib import Path
import json, random, sys
import numpy as np
import sympy as sp


def rand_unimodular(n, rng, steps):
    M=sp.eye(n)
    for _ in range(steps):
        typ=rng.choice(['swap','shear','sign'])
        if typ=='swap':
            a,b=rng.sample(range(n),2); M.row_swap(a,b)
        elif typ=='sign':
            a=rng.randrange(n); M.row_op(a,lambda v,j:-v)
        else:
            a,b=rng.sample(range(n),2); q=rng.choice([-2,-1,1,2])
            rb=[M[b,j] for j in range(n)]
            M.row_op(a,lambda v,j:v+q*rb[j])
    assert abs(int(M.det()))==1
    Mi=M.inv(); assert all(x.q==1 for x in Mi)
    return M,Mi


def mat(M):
    return [[int(M[i,j]) for j in range(M.cols)] for i in range(M.rows)]


def make_case(name,seed,n0,r1,k,beta,torsion,metrics_count=3,signals_count=3,with_private=False):
    rng=random.Random(seed); n1=r1+k; r2=k-beta; units=r2-len(torsion)
    rel=[1]*units+list(torsion); n2=r2+2
    B1c=sp.zeros(n0,n1)
    for i in range(r1): B1c[i,i]=1
    B2c=sp.zeros(n1,n2)
    for j,d in enumerate(rel): B2c[r1+j,j]=d
    U0,U0i=rand_unimodular(n0,rng,2*n0+3)
    U1,U1i=rand_unimodular(n1,rng,3*n1+4)
    U2,U2i=rand_unimodular(n2,rng,2*n2+3)
    B1=U0*B1c*U1i; B2=U1*B2c*U2i
    assert B1*B2==sp.zeros(n0,n2)
    Pc=sp.zeros(beta,n1)
    for j in range(beta): Pc[j,r1+r2+j]=1
    P=Pc*U1i
    tpos=[r1+units+i for i in range(len(torsion))]
    raw=[]
    if torsion:
        v=sp.zeros(n1,1); v[tpos[0],0]=1; raw.append(('torsion_generator',v))
        v=sp.zeros(n1,1); v[tpos[0],0]=2; raw.append(('twice_torsion',v))
    if len(torsion)>=2:
        v=sp.zeros(n1,1); v[tpos[0],0]=v[tpos[1],0]=1; raw.append(('mixed_torsion',v))
    v=sp.zeros(n1,1)
    if r2:
        j=units if torsion else 0; v[r1+j,0]=rel[j]
    raw.append(('boundary_class',v))
    if beta:
        v=sp.zeros(n1,1); v[r1+r2,0]=1
        if torsion: v[tpos[-1],0]+=1
        raw.append(('free_mixture',v))
    else:
        raw.append(('zero_cycle',sp.zeros(n1,1)))
    if beta>=2:
        v=sp.zeros(n1,1); v[r1+r2,0]=2; v[r1+r2+1,0]=-1
        if torsion: v[tpos[0],0]+=3
        raw.append(('free_combo',v))
    classes=[]
    for nm,v in raw:
        z=U1*v; classes.append({'name':nm,'vector':[int(z[i,0]) for i in range(n1)]})
    # Keep the torsion-only instance moderately conditioned in real arithmetic.
    # Its hard part is lattice arithmetic, not floating-point overflow.
    spread=1.0 if name=='atlas_05' else 3.0
    exps0=list(np.linspace(-spread,spread,n1)); metrics=[]
    for mi in range(metrics_count):
        exps=exps0[:]; rng.shuffle(exps); fac=[rng.choice([0.75,1.0,1.25]) for _ in range(n1)]
        w=[float((10.0**e)*f) for e,f in zip(exps,fac)]
        sigs=[]
        for si in range(signals_count):
            vec=[rng.randint(-5,5) for _ in range(n1)]
            if not any(vec): vec[0]=1
            sigs.append({'name':f'signal_{si+1}','vector':vec})
        metrics.append({'name':f'metric_{mi+1}','edge_weights':w,'signals':sigs})
    # A separate RNG leaves all originally validated edge metrics and signals intact.
    costs_rng = random.Random(seed * 1009 + 2701)
    for metric in metrics:
        metric['face_costs'] = [costs_rng.randint(1, 41) for _ in range(n2)]
    if name == 'atlas_01':
        # Exact tie between two unequal valid fillings under metric_1.
        # This tests the stated lexicographic rule without changing topology.
        metrics[0]['face_costs'] = [7, 4, 2, 1, 31, 1, 21]
    data = {'boundary_1':mat(B1),'boundary_2':mat(B2),'cycle_classes':classes,'periods':mat(P),'metrics':metrics}
    if with_private:
        return data, {'U2':mat(U2), 'r1':r1, 'rel':rel,
                      'canonical_cycles':{nm:[int(v[i,0]) for i in range(n1)] for nm,v in raw}}
    return data


def main():
    out=Path(sys.argv[1]) if len(sys.argv)>1 else Path('generated_cases'); out.mkdir(parents=True,exist_ok=True)
    specs=[
      ('atlas_01',11031,4,3,7,2,[2,6]),
      ('atlas_02',22063,5,4,8,3,[3,9]),
      ('atlas_03',33107,5,5,13,3,[4,12,60]),
      ('atlas_04',44129,4,3,9,9,[]),
      ('atlas_05',55171,5,4,13,0,[2,10,70,490])]
    from robust_request_specs import attach_requests, expected_for_name
    robust_expected={}
    for args in specs:
        case,private=make_case(*args,with_private=True)
        attach_requests(case,private,args[0])
        (out/f'{args[0]}.json').write_text(json.dumps(case,indent=2))
        robust_expected[args[0]]=expected_for_name(case,private,args[0])
    ex,ex_private=make_case('example',7717,3,2,5,1,[4],2,2,with_private=True)
    attach_requests(ex,ex_private,'example')
    (out/'example.json').write_text(json.dumps(ex,indent=2))
    robust_expected['example']=expected_for_name(ex,ex_private,'example')
    if len(sys.argv)>3:
        Path(sys.argv[3]).write_text(json.dumps(robust_expected,indent=2)+'\n')
    # Optional: independently rebuild the sealed filling expectations with
    # python generate_cases.py OUTPUT_DIR EXPECTED_FILLINGS.json
    if len(sys.argv)>2:
        from filling_oracle import oracle_fillings
        root=Path(__file__).resolve().parents[2]
        topology=json.loads((root/'tests/expected_topology.json').read_text())
        expectations={}
        for args in specs:
            case,private=make_case(*args,with_private=True)
            expectations[args[0]]=oracle_fillings(case,private,topology[args[0]]['class_orders'])
        Path(sys.argv[2]).write_text(json.dumps(expectations,indent=2)+'\n')

if __name__=='__main__': main()
