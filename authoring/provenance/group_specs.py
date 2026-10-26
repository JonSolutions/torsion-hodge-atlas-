#!/usr/bin/env python3
"""Deterministically append three-chain nonlinear coherent filling groups."""
import json, random, sys
from pathlib import Path

def add_groups(data, seed, count=2):
    B2=data['boundary_2']; n1=len(B2); n2=len(B2[0]) if n1 else 0
    rng=random.Random(seed); groups=[]
    for gi in range(count):
        cycles=[]; witnesses=[]
        for k in range(3):
            y=[rng.randint(-3,3) for _ in range(n2)]
            if n2: y[(k+gi)%n2]+=rng.choice([-4,4])
            witnesses.append(y)
            cycles.append([sum(int(B2[i][j])*y[j] for j in range(n2)) for i in range(n1)])
        couplings=[]
        for u in range(3):
            for v in range(u+1,3):
                couplings.append({'u':u,'v':v,'strength':rng.randint(7,31),'area_strength':rng.randint(1,5)})
        signed_sum=sum(int(e['area_strength'])*sum(
            witnesses[e['u']][j]*witnesses[e['v']][k]-witnesses[e['u']][k]*witnesses[e['v']][j]
            for j in range(n2) for k in range(j+1,n2)) for e in couplings)
        groups.append({'name':f'group_{gi+1}','cycles':cycles,'couplings':couplings,
                       'area_modulus':7,'area_residue':signed_sum%7})
    data['filling_groups']=groups; return data

def main():
    if len(sys.argv)<3: raise SystemExit('usage: group_specs.py INPUT.json OUTPUT.json [SEED] [COUNT]')
    seed=int(sys.argv[3]) if len(sys.argv)>3 else 8800; count=int(sys.argv[4]) if len(sys.argv)>4 else 2
    d=json.loads(Path(sys.argv[1]).read_text())
    Path(sys.argv[2]).write_text(json.dumps(add_groups(d,seed,count),separators=(',',':')))
if __name__=='__main__': main()
