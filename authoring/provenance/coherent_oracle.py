#!/usr/bin/env python3
"""Independent author-only nonlinear coherent-group oracle using SymPy Smith transforms."""
import json, math, sys, itertools
from fractions import Fraction as F
from math import isqrt
from pathlib import Path
from sympy import Matrix, ZZ
from sympy.polys.matrices import DomainMatrix
from sympy.polys.matrices.normalforms import smith_normal_decomp
from paired_oracle import reduce_gram, vecdot, nearest

def decompose(B):
    M=Matrix(B)
    D,S,T=[x.to_Matrix() for x in smith_normal_decomp(DomainMatrix.from_Matrix(M,fmt='dense').convert_to(ZZ))]
    rank=sum(1 for i in range(min(D.shape)) if D[i,i])
    return D,S,T,rank

def group_optimum(particulars,kernel,metrics,couplings,area_modulus,area_residue,node_cap=2500000):
    """Independent complete search: SymPy lattice coordinates plus a quadratic lower envelope."""
    g=len(particulars); n2=len(particulars[0]) if particulars else 0
    assert g==3
    edges=[(int(e['u']),int(e['v']),int(e['strength']),int(e['area_strength'])) for e in couplings]
    assert {(u,v) for u,v,_,_ in edges}=={(0,1),(0,2),(1,2)}
    offset=[]
    for y in particulars: offset.extend(y)
    for u,v,a,b in edges: offset.extend([particulars[u][j]-particulars[v][j] for j in range(n2)])
    zero=[0]*n2; raw=[]
    for node in range(g):
        for k in kernel:
            vec=[]
            for i in range(g): vec.extend(k if i==node else zero)
            for u,v,a,b in edges:
                if node==u: vec.extend(k)
                elif node==v: vec.extend([-x for x in k])
                else: vec.extend(zero)
            raw.append(vec)
    weights=[]; sums=[]; scales=[]
    for m in metrics:
        c=list(map(int,m['face_costs'])); w=[]
        for _ in range(g): w.extend(c)
        for u,v,a,b in edges: w.extend([a*x for x in c])
        weights.append(w); sums.append(sum(c)); scales.append(sum(c)**3)
    basis=reduce_gram(raw,weights[0]) if raw else []; n=len(basis)
    def rebuild(t): return [offset[j]+sum(t[i]*basis[i][j] for i in range(n)) for j in range(len(offset))]
    def numerator(v,mi):
        q=vecdot(v,v,weights[mi]); c=list(map(int,metrics[mi]['face_costs']))
        chains=[v[i*n2:(i+1)*n2] for i in range(g)]; area=0
        for u,vv,a,b in edges:
            yu,yv=chains[u],chains[vv]
            aa=0
            for j in range(n2):
                for k in range(j+1,n2):
                    det=yu[j]*yv[k]-yu[k]*yv[j]
                    aa += c[j]*c[k]*det*det
            area += b*aa
        return q*sums[mi]*sums[mi] + area
    def congruence(v):
        chains=[v[i*n2:(i+1)*n2] for i in range(g)]
        value=0
        for u,w,a,b in edges:
            left,right=chains[u],chains[w]
            for j in range(n2):
                for k in range(j+1,n2):
                    value+=b*(left[j]*right[k]-left[k]*right[j])
        return value % area_modulus == area_residue

    def score(v):
        ss=[F(numerator(v,i),scales[i]) for i in range(len(metrics))]
        return max(ss),sum(ss),v[:g*n2]
    if n==0:
        v=rebuild([]);sc=score(v);return v[:g*n2],sc[0],sc[1]
    def nearest_plane(w):
        G=Matrix([[vecdot(a,b,w) for b in basis] for a in basis]); h=Matrix([vecdot(offset,b,w) for b in basis])
        mu=[F(x) for x in G.inv()*(-h)]; U=[[F(0)]*n for _ in range(n)];D=[]
        for i in range(n):
            d=F(G[i,i])-sum(D[k]*U[k][i]**2 for k in range(i));D.append(d);U[i][i]=1
            for j in range(i+1,n):U[i][j]=(F(G[i,j])-sum(D[k]*U[k][i]*U[k][j] for k in range(i)))/d
        t=[0]*n
        for i in range(n-1,-1,-1):
            c=mu[i]-sum(U[i][j]*(F(t[j])-mu[j]) for j in range(i+1,n));t[i]=int(nearest(c))
        return t
    starts=[[0]*n]+[nearest_plane(w) for w in weights]
    available=[]
    for radius in itertools.count():
        for center in starts:
            for delta in itertools.product(range(-radius,radius+1),repeat=n):
                if max(map(abs,delta),default=0)!=radius:continue
                t=[center[i]+delta[i] for i in range(n)]
                if congruence(rebuild(t)):available.append(t)
        if available:break
    if not available:raise RuntimeError('no nearby feasible lattice seed')
    best=min((score(rebuild(t)),t[:]) for t in available)
    G=Matrix([[vecdot(a,b,weights[0]) for b in basis] for a in basis]);h=Matrix([vecdot(offset,b,weights[0]) for b in basis])
    mu=[F(x) for x in G.inv()*(-h)];real_min=F(vecdot(offset,offset,weights[0]))+sum(F(h[i])*mu[i] for i in range(n))
    U=[[F(0)]*n for _ in range(n)];D=[]
    for i in range(n):
        d=F(G[i,i])-sum(D[k]*U[k][i]**2 for k in range(i));D.append(d);U[i][i]=1
        for j in range(i+1,n):U[i][j]=(F(G[i,j])-sum(D[k]*U[k][i]*U[k][j] for k in range(i)))/d
    t=[0]*n;nodes=0
    def rec(i,partial):
        nonlocal best,nodes
        nodes+=1
        if nodes>node_cap: raise RuntimeError('node cap')
        if i<0:
            point=rebuild(t)
            if congruence(point):
                cand=score(point)
                if cand<best[0]:best=(cand,t[:])
            return
        rem=best[0][0]*sums[0]-real_min-partial
        if rem<0:return
        c=mu[i]-sum(U[i][j]*(F(t[j])-mu[j]) for j in range(i+1,n));bound=rem/D[i]
        rad=isqrt((bound.numerator+bound.denominator-1)//bound.denominator)+1
        lo=c.numerator//c.denominator-rad;hi=c.numerator//c.denominator+rad+1
        for q in sorted(range(lo,hi+1),key=lambda z:(abs(F(z)-c),z)):
            inc=D[i]*(F(q)-c)**2
            if inc<=rem:t[i]=q;rec(i-1,partial+inc)
    rec(n-1,F(0));v=rebuild(best[1]);sc=score(v)
    return v[:g*n2],sc[0],sc[1]


def solve(case):
    B=case['boundary_2'];n1=len(B);n2=len(B[0]) if n1 else 0
    D,S,T,rank=decompose(B)
    kernel=[[int(T[i,j]) for i in range(n2)] for j in range(rank,n2)]
    def particular(z):
        w=S*Matrix(z);a=Matrix([0]*n2)
        for i in range(rank):
            di=int(D[i,i]);wi=int(w[i]);assert wi%di==0;a[i]=wi//di
        for i in range(rank,n1):assert int(w[i])==0
        y=T*a;return [int(y[i]) for i in range(n2)]
    out=[]
    for req in case.get('filling_groups',[]):
        ps=[particular(z) for z in req['cycles']]
        flat,worst,total=group_optimum(ps,kernel,case['metrics'],req['couplings'],int(req['area_modulus']),int(req['area_residue']))
        chains=[flat[i*n2:(i+1)*n2] for i in range(len(ps))]
        out.append({'name':req['name'],'coefficients':chains,'worst_scaled_energy':[worst.numerator,worst.denominator],'total_scaled_energy':[total.numerator,total.denominator]})
    return out

def main():
    if len(sys.argv)!=3:raise SystemExit('usage: coherent_oracle.py CASE.json OUTPUT.json')
    d=json.loads(Path(sys.argv[1]).read_text());Path(sys.argv[2]).write_text(json.dumps(solve(d),indent=2))
if __name__=='__main__':main()
