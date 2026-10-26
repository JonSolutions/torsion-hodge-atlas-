#!/usr/bin/env python3
"""Author-only exact independent pair-filling oracle, using the known generating basis.
The verifier receives computed exact vectors, never this module.
"""
from fractions import Fraction as F
from math import isqrt
from itertools import product


def nearest(x):
    x=F(x)
    lo=x.numerator//x.denominator
    return lo + (x-F(lo) > F(1,2))


def vecdot(a,b,w):
    return sum(int(x)*int(y)*int(c) for x,y,c in zip(a,b,w))


def reduce_gram(base, w):
    """Exact low-dimensional LLL using Gram products; return transformed basis."""
    basis=[list(map(int,v)) for v in base]
    n=len(basis)
    if n<=1:return basis
    def orthog():
        g=[[vecdot(a,b,w) for b in basis] for a in basis]
        mu=[[F(0) for _ in range(n)] for _ in range(n)]
        norm=[F(0)]*n
        for i in range(n):
            norm[i]=F(g[i][i])
            for j in range(i):
                d=F(g[i][j])-sum(mu[i][k]*mu[j][k]*norm[k] for k in range(j))
                mu[i][j]=d/norm[j]
                norm[i]-=mu[i][j]**2*norm[j]
        return mu,norm
    k=1; it=0
    while k<n:
        it+=1
        if it>2000: raise RuntimeError('LLL iteration cap')
        mu,norm=orthog()
        for j in range(k-1,-1,-1):
            q=nearest(mu[k][j])
            if q:
                basis[k]=[x-q*y for x,y in zip(basis[k],basis[j])]
                mu,norm=orthog()
        if norm[k] >= (F(3,4)-mu[k][k-1]**2)*norm[k-1]:
            k+=1
        else:
            basis[k],basis[k-1]=basis[k-1],basis[k]
            k=max(k-1,1)
    return basis


def exact_lattice_minimum(offset, basis, weights, node_cap=250000):
    """Complete exact Fincke–Pohst search; LLL makes short affine 4-lattices cheap."""
    from sympy import Matrix
    n=len(basis)
    offset=list(map(int,offset))
    weights=list(map(int,weights))
    assert all(x>0 for x in weights)
    B=reduce_gram(basis,weights)
    g=[[vecdot(x,y,weights) for y in B] for x in B]
    h=[vecdot(offset,x,weights) for x in B]
    gm=Matrix(g); center=gm.inv()*Matrix([-x for x in h]); center=[F(x) for x in center]
    hmu=sum(F(h[i])*center[i] for i in range(n))
    real_min=F(vecdot(offset,offset,weights))+hmu
    assert real_min>=0
    # Upper triangular U: G=U^T diag(D) U.
    U=[[F(0)]*n for _ in range(n)]; D=[]
    for i in range(n):
        d=F(g[i][i])-sum(D[k]*U[k][i]**2 for k in range(i))
        assert d>0; D.append(d);U[i][i]=1
        for j in range(i+1,n):
            U[i][j]=(F(g[i][j])-sum(D[k]*U[k][i]*U[k][j] for k in range(i)))/d
    def reconstructed(t):
        return [offset[j]+sum(t[i]*B[i][j] for i in range(n)) for j in range(len(offset))]
    def score(t):
        v=reconstructed(t);return (vecdot(v,v,weights),v)
    init=[0]*n
    for i in range(n-1,-1,-1):
        c=center[i]-sum(U[i][j]*(F(init[j])-center[j]) for j in range(i+1,n))
        init[i]=int(nearest(c))
    best=(score(init),init[:]); zero=(score([0]*n),[0]*n)
    if zero[0]<best[0]:best=zero
    visit=[0]; t=[0]*n
    def recurse(i, partial):
        nonlocal best
        visit[0]+=1
        if visit[0]>node_cap:raise RuntimeError(f'CVP node cap exceeded {node_cap}')
        if i<0:
            s=score(t)
            if s<best[0]: best=(s,t[:])
            return
        remainder=F(best[0][0])-real_min-partial
        if remainder<0:return
        c=center[i]-sum(U[i][j]*(F(t[j])-center[j]) for j in range(i+1,n))
        bound=remainder/D[i]
        radius=isqrt((bound.numerator+bound.denominator-1)//bound.denominator)+1
        lo=(c.numerator//c.denominator)-radius
        hi=(c.numerator//c.denominator)+radius+1
        for q in sorted(range(lo,hi+1),key=lambda k:(abs(F(k)-c),k)):
            incr=D[i]*(F(q)-c)**2
            if incr>remainder:continue
            t[i]=q
            recurse(i-1,partial+incr)
    recurse(n-1,F(0))
    return {'energy':best[0][0], 'coefficients':best[0][1], 'visited':visit[0]}


def coupled_optimum(left,right,kernel,costs,bond):
    n=len(left);assert len(right)==n and all(len(k)==n for k in kernel)
    l=list(left);r=list(right)
    offset=l+r+[a-b for a,b in zip(l,r)]
    basis=[]
    zeros=[0]*n
    for k in kernel: basis.append(k+zeros+k)
    for k in kernel: basis.append(zeros+k+[-x for x in k])
    weights=costs+costs+[bond*c for c in costs]
    opt=exact_lattice_minimum(offset,basis,weights)
    v=opt['coefficients']
    return {'left_coefficients':v[:n], 'right_coefficients':v[n:2*n], 'energy':opt['energy'], 'visited':opt['visited']}


def direct_from_generator(case, private, orders, pair_specs):
    U=private['U2'];r1=private['r1'];rel=private['rel'];r2=len(rel);n2=len(U)
    K=[[U[i][j] for i in range(n2)] for j in range(r2,n2)]
    raw={}
    for cls in case['cycle_classes']:
        name=cls['name'];k=orders[name]
        if k=='infinite':raw[name]=None;continue
        v=private['canonical_cycles'][name]
        coord=[0]*n2
        for j,d in enumerate(rel):
            assert (k*v[r1+j])%d==0
            coord[j]=(k*v[r1+j])//d
        raw[name]=[sum(U[i][j]*coord[j] for j in range(n2)) for i in range(n2)]
    res={}
    for metric in case['metrics']:
        entries=[]
        for pair in pair_specs:
            x=coupled_optimum(raw[pair['left']],raw[pair['right']],K,metric['face_costs'],pair['bond_strength'])
            entries.append({'name':pair['name'],'left_coefficients':x['left_coefficients'],'right_coefficients':x['right_coefficients'],'energy':x['energy']})
        res[metric['name']]=entries
    return res


def robust_coupled_optimum(left,right,kernel,metrics,bond,node_cap=300000):
    """Exact globally optimal shared pair over all metrics, not independently chosen per metric.
    Primary: max_m E_m/sum(c_m). Secondary: sum_m E_m/sum(c_m).
    Tertiary: lexicographic pair coefficient list. Complete ellipsoidal search.
    """
    from sympy import Matrix
    n2=len(left);r=len(kernel)
    offset=list(left)+list(right)+[a-b for a,b in zip(left,right)]
    raw=[];zero=[0]*n2
    for k in kernel: raw.append(k+zero+k)
    for k in kernel: raw.append(zero+k+[-x for x in k])
    metric_weights=[m['face_costs']+m['face_costs']+[bond*c for c in m['face_costs']] for m in metrics]
    scales=[sum(m['face_costs']) for m in metrics]
    assert scales and all(k>0 for k in scales)
    basis=reduce_gram(raw,metric_weights[0]) if raw else []
    dim=len(basis)
    def reconstruct(t):
        return [offset[j]+sum(t[i]*basis[i][j] for i in range(dim)) for j in range(len(offset))]
    def score(v):
        raw_energies=[vecdot(v,v,w) for w in metric_weights]
        scaled=[F(e,s) for e,s in zip(raw_energies,scales)]
        return (max(scaled),sum(scaled),v[:2*n2])
    if dim==0:
        v=reconstruct([]);s=score(v)
        return {'left_coefficients':v[:n2],'right_coefficients':v[n2:2*n2],
            'worst_scaled_energy':[s[0].numerator,s[0].denominator],
            'total_scaled_energy':[s[1].numerator,s[1].denominator],'visited':1}
    gram0=[[vecdot(a,b,metric_weights[0]) for b in basis] for a in basis]
    def nearest_plane(w):
        G=Matrix([[vecdot(a,b,w) for b in basis] for a in basis]);h=Matrix([vecdot(offset,b,w) for b in basis])
        mu=G.inv()*(-h);mu=[F(x) for x in mu]
        U=[[F(0)]*dim for _ in range(dim)];D=[]
        for i in range(dim):
            di=F(G[i,i])-sum(D[k]*U[k][i]**2 for k in range(i));D.append(di);U[i][i]=1
            for j in range(i+1,dim):
                U[i][j]=(F(G[i,j])-sum(D[k]*U[k][i]*U[k][j] for k in range(i)))/di
        t=[0]*dim
        for i in range(dim-1,-1,-1):
            c=mu[i]-sum(U[i][j]*(F(t[j])-mu[j]) for j in range(i+1,dim))
            t[i]=int(nearest(c))
        return t
    initials=[[0]*dim]+[nearest_plane(w) for w in metric_weights]
    best=min([(score(reconstruct(t)),t[:]) for t in initials],key=lambda x:x[0])
    G=Matrix(gram0)
    h=Matrix([vecdot(offset,b,metric_weights[0]) for b in basis]);mu=G.inv()*(-h);mu=[F(x) for x in mu]
    real_min=F(vecdot(offset,offset,metric_weights[0]))+sum(F(h[i])*mu[i] for i in range(dim))
    assert real_min>=0
    U=[[F(0)]*dim for _ in range(dim)];D=[]
    for i in range(dim):
        d=F(G[i,i])-sum(D[k]*U[k][i]**2 for k in range(i));assert d>0;D.append(d);U[i][i]=1
        for j in range(i+1,dim):
            U[i][j]=(F(G[i,j])-sum(D[k]*U[k][i]*U[k][j] for k in range(i)))/d
    nodes=[0];ts=[0]*dim
    def recurse(i,partial):
        nonlocal best
        nodes[0]+=1
        if nodes[0]>node_cap:raise RuntimeError(f'robust sphere search too large: {node_cap}')
        if i<0:
            candidate=score(reconstruct(ts))
            if candidate<best[0]:best=(candidate,ts[:]);return
            return
        rem=best[0][0]*scales[0]-real_min-partial
        if rem<0:return
        c=mu[i]-sum(U[i][j]*(F(ts[j])-mu[j]) for j in range(i+1,dim))
        bound=rem/D[i]
        radius=isqrt((bound.numerator+bound.denominator-1)//bound.denominator)+1
        lo=(c.numerator//c.denominator)-radius;hi=(c.numerator//c.denominator)+radius+1
        for q in sorted(range(lo,hi+1),key=lambda k:(abs(F(k)-c),k)):
            incr=D[i]*(F(q)-c)**2
            if incr>rem:continue
            ts[i]=q;recurse(i-1,partial+incr)
    recurse(dim-1,F(0))
    v=reconstruct(best[1]);s=score(v)
    assert s==best[0]
    return {'left_coefficients':v[:n2],'right_coefficients':v[n2:2*n2],
        'worst_scaled_energy':[s[0].numerator,s[0].denominator],
        'total_scaled_energy':[s[1].numerator,s[1].denominator],
        'visited':nodes[0]}
