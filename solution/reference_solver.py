#!/usr/bin/env python3
import itertools
import json
import math
import sys
from pathlib import Path
import numpy as np


def smith_diagonal(matrix):
    """Return nonzero Smith invariant factors using only unimodular integer operations."""
    A = [list(map(int, row)) for row in matrix]
    m = len(A)
    n = len(A[0]) if m else 0

    def swap_rows(a, b):
        A[a], A[b] = A[b], A[a]

    def swap_cols(a, b):
        for r in range(m):
            A[r][a], A[r][b] = A[r][b], A[r][a]

    def row_add(dst, src, q):
        A[dst] = [A[dst][c] + q * A[src][c] for c in range(n)]

    def col_add(dst, src, q):
        for r in range(m):
            A[r][dst] += q * A[r][src]

    k = 0
    while k < m and k < n:
        pos = None
        for r in range(k, m):
            for c in range(k, n):
                if A[r][c] != 0 and (pos is None or abs(A[r][c]) < abs(A[pos[0]][pos[1]])):
                    pos = (r, c)
        if pos is None:
            break
        swap_rows(k, pos[0])
        swap_cols(k, pos[1])

        while True:
            while True:
                changed = False
                for r in range(k + 1, m):
                    if A[r][k] != 0:
                        q = A[r][k] // A[k][k]
                        row_add(r, k, -q)
                        if A[r][k] != 0 and abs(A[r][k]) < abs(A[k][k]):
                            swap_rows(r, k)
                        changed = True
                        break
                if changed:
                    continue
                for c in range(k + 1, n):
                    if A[k][c] != 0:
                        q = A[k][c] // A[k][k]
                        col_add(c, k, -q)
                        if A[k][c] != 0 and abs(A[k][c]) < abs(A[k][k]):
                            swap_cols(c, k)
                        changed = True
                        break
                if not changed:
                    break

            p = A[k][k]
            bad = None
            for r in range(k + 1, m):
                for c in range(k + 1, n):
                    if A[r][c] % p != 0:
                        bad = (r, c)
                        break
                if bad is not None:
                    break
            if bad is None:
                break
            # Introduce the offending entry into the pivot row. Euclidean column
            # reduction then replaces p by a smaller gcd until p divides the block.
            row_add(k, bad[0], 1)

        if A[k][k] < 0:
            A[k] = [-v for v in A[k]]
        k += 1

    return [abs(A[i][i]) for i in range(min(m, n)) if A[i][i] != 0]


def exact_topology(data):
    B1 = data['boundary_1']
    B2 = data['boundary_2']
    n1 = len(B2)
    d1 = smith_diagonal(B1)
    d2 = smith_diagonal(B2)
    free_rank = n1 - len(d1) - len(d2)
    torsion = [d for d in d2 if d > 1]
    delta = math.prod(d2) if d2 else 1

    orders = {}
    for item in data['cycle_classes']:
        z = list(map(int, item['vector']))
        augmented = [list(map(int, B2[r])) + [z[r]] for r in range(n1)]
        da = smith_diagonal(augmented)
        if len(da) > len(d2):
            orders[item['name']] = 'infinite'
        else:
            delta_a = math.prod(da) if da else 1
            orders[item['name']] = delta // delta_a
    return {'homology': {'free_rank': free_rank, 'torsion': torsion}, 'class_orders': orders}


def nullspace(A, dim):
    # SVD with the expected nullity used to choose the final right-singular vectors.
    if dim == 0:
        return np.zeros((A.shape[1], 0), dtype=float)
    u, s, vh = np.linalg.svd(A, full_matrices=True)
    return vh[-dim:, :].T.copy()


def weighted_hodge(data):
    B1 = np.asarray(data['boundary_1'], dtype=float)
    B2 = np.asarray(data['boundary_2'], dtype=float)
    P = np.asarray(data['periods'], dtype=float)
    beta = P.shape[0]
    n1 = B1.shape[1]
    metrics_out = []

    for metric in data['metrics']:
        w = np.asarray(metric['edge_weights'], dtype=float)
        sqrtw = np.sqrt(w)
        invw = 1.0 / w

        # Harmonic basis: ker(B1) intersect ker(B2^T W), normalized by periods.
        A = np.vstack([B1, B2.T * w[None, :]])
        N = nullspace(A, beta)
        if beta:
            period_matrix = P @ N
            H = N @ np.linalg.solve(period_matrix, np.eye(beta))
        else:
            H = np.zeros((n1, 0), dtype=float)

        # W-orthogonal projection design matrices.
        WB2 = sqrtw[:, None] * B2
        C = invw[:, None] * B1.T
        WC = sqrtw[:, None] * C

        decomps = []
        for signal in metric['signals']:
            x = np.asarray(signal['vector'], dtype=float)
            y = sqrtw * x
            if B2.shape[1]:
                alpha, *_ = np.linalg.lstsq(WB2, y, rcond=None)
                b = B2 @ alpha
            else:
                b = np.zeros(n1)
            if B1.shape[0]:
                phi, *_ = np.linalg.lstsq(WC, y, rcond=None)
                c = C @ phi
            else:
                c = np.zeros(n1)
            if beta == 0:
                # The two weighted-orthogonal images fill C1. Complete the
                # projection by subtraction instead of creating cancellation
                # noise in a formally zero harmonic component.
                c = x - b
                h = np.zeros(n1)
            else:
                h = x - b - c
            decomps.append({
                'name': signal['name'],
                'boundary': b.tolist(),
                'harmonic': h.tolist(),
                'coboundary': c.tolist(),
            })

        metrics_out.append({
            'name': metric['name'],
            'harmonic_basis': [H[:, j].tolist() for j in range(beta)],
            'decompositions': decomps,
        })
    return metrics_out


# A filling records an integer 2-chain, not just the index of a homology class.
# Row and column operations are retained here because the Smith diagonal alone
# does not tell us which integer face coefficients make a boundary.
def diagonal_with_transforms(matrix):
    A = [list(map(int, row)) for row in matrix]
    m = len(A)
    n = len(A[0]) if m else 0
    U = [[int(i == j) for j in range(m)] for i in range(m)]
    V = [[int(i == j) for j in range(n)] for i in range(n)]

    def swap_rows(a, b):
        A[a], A[b] = A[b], A[a]
        U[a], U[b] = U[b], U[a]

    def swap_cols(a, b):
        for r in range(m):
            A[r][a], A[r][b] = A[r][b], A[r][a]
        for r in range(n):
            V[r][a], V[r][b] = V[r][b], V[r][a]

    def row_add(dst, src, q):
        A[dst] = [A[dst][c] + q * A[src][c] for c in range(n)]
        U[dst] = [U[dst][c] + q * U[src][c] for c in range(m)]

    def col_add(dst, src, q):
        for r in range(m):
            A[r][dst] += q * A[r][src]
        for r in range(n):
            V[r][dst] += q * V[r][src]

    k = 0
    while k < min(m, n):
        pos = None
        for r in range(k, m):
            for c in range(k, n):
                if A[r][c] and (pos is None or abs(A[r][c]) < abs(A[pos[0]][pos[1]])):
                    pos = r, c
        if pos is None:
            break
        swap_rows(k, pos[0])
        swap_cols(k, pos[1])
        while True:
            while True:
                changed = False
                for r in range(k + 1, m):
                    if A[r][k]:
                        q = A[r][k] // A[k][k]
                        row_add(r, k, -q)
                        if A[r][k] and abs(A[r][k]) < abs(A[k][k]):
                            swap_rows(r, k)
                        changed = True
                        break
                if changed:
                    continue
                for c in range(k + 1, n):
                    if A[k][c]:
                        q = A[k][c] // A[k][k]
                        col_add(c, k, -q)
                        if A[k][c] and abs(A[k][c]) < abs(A[k][k]):
                            swap_cols(c, k)
                        changed = True
                        break
                if not changed:
                    break
            p = A[k][k]
            bad = next(((r, c) for r in range(k + 1, m)
                        for c in range(k + 1, n) if A[r][c] % p), None)
            if bad is None:
                break
            row_add(k, bad[0], 1)
        if A[k][k] < 0:
            A[k] = [-v for v in A[k]]
            U[k] = [-v for v in U[k]]
        k += 1
    return A, U, V, k


def integer_fillings(data, orders):
    """General integral certificates followed by exact two-dimensional closest fills."""
    from fractions import Fraction
    from math import isqrt

    B2 = data['boundary_2']
    n1 = len(B2)
    n2 = len(B2[0]) if n1 else 0
    D, U, V, rank = diagonal_with_transforms(B2)
    nullity = n2 - rank
    if nullity > 2:
        raise ValueError('inputs with filling costs require ker(boundary_2) rank <= 2')
    nullbasis = [[V[r][j] for r in range(n2)] for j in range(rank, n2)]
    classes = {}
    for item in data['cycle_classes']:
        name = item['name']
        k = orders[name]
        if k == 'infinite':
            classes[name] = None
            continue
        b = [int(k) * int(z) for z in item['vector']]
        ub = [sum(U[r][c] * b[c] for c in range(n1)) for r in range(n1)]
        assert all(ub[r] == 0 for r in range(rank, n1))
        a = [0] * n2
        for r in range(rank):
            assert ub[r] % D[r][r] == 0
            a[r] = ub[r] // D[r][r]
        y0 = [sum(V[r][c] * a[c] for c in range(n2)) for r in range(n2)]
        assert all(sum(B2[r][j] * y0[j] for j in range(n2)) == b[r] for r in range(n1))
        classes[name] = y0

    def minimize(y0, basis, costs):
        def dot(v, u):
            return sum(int(w) * int(a) * int(b) for a, b, w in zip(v, u, costs))

        def pack(ts):
            return [y0[j] + sum(t * v[j] for t, v in zip(ts, basis)) for j in range(n2)]

        def select(current, candidate):
            cy = pack(candidate)
            e = dot(cy, cy)
            if current is None or (e, cy) < (current[0], current[1]):
                return e, cy, candidate
            return current

        if not basis:
            return y0, dot(y0, y0)
        if len(basis) == 1:
            u = basis[0]
            G = dot(u, u)
            mu = Fraction(-dot(u, y0), G)
            floor = mu.numerator // mu.denominator
            best = None
            for i in (floor, floor + 1):
                best = select(best, (i,))
            return best[1], best[0]

        u, v = basis
        G11, G12, G22 = dot(u, u), dot(u, v), dot(v, v)
        h1, h2 = dot(u, y0), dot(v, y0)
        det = G11 * G22 - G12 * G12
        assert det > 0
        center = Fraction(G12 * h2 - G22 * h1, det)
        i0 = center.numerator // center.denominator
        best = None
        for i in (i0, i0 + 1):
            jstar = Fraction(-h2 - G12 * i, G22)
            j0 = jstar.numerator // jstar.denominator
            for j in (j0, j0 + 1):
                best = select(best, (i, j))
        real_minimum = Fraction(dot(y0, y0), 1) - Fraction(
            G22 * h1 * h1 - 2 * G12 * h1 * h2 + G11 * h2 * h2, det)
        gap = Fraction(best[0], 1) - real_minimum
        assert gap >= 0
        # For every competitor of at most the incumbent energy, the first
        # coordinate lies in this interval. The second is minimized exactly
        # for each integer first coordinate; we need only its nearest two integers.
        radius_squared = gap * Fraction(G22, det)
        radius = isqrt((radius_squared.numerator + radius_squared.denominator - 1) // radius_squared.denominator) + 1
        lo = i0 - radius - 1
        hi = i0 + radius + 2
        if hi - lo > 500000:
            raise ValueError('filling search is impractically conditioned')
        for i in range(lo, hi + 1):
            if (Fraction(i) - center) ** 2 > radius_squared:
                continue
            jstar = Fraction(-h2 - G12 * i, G22)
            j0 = jstar.numerator // jstar.denominator
            for j in (j0, j0 + 1):
                best = select(best, (i, j))
        return best[1], best[0]

    answer = {}
    for metric in data['metrics']:
        costs = metric['face_costs']
        assert len(costs) == n2 and all(isinstance(w, int) and w > 0 for w in costs)
        filled = []
        for item in data['cycle_classes']:
            y0 = classes[item['name']]
            if y0 is None:
                filled.append({'name': item['name'], 'coefficients': None, 'energy': None})
            else:
                y, e = minimize(y0, nullbasis, costs)
                filled.append({'name': item['name'], 'coefficients': y, 'energy': e})
        answer[metric['name']] = filled
    return answer

from fractions import Fraction as F
from math import isqrt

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


def robust_pair_fillings(data):
    """Return a single coupled integer filling pair shared across every metric."""
    B2=data['boundary_2']
    n1=len(B2)
    n2=len(B2[0]) if n1 else 0
    D,U,V,rank=diagonal_with_transforms(B2)
    kernel=[[V[r][j] for r in range(n2)] for j in range(rank,n2)]
    assert len(kernel)<=2

    def particular(z):
        ub=[sum(U[i][j]*z[j] for j in range(n1)) for i in range(n1)]
        assert all(ub[i]==0 for i in range(rank,n1))
        a=[0]*n2
        for i in range(rank):
            assert ub[i]%D[i][i]==0
            a[i]=ub[i]//D[i][i]
        y=[sum(V[i][j]*a[j] for j in range(n2)) for i in range(n2)]
        assert all(sum(B2[i][j]*y[j] for j in range(n2))==z[i] for i in range(n1))
        return y

    answer=[]
    for req in data['paired_observations']:
        yleft=particular(req['left_cycle'])
        yright=particular(req['right_cycle'])
        opt=robust_coupled_optimum(yleft,yright,kernel,data['metrics'],req['bond_strength'])
        answer.append({'name':req['name'],
                       'left_coefficients':opt['left_coefficients'],
                       'right_coefficients':opt['right_coefficients'],
                       'worst_scaled_energy':opt['worst_scaled_energy'],
                       'total_scaled_energy':opt['total_scaled_energy']})
    return answer




def robust_group_optimum(particulars,kernel,metrics,couplings,area_modulus,area_residue,node_cap=2500000):
    """Exact minimax search for three coherent affine fillings with quartic area penalties.

    The positive quadratic node/disagreement terms form a coercive lower envelope.
    We enumerate every lattice point whose first-metric quadratic lower bound can still
    beat the incumbent, then evaluate the full nonlinear objective exactly.
    """
    from sympy import Matrix
    g=len(particulars);n2=len(particulars[0]) if particulars else 0
    assert g==3
    edge_data=[]
    for e in couplings:
        u=int(e['u']);v=int(e['v']);a=int(e['strength']);b=int(e['area_strength'])
        assert 0<=u<v<g and a>0 and b>0
        edge_data.append((u,v,a,b))
    assert len(edge_data)==3 and {(u,v) for u,v,_,_ in edge_data}=={(0,1),(0,2),(1,2)}

    # Extended quadratic representation: three node blocks plus one difference block per coupling.
    offset=[]
    for y in particulars: offset.extend(y)
    for u,v,a,b in edge_data:
        offset.extend([particulars[u][j]-particulars[v][j] for j in range(n2)])
    zero=[0]*n2
    raw=[]
    for node in range(g):
        for k in kernel:
            blocks=[]
            for i in range(g): blocks.extend(k if i==node else zero)
            for u,v,a,b in edge_data:
                if node==u: blocks.extend(k)
                elif node==v: blocks.extend([-x for x in k])
                else: blocks.extend(zero)
            raw.append(blocks)

    metric_weights=[];scales=[];cost_sums=[]
    for m in metrics:
        c=list(map(int,m['face_costs']))
        w=[]
        for _ in range(g): w.extend(c)
        for u,v,a,b in edge_data: w.extend([a*x for x in c])
        metric_weights.append(w)
        cost_sums.append(sum(c))
        scales.append(sum(c)**3)
    assert scales and all(x>0 for x in scales)
    basis=reduce_gram(raw,metric_weights[0]) if raw else []
    dim=len(basis)

    def reconstruct(t):
        return [offset[j]+sum(t[i]*basis[i][j] for i in range(dim)) for j in range(len(offset))]

    def full_energy(v, metric_index):
        # Reported scaled energy is quadratic/S + oriented_area/S^3.
        q=vecdot(v,v,metric_weights[metric_index])
        c=list(map(int,metrics[metric_index]['face_costs']))
        chains=[v[i*n2:(i+1)*n2] for i in range(g)]
        area_total=0
        for u,vv,a,b in edge_data:
            yu=chains[u]; yv=chains[vv]
            area=0
            for j in range(n2):
                uj=yu[j]; vj=yv[j]; cj=c[j]
                for k in range(j+1,n2):
                    det=uj*yv[k]-yu[k]*vj
                    area += cj*c[k]*det*det
            area_total += b*area
        return q*cost_sums[metric_index]**2 + area_total

    def congruence(v):
        chains=[v[i*n2:(i+1)*n2] for i in range(g)]
        total=0
        for u,w,a,b in edge_data:
            left,right=chains[u],chains[w]
            total+=b*sum(left[j]*right[k]-left[k]*right[j]
                         for j in range(n2) for k in range(j+1,n2))
        return total % area_modulus == area_residue

    def score(v):
        es=[full_energy(v,i) for i in range(len(metrics))]
        scaled=[F(e,s) for e,s in zip(es,scales)]
        return (max(scaled),sum(scaled),v[:g*n2])

    if dim==0:
        v=reconstruct([]);sc=score(v)
        return v[:g*n2],sc[0],sc[1],1

    def nearest_plane(w):
        G=Matrix([[vecdot(a,b,w) for b in basis] for a in basis]);h=Matrix([vecdot(offset,b,w) for b in basis])
        mu=[F(x) for x in G.inv()*(-h)]
        U=[[F(0)]*dim for _ in range(dim)];D=[]
        for i in range(dim):
            di=F(G[i,i])-sum(D[k]*U[k][i]**2 for k in range(i));D.append(di);U[i][i]=1
            for j in range(i+1,dim):U[i][j]=(F(G[i,j])-sum(D[k]*U[k][i]*U[k][j] for k in range(i)))/di
        t=[0]*dim
        for i in range(dim-1,-1,-1):
            c=mu[i]-sum(U[i][j]*(F(t[j])-mu[j]) for j in range(i+1,dim));t[i]=int(nearest(c))
        return t

    initials=[[0]*dim]+[nearest_plane(w) for w in metric_weights]
    feasible_starts=[]
    # A small deterministic neighborhood supplies a feasible incumbent before
    # the exact lower-bound enumeration starts. Every input promises feasibility.
    for radius in itertools.count():
        for center in initials:
            for delta in itertools.product(range(-radius,radius+1),repeat=dim):
                if max(map(abs,delta),default=0)!=radius:continue
                t=[center[i]+delta[i] for i in range(dim)]
                if congruence(reconstruct(t)):
                    feasible_starts.append(t)
        if feasible_starts:break
    if not feasible_starts:raise RuntimeError('no nearby feasible lattice seed')
    best=min([(score(reconstruct(t)),t[:]) for t in feasible_starts],key=lambda x:x[0])

    # Complete enumeration uses only the first metric's quadratic part as a lower bound.
    G=Matrix([[vecdot(a,b,metric_weights[0]) for b in basis] for a in basis])
    h=Matrix([vecdot(offset,b,metric_weights[0]) for b in basis]);mu=[F(x) for x in G.inv()*(-h)]
    real_min=F(vecdot(offset,offset,metric_weights[0]))+sum(F(h[i])*mu[i] for i in range(dim));assert real_min>=0
    U=[[F(0)]*dim for _ in range(dim)];D=[]
    for i in range(dim):
        di=F(G[i,i])-sum(D[k]*U[k][i]**2 for k in range(i));assert di>0;D.append(di);U[i][i]=1
        for j in range(i+1,dim):U[i][j]=(F(G[i,j])-sum(D[k]*U[k][i]*U[k][j] for k in range(i)))/di
    nodes=[0];ts=[0]*dim
    def recurse(i,partial):
        nonlocal best
        nodes[0]+=1
        if nodes[0]>node_cap:raise RuntimeError(f'nonlinear group sphere search too large: {node_cap}')
        if i<0:
            point=reconstruct(ts)
            if congruence(point):
                cand=score(point)
                if cand<best[0]:best=(cand,ts[:])
            return
        rem=best[0][0]*cost_sums[0]-real_min-partial
        if rem<0:return
        c=mu[i]-sum(U[i][j]*(F(ts[j])-mu[j]) for j in range(i+1,dim))
        bound=rem/D[i]
        radius=isqrt((bound.numerator+bound.denominator-1)//bound.denominator)+1
        lo=(c.numerator//c.denominator)-radius;hi=(c.numerator//c.denominator)+radius+1
        for q in sorted(range(lo,hi+1),key=lambda k:(abs(F(k)-c),k)):
            inc=D[i]*(F(q)-c)**2
            if inc<=rem:
                ts[i]=q;recurse(i-1,partial+inc)
    recurse(dim-1,F(0))
    v=reconstruct(best[1]);sc=score(v);assert sc==best[0]
    return v[:g*n2],sc[0],sc[1],nodes[0]


def coherent_group_fillings(data):
    B2=data['boundary_2'];n1=len(B2);n2=len(B2[0]) if n1 else 0
    D,U,V,rank=diagonal_with_transforms(B2)
    kernel=[[V[r][j] for r in range(n2)] for j in range(rank,n2)]
    assert len(kernel)<=2
    def particular(z):
        ub=[sum(U[i][j]*z[j] for j in range(n1)) for i in range(n1)]
        assert all(ub[i]==0 for i in range(rank,n1))
        a=[0]*n2
        for i in range(rank):assert ub[i]%D[i][i]==0;a[i]=ub[i]//D[i][i]
        y=[sum(V[i][j]*a[j] for j in range(n2)) for i in range(n2)]
        assert all(sum(B2[i][j]*y[j] for j in range(n2))==z[i] for i in range(n1))
        return y
    out=[]
    for req in data.get('filling_groups',[]):
        ps=[particular(z) for z in req['cycles']]
        flat,worst,total,visited=robust_group_optimum(ps,kernel,data['metrics'],req['couplings'],int(req['area_modulus']),int(req['area_residue']))
        coeff=[flat[i*n2:(i+1)*n2] for i in range(len(ps))]
        out.append({'name':req['name'],'coefficients':coeff,
                    'worst_scaled_energy':[worst.numerator,worst.denominator],
                    'total_scaled_energy':[total.numerator,total.denominator]})
    return out

def solve(data):
    topo = exact_topology(data)
    fillings = integer_fillings(data, topo['class_orders'])
    metrics = weighted_hodge(data)
    for metric in metrics:
        metric['fillings'] = fillings[metric['name']]
    return {
        'homology': topo['homology'],
        'class_orders': topo['class_orders'],
        'metrics': metrics,
        'robust_fillings': robust_pair_fillings(data),
        'group_fillings': coherent_group_fillings(data),
    }


def main():
    if len(sys.argv) != 3:
        raise SystemExit('usage: solver.py INPUT.json OUTPUT.json')
    inp = Path(sys.argv[1])
    out = Path(sys.argv[2])
    data = json.loads(inp.read_text())
    result = solve(data)
    out.write_text(json.dumps(result, separators=(',', ':')), encoding='utf-8')


if __name__ == '__main__':
    main()
