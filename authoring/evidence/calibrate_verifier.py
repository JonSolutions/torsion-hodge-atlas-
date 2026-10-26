#!/usr/bin/env python3
"""Reproduce numerical tolerance calibration for tests/checker.py.

This is authoring evidence only; it is not copied into the agent environment or used by
verification.  Ratios below are residual divided by the exact checker tolerance, so <= 1
passes that particular inequality.
"""
import importlib.util
import json
import math
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('ref', ROOT/'solution/reference_solver.py')
ref=importlib.util.module_from_spec(spec); spec.loader.exec_module(ref)

VECTOR_TOL=2e-7
SCALAR_TOL=3e-7
ENERGY_TOL=4e-7


def _svd_project(A, y):
    if A.shape[1] == 0:
        return np.zeros_like(y)
    U, s, _ = np.linalg.svd(A, full_matrices=False)
    if not s.size:
        return np.zeros_like(y)
    tol=np.finfo(float).eps*max(A.shape)*s[0]
    r=int(np.sum(s>tol))
    return U[:, :r] @ (U[:, :r].T @ y) if r else np.zeros_like(y)


def _independent_harmonic_kkt(B1, P, w, beta):
    """Minimum-W-energy representatives with prescribed periods.

    The row-space basis from an SVD removes dependent B1 rows before the KKT Schur solve.
    This is deliberately different from the reference's stacked closure/co-closure nullspace.
    """
    if beta == 0:
        return np.zeros((B1.shape[1], 0))
    _, s, vh=np.linalg.svd(B1, full_matrices=False)
    tol=np.finfo(float).eps*max(B1.shape)*(s[0] if s.size else 0.0)
    r=int(np.sum(s>tol))
    R=vh[:r, :]
    C=np.vstack([R, P])
    Winv=np.diag(1.0/w)
    Schur=C @ Winv @ C.T
    H=[]
    for j in range(beta):
        rhs=np.concatenate([np.zeros(r), np.eye(beta)[:, j]])
        lam=np.linalg.solve(Schur, rhs)
        H.append(Winv @ C.T @ lam)
    return np.column_stack(H)


def independent_correct(data):
    """Independent correct numerical method used only for calibration.

    Harmonic representatives come from a constrained minimum-energy KKT solve. Boundary and
    coboundary projections use rank-revealing SVD projectors in whitened coordinates.
    """
    topo=ref.exact_topology(data)
    B1=np.asarray(data['boundary_1'], float)
    B2=np.asarray(data['boundary_2'], float)
    P=np.asarray(data['periods'], float)
    beta=topo['homology']['free_rank']
    metrics=[]
    for metric in data['metrics']:
        w=np.asarray(metric['edge_weights'], float)
        sw=np.sqrt(w); isw=1.0/sw
        H=_independent_harmonic_kkt(B1, P, w, beta)
        boundary_design=sw[:, None]*B2
        coboundary_design=(B1*isw[None, :]).T
        ds=[]
        for signal in metric['signals']:
            x=np.asarray(signal['vector'], float)
            y=sw*x
            b=isw*_svd_project(boundary_design, y)
            c=isw*_svd_project(coboundary_design, y)
            h=x-b-c
            ds.append({'name':signal['name'], 'boundary':b.tolist(), 'harmonic':h.tolist(), 'coboundary':c.tolist()})
        metrics.append({'name':metric['name'], 'harmonic_basis':[H[:,j].tolist() for j in range(beta)], 'decompositions':ds})
    return {'homology':topo['homology'], 'class_orders':topo['class_orders'], 'metrics':metrics}


def laplacian_eig_baseline(data):
    """Tempting but numerically fragile direct eigensolve of the nonsymmetric Hodge matrix."""
    topo=ref.exact_topology(data)
    B1=np.asarray(data['boundary_1'], float); B2=np.asarray(data['boundary_2'], float); P=np.asarray(data['periods'], float)
    beta=topo['homology']['free_rank']; n1=B1.shape[1]; metrics=[]
    for metric in data['metrics']:
        w=np.asarray(metric['edge_weights'], float); W=np.diag(w); Wi=np.diag(1.0/w)
        L=B2@B2.T@W + Wi@B1.T@B1
        evals,V=np.linalg.eig(L)
        N=np.real(V[:, np.argsort(np.abs(evals))[:beta]])
        H=N@np.linalg.solve(P@N, np.eye(beta)) if beta else np.zeros((n1,0))
        sw=np.sqrt(w); boundary_design=sw[:,None]*B2; C=(1.0/w)[:,None]*B1.T; coboundary_design=sw[:,None]*C
        ds=[]
        for signal in metric['signals']:
            x=np.asarray(signal['vector'], float); y=sw*x
            if B2.shape[1]:
                a,*_=np.linalg.lstsq(boundary_design,y,rcond=None); b=B2@a
            else: b=np.zeros(n1)
            if B1.shape[0]:
                a,*_=np.linalg.lstsq(coboundary_design,y,rcond=None); c=C@a
            else: c=np.zeros(n1)
            h=x-b-c
            ds.append({'name':signal['name'], 'boundary':b.tolist(), 'harmonic':h.tolist(), 'coboundary':c.tolist()})
        metrics.append({'name':metric['name'], 'harmonic_basis':[H[:,j].tolist() for j in range(beta)], 'decompositions':ds})
    return {'homology':topo['homology'], 'class_orders':topo['class_orders'], 'metrics':metrics}


def pinv_normal_equations_baseline(data):
    """Tempting normal-equation/pseudoinverse projection baseline."""
    topo=ref.exact_topology(data)
    B1=np.asarray(data['boundary_1'], float); B2=np.asarray(data['boundary_2'], float); P=np.asarray(data['periods'], float)
    beta=topo['homology']['free_rank']; n1=B1.shape[1]; metrics=[]
    for metric in data['metrics']:
        w=np.asarray(metric['edge_weights'], float)
        A=np.vstack([B1, B2.T*w[None,:]])
        _,_,vh=np.linalg.svd(A, full_matrices=True)
        N=vh[-beta:,:].T if beta else np.zeros((n1,0))
        H=N@np.linalg.solve(P@N,np.eye(beta)) if beta else N
        ds=[]
        for signal in metric['signals']:
            x=np.asarray(signal['vector'],float)
            if B2.shape[1]:
                G=B2.T@(w[:,None]*B2); b=B2@(np.linalg.pinv(G)@(B2.T@(w*x)))
            else: b=np.zeros(n1)
            if B1.shape[0]:
                G=(B1*(1.0/w)[None,:])@B1.T; c=(1.0/w)*(B1.T@(np.linalg.pinv(G)@(B1@x)))
            else: c=np.zeros(n1)
            h=x-b-c
            ds.append({'name':signal['name'], 'boundary':b.tolist(), 'harmonic':h.tolist(), 'coboundary':c.tolist()})
        metrics.append({'name':metric['name'], 'harmonic_basis':[H[:,j].tolist() for j in range(beta)], 'decompositions':ds})
    return {'homology':topo['homology'], 'class_orders':topo['class_orders'], 'metrics':metrics}


def ratios(case, ans):
    B1=np.asarray(case['boundary_1'],float); B2=np.asarray(case['boundary_2'],float); P=np.asarray(case['periods'],float)
    beta=ans['homology']['free_rank']; n1=B1.shape[1]; out=[]
    def add(name, normalized_residual, tol): out.append((name, float(normalized_residual/tol), float(normalized_residual), tol))
    for minput,mout in zip(case['metrics'],ans['metrics']):
        w=np.asarray(minput['edge_weights'],float)
        H=np.column_stack([np.asarray(v,float) for v in mout['harmonic_basis']]) if beta else np.zeros((n1,0))
        if beta:
            add('basis_closure', np.linalg.norm(B1@H)/max(1.0,np.linalg.norm(B1)*np.linalg.norm(H)), VECTOR_TOL)
            add('basis_coclosure', np.linalg.norm(B2.T@(w[:,None]*H))/max(1.0,np.linalg.norm(B2)*np.max(w)*np.linalg.norm(H)), VECTOR_TOL)
            add('basis_period', np.linalg.norm(P@H-np.eye(beta))/max(1.0,np.linalg.norm(P)*np.linalg.norm(H)), VECTOR_TOL)
        for sinput,d in zip(minput['signals'],mout['decompositions']):
            x=np.asarray(sinput['vector'],float); b=np.asarray(d['boundary']); h=np.asarray(d['harmonic']); c=np.asarray(d['coboundary'])
            add('reconstruction', np.linalg.norm(x-b-h-c)/max(1.0,np.linalg.norm(x)), VECTOR_TOL)
            if B2.shape[1]:
                coef,*_=np.linalg.lstsq(B2,b,rcond=None); rb=b-B2@coef
            else: rb=b
            add('boundary_subspace', np.linalg.norm(rb)/max(1.0,np.linalg.norm(b)), VECTOR_TOL)
            add('harmonic_closure', np.linalg.norm(B1@h)/max(1.0,np.linalg.norm(B1)*np.linalg.norm(h)), VECTOR_TOL)
            add('harmonic_coclosure', np.linalg.norm(B2.T@(w*h))/max(1.0,np.linalg.norm(B2)*np.max(w)*np.linalg.norm(h)), VECTOR_TOL)
            if beta:
                a=P@h; add('harmonic_span', np.linalg.norm(h-H@a)/max(1.0,np.linalg.norm(h)), VECTOR_TOL)
            wc=w*c
            if B1.shape[0]:
                phi,*_=np.linalg.lstsq(B1.T,wc,rcond=None); rc=wc-B1.T@phi
            else: rc=wc
            add('coboundary_subspace', np.linalg.norm(rc)/max(1.0,np.linalg.norm(wc)), VECTOR_TOL)
            wb=w*b; wh=w*h; wc2=w*c
            escale=max(1.0, math.sqrt(max(0.0,float(b@wb))*max(0.0,float(h@wh))), math.sqrt(max(0.0,float(b@wb))*max(0.0,float(c@wc2))), math.sqrt(max(0.0,float(h@wh))*max(0.0,float(c@wc2))))
            add('orth_bh', abs(float(b@wh))/escale, SCALAR_TOL)
            add('orth_bc', abs(float(b@wc2))/escale, SCALAR_TOL)
            add('orth_hc', abs(float(h@wc2))/escale, SCALAR_TOL)
            ex=float(x@(w*x)); parts=float(b@wb+h@wh+c@wc2)
            add('energy', abs(ex-parts)/max(1.0,abs(ex),abs(parts)), ENERGY_TOL)
    return sorted(out, key=lambda z:z[1], reverse=True)


def main():
    methods=[
        ('reference', ref.solve),
        ('independent_correct_kkt_svd', independent_correct),
        ('direct_nonsymmetric_laplacian_eig', laplacian_eig_baseline),
        ('pinv_normal_equations', pinv_normal_equations_baseline),
    ]
    print('Tolerance calibration for tests/checker.py')
    print(f'vector={VECTOR_TOL:g} scalar={SCALAR_TOL:g} energy={ENERGY_TOL:g}')
    print('ratio = normalized residual / checker tolerance; ratio <= 1 passes that inequality.')
    for method,fn in methods:
        global_worst=None
        print(f'\n[{method}]')
        for cp in sorted((ROOT/'tests/cases').glob('atlas_*.json')):
            case=json.loads(cp.read_text()); ans=fn(case); worst=ratios(case,ans)[0]
            print(f'{cp.stem}: ratio={worst[1]:.9g} residual={worst[2]:.9g} tol={worst[3]:.9g} check={worst[0]}')
            item=(worst[1], cp.stem, worst[0], worst[2], worst[3])
            if global_worst is None or item[0] > global_worst[0]: global_worst=item
        r,c,n,res,tol=global_worst
        print(f'overall: ratio={r:.9g} residual={res:.9g} tol={tol:.9g} case={c} check={n}')

if __name__=='__main__':
    main()
