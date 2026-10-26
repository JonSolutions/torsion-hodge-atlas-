import ctypes
from fractions import Fraction
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import numpy as np

UID=10001
GID=10001
SOLVER=Path('/app/solver.py')


def _preexec():
    os.setsid()
    libc=ctypes.CDLL(None)
    PR_SET_NO_NEW_PRIVS=38
    libc.prctl(PR_SET_NO_NEW_PRIVS,1,0,0,0)
    os.setgroups([])
    os.setgid(GID)
    os.setuid(UID)


def kill_candidate_processes():
    # Kill any process still owned by the candidate uid, including one that detached.
    proc=Path('/proc')
    for p in proc.iterdir():
        if not p.name.isdigit():
            continue
        try:
            st=p.stat()
            if st.st_uid==UID and int(p.name)!=os.getpid():
                os.kill(int(p.name), signal.SIGKILL)
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            pass


def run_solver(case_path, timeout=60):
    assert SOLVER.is_file(), 'missing /app/solver.py'
    os.chmod(SOLVER,0o555)
    run=Path(tempfile.mkdtemp(prefix='torsion_hodge_'))
    try:
        inp=run/'input.json'; out=run/'output.json'
        shutil.copyfile(case_path,inp)
        os.chown(run,UID,GID); os.chmod(run,0o700)
        os.chown(inp,UID,GID); os.chmod(inp,0o400)
        env={'PATH':os.environ.get('PATH','/usr/local/bin:/usr/bin:/bin'),
             'PYTHONPATH':'','HOME':str(run),'TMPDIR':str(run),
             'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1'}
        p=subprocess.Popen([sys.executable,str(SOLVER),str(inp),str(out)],cwd=run,env=env,
                           stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,preexec_fn=_preexec)
        try:
            stdout,stderr=p.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            try: os.killpg(p.pid,signal.SIGKILL)
            except ProcessLookupError: pass
            stdout,stderr=p.communicate()
            raise AssertionError(f'solver timed out after {timeout}s')
        finally:
            kill_candidate_processes()
        assert p.returncode==0, f'solver exited {p.returncode}; stderr={stderr[-2000:]}'
        assert out.is_file(), 'solver did not create output JSON'
        raw=out.read_text()
        assert len(raw)<=5_000_000, 'output too large'
        try:
            ans=json.loads(raw)
        except Exception as e:
            raise AssertionError(f'invalid output JSON: {e}')
        return ans
    finally:
        kill_candidate_processes()
        shutil.rmtree(run,ignore_errors=True)


def finite_vector(obj,n,label):
    assert isinstance(obj,list) and len(obj)==n, f'{label} must be a length-{n} list'
    try: a=np.asarray(obj,dtype=float)
    except Exception as e: raise AssertionError(f'{label} is not numeric: {e}')
    assert a.shape==(n,) and np.all(np.isfinite(a)), f'{label} contains non-finite values'
    return a


def scaled_norm_ok(v, scale, atol=2e-7):
    return float(np.linalg.norm(v)) <= atol * max(1.0,float(scale))


def scalar_ok(v, scale, atol=3e-7):
    return abs(float(v)) <= atol*max(1.0,float(scale))


def check_output(case, expected, ans, expected_fillings, expected_robust, expected_group):
    assert isinstance(ans,dict) and set(ans)=={'homology','class_orders','metrics','robust_fillings','group_fillings'}, 'wrong top-level keys'
    hom=ans['homology']
    assert isinstance(hom,dict) and set(hom)=={'free_rank','torsion'}, 'wrong homology schema'
    assert type(hom['free_rank']) is int, 'free_rank must be an integer'
    assert isinstance(hom['torsion'],list) and all(type(x) is int and x>1 for x in hom['torsion']), 'torsion must contain integer invariant factors > 1'
    assert hom==expected['homology'], f'exact homology mismatch: got {hom}'
    orders=ans['class_orders']
    assert isinstance(orders,dict) and orders==expected['class_orders'], f'class order mismatch: got {orders}'

    robust=ans['robust_fillings']
    requests=case['paired_observations']
    assert isinstance(robust,list) and len(robust)==len(requests), 'wrong robust filling count'
    assert isinstance(expected_robust,list) and len(expected_robust)==len(requests), 'sealed robust oracle count mismatch'
    n2=len(case['boundary_2'][0]) if case['boundary_2'] else 0
    for req,found,required in zip(requests,robust,expected_robust):
        assert isinstance(found,dict) and set(found)=={
            'name','left_coefficients','right_coefficients','worst_scaled_energy','total_scaled_energy'
        }, 'wrong robust filling schema'
        assert found['name']==req['name']==required['name'], 'robust request order/name mismatch'
        yl=found['left_coefficients'];yr=found['right_coefficients']
        for label,y,b in [('left',yl,req['left_cycle']),('right',yr,req['right_cycle'])]:
            assert isinstance(y,list) and len(y)==n2 and all(type(v) is int for v in y), f'{label} robust filling is not an exact integer 2-chain'
            assert all(sum(int(a)*int(t) for a,t in zip(row,y))==int(target)
                       for row,target in zip(case['boundary_2'],b)), f'{label} robust filling has wrong integer boundary'
        bond=req['bond_strength']
        assert type(bond) is int and bond>0
        scaled=[]
        for metric in case['metrics']:
            costs=metric['face_costs'];scale=sum(costs)
            assert scale>0
            energy=sum(int(cost)*(
                int(a)**2 + int(b)**2 + bond*(int(a)-int(b))**2
            ) for cost,a,b in zip(costs,yl,yr))
            scaled.append(Fraction(energy,scale))
        actual=(max(scaled),sum(scaled))
        for field,value in zip(('worst_scaled_energy','total_scaled_energy'),actual):
            reported=found[field]
            assert isinstance(reported,list) and len(reported)==2 and all(type(v) is int for v in reported), f'{field} must be an exact integer fraction'
            assert reported[1]>0 and math.gcd(reported[0],reported[1])==1, f'{field} is not in reduced form'
            assert Fraction(*reported)==value, f'{field} does not match the recomputed metric energies'
        assert found==required, 'robust filling is not the globally minimal canonical shared integer pair'

    group_out=ans['group_fillings']
    groups=case.get('filling_groups',[])
    assert isinstance(group_out,list) and len(group_out)==len(groups), 'wrong group filling count'
    assert isinstance(expected_group,list) and len(expected_group)==len(groups), 'sealed group oracle count mismatch'
    for req,found,required in zip(groups,group_out,expected_group):
        assert isinstance(found,dict) and set(found)=={'name','coefficients','worst_scaled_energy','total_scaled_energy'}, 'wrong group filling schema'
        assert found['name']==req['name']==required['name'], 'coupled group order/name mismatch'
        chains=found['coefficients']
        assert isinstance(chains,list) and len(chains)==len(req['cycles']), 'wrong group chain count'
        for y,z in zip(chains,req['cycles']):
            assert isinstance(y,list) and len(y)==n2 and all(type(v) is int for v in y), 'group filling is not an exact integer 2-chain'
            assert all(sum(int(a)*int(t) for a,t in zip(row,y))==int(target)
                       for row,target in zip(case['boundary_2'],z)), 'group filling has wrong integer boundary'
        assert len(chains)==3, 'coherent group must contain exactly three chains'
        assert len(req['couplings'])==3, 'coherent group must contain every pair coupling'
        assert {(int(e['u']),int(e['v'])) for e in req['couplings']}=={(0,1),(0,2),(1,2)}, 'coherent group coupling graph must be complete'
        modulus=req['area_modulus']; residue=req['area_residue']
        assert type(modulus) is int and modulus>=2 and type(residue) is int and 0<=residue<modulus, 'invalid group congruence fields'
        area_sum=0
        for edge in req['couplings']:
            left,right=chains[int(edge['u'])],chains[int(edge['v'])]
            area_sum+=int(edge['area_strength'])*sum(left[j]*right[k]-left[k]*right[j]
                for j in range(n2) for k in range(j+1,n2))
        assert area_sum % modulus==residue, 'nonlinear group violates the required oriented-area congruence'
        scaled=[]
        for metric in case['metrics']:
            costs=metric['face_costs'];S=sum(costs);Q=0;A=0
            assert S>0
            for y in chains:
                Q+=sum(int(c)*int(t)*int(t) for c,t in zip(costs,y))
            for edge in req['couplings']:
                u=int(edge['u']);v=int(edge['v']);a=int(edge['strength']);b=int(edge['area_strength'])
                assert 0<=u<v<len(chains) and a>0 and b>0
                Q+=a*sum(int(c)*(int(x)-int(y))**2 for c,x,y in zip(costs,chains[u],chains[v]))
                yu=chains[u];yv=chains[v]
                area=0
                for j in range(n2):
                    for k in range(j+1,n2):
                        det=int(yu[j])*int(yv[k])-int(yu[k])*int(yv[j])
                        area += int(costs[j])*int(costs[k])*det*det
                A += b*area
            scaled.append(Fraction(Q*S*S + A, S*S*S))
        actual=(max(scaled),sum(scaled))
        for field,value in zip(('worst_scaled_energy','total_scaled_energy'),actual):
            reported=found[field]
            assert isinstance(reported,list) and len(reported)==2 and all(type(v) is int for v in reported), f'{field} must be an exact integer fraction'
            assert reported[1]>0 and math.gcd(reported[0],reported[1])==1, f'{field} is not in reduced form'
            assert Fraction(*reported)==value, f'{field} does not match recomputed group energies'
        assert found==required, 'group filling is not the globally minimal canonical joint integer family'

    B1=np.asarray(case['boundary_1'],dtype=float)
    B2=np.asarray(case['boundary_2'],dtype=float)
    P=np.asarray(case['periods'],dtype=float)
    beta=expected['homology']['free_rank']; n1=B1.shape[1]
    assert isinstance(ans['metrics'],list) and len(ans['metrics'])==len(case['metrics']), 'wrong metric count'

    for minput,mout in zip(case['metrics'],ans['metrics']):
        assert isinstance(mout,dict) and set(mout)=={'name','harmonic_basis','decompositions','fillings'}, 'wrong metric schema'
        assert mout['name']==minput['name'], 'metric order/name mismatch'
        fillings = mout['fillings']
        assert isinstance(fillings,list) and len(fillings)==len(case['cycle_classes']), 'wrong integer filling count'
        expected_list = expected_fillings[minput['name']]
        assert len(expected_list)==len(fillings), 'sealed filling oracle count mismatch'
        n2 = len(case['boundary_2'][0]) if case['boundary_2'] else 0
        face_costs = minput['face_costs']
        assert len(face_costs)==n2 and all(type(c) is int and c>0 for c in face_costs)
        for cin, found, required in zip(case['cycle_classes'],fillings,expected_list):
            assert isinstance(found,dict) and set(found)=={'name','coefficients','energy'}, 'wrong filling schema'
            assert found['name']==cin['name']==required['name'], 'filling class order/name mismatch'
            k=orders[cin['name']]
            if k=='infinite':
                assert found['coefficients'] is None and found['energy'] is None, 'infinite class cannot be filled'
                continue
            y=found['coefficients']
            assert isinstance(y,list) and len(y)==n2 and all(type(v) is int for v in y), 'filling requires exact integer coefficients'
            assert type(found['energy']) is int, 'filling energy must be an exact integer'
            for row,z in zip(case['boundary_2'],cin['vector']):
                assert sum(int(a)*int(b) for a,b in zip(row,y)) == int(k)*int(z), 'filling does not bound its class multiple'
            energy=sum(int(c)*int(t)*int(t) for c,t in zip(face_costs,y))
            assert energy==found['energy'], 'wrong reported filling energy'
            assert y==required['coefficients'] and energy==required['energy'], 'filling is not the globally minimal canonical integer 2-chain'

        w=np.asarray(minput['edge_weights'],dtype=float)
        assert np.all(w>0)
        hb=mout['harmonic_basis']
        assert isinstance(hb,list) and len(hb)==beta, f'harmonic_basis must have {beta} vectors'
        H=np.column_stack([finite_vector(v,n1,'harmonic basis vector') for v in hb]) if beta else np.zeros((n1,0))
        if beta:
            closure=B1@H
            coclosure=B2.T@(w[:,None]*H)
            assert scaled_norm_ok(closure,np.linalg.norm(B1)*np.linalg.norm(H)), 'harmonic basis is not closed'
            assert scaled_norm_ok(coclosure,np.linalg.norm(B2)*np.max(w)*np.linalg.norm(H)), 'harmonic basis is not metric co-closed'
            per=P@H-np.eye(beta)
            assert scaled_norm_ok(per,np.linalg.norm(P)*np.linalg.norm(H)), 'harmonic basis does not have the required periods'

        ds=mout['decompositions']
        assert isinstance(ds,list) and len(ds)==len(minput['signals']), 'wrong decomposition count'
        for sinput,d in zip(minput['signals'],ds):
            assert isinstance(d,dict) and set(d)=={'name','boundary','harmonic','coboundary'}, 'wrong decomposition schema'
            assert d['name']==sinput['name'], 'signal order/name mismatch'
            x=np.asarray(sinput['vector'],dtype=float)
            b=finite_vector(d['boundary'],n1,'boundary')
            h=finite_vector(d['harmonic'],n1,'harmonic')
            c=finite_vector(d['coboundary'],n1,'coboundary')
            xscale=np.linalg.norm(x)
            assert scaled_norm_ok(x-b-h-c,xscale), 'components do not reconstruct the signal'

            # Boundary subspace membership.
            if B2.shape[1]:
                coef,*_=np.linalg.lstsq(B2,b,rcond=None); rb=b-B2@coef
            else: rb=b
            assert scaled_norm_ok(rb,np.linalg.norm(b)), 'boundary component is outside im(boundary_2)'

            # Harmonic defining equations and span of the normalized harmonic basis.
            assert scaled_norm_ok(B1@h,np.linalg.norm(B1)*np.linalg.norm(h)), 'harmonic component is not closed'
            assert scaled_norm_ok(B2.T@(w*h),np.linalg.norm(B2)*np.max(w)*np.linalg.norm(h)), 'harmonic component is not metric co-closed'
            if beta:
                a=P@h
                assert scaled_norm_ok(h-H@a,np.linalg.norm(h)), 'harmonic component is outside the normalized harmonic subspace'
            else:
                assert scaled_norm_ok(h,1.0), 'nonzero harmonic component when beta is zero'

            # Metric-dependent coboundary: W c must lie in im(B1^T).
            wc=w*c
            if B1.shape[0]:
                phi,*_=np.linalg.lstsq(B1.T,wc,rcond=None); rc=wc-B1.T@phi
            else: rc=wc
            assert scaled_norm_ok(rc,np.linalg.norm(wc)), 'coboundary violates the inverse-metric adjoint subspace'

            # W-orthogonality of the three Hodge summands.
            wb=w*b; wh=w*h; wc2=w*c
            escale=max(1.0,math.sqrt(max(0.0,float(b@wb))*max(0.0,float(h@wh))),
                       math.sqrt(max(0.0,float(b@wb))*max(0.0,float(c@wc2))),
                       math.sqrt(max(0.0,float(h@wh))*max(0.0,float(c@wc2))))
            assert scalar_ok(b@wh,escale), 'boundary and harmonic components are not W-orthogonal'
            assert scalar_ok(b@wc2,escale), 'boundary and coboundary components are not W-orthogonal'
            assert scalar_ok(h@wc2,escale), 'harmonic and coboundary components are not W-orthogonal'

            # Pythagorean energy identity in the supplied edge metric.
            ex=float(x@(w*x)); parts=float(b@wb+h@wh+c@wc2)
            assert abs(ex-parts)<=4e-7*max(1.0,abs(ex),abs(parts)), 'weighted energy identity fails'
