#!/usr/bin/env python3
"""Fixed independent paired boundary observations. Maintains all v5 inputs untouched."""

# Each coordinate list is in the known generated oriented 2-cell basis. Its
# final two entries are zero; only its actual B2-image enters public data.
SPECS = {
    'atlas_01': [
        (49,[1,1,2,1,-1,0,0],[0,1,0,-2,1,0,0]),
        (49,[-2,-1,-1,1,-1,0,0],[0,-2,2,2,1,0,0]),
    ],
    'atlas_02': [
        (49,[-1,0,-2,1,1,0,0],[2,1,1,-2,2,0,0]),
        (17,[-2,-2,1,-1,-1,0,0],[-2,-2,2,0,1,0,0]),
    ],
    'atlas_03': [
        (49,[0,0,-1,-1,1,-2,0,-2,0,0,0,0],[0,-1,0,2,0,0,-1,0,-1,0,0,0]),
        (49,[0,0,-2,0,-2,-2,-1,-1,-1,2,0,0],[-1,-1,0,-2,2,-1,-2,1,0,-1,0,0]),
    ],
    'atlas_04': [(7,[0,0],[0,0])],
    'atlas_05': [
        (49,[1,2,1,0,-1,0,1,1,0,2,1,2,-1,0,0],[2,2,0,2,2,0,0,-1,0,0,-2,-2,-2,0,0]),
        (49,[-2,-1,0,-1,-2,-2,2,2,1,-1,-2,1,2,0,0],[-1,1,-1,-2,-1,1,-1,0,0,2,1,-2,2,0,0]),
    ],
    'example': [(49,[0,0,-1,0,0,0],[0,-2,-2,-1,0,0])],
}


def attach_requests(case,private,name):
    B2=case['boundary_2']
    n2=len(B2[0]) if B2 else 0
    basis=private['U2']
    out=[]
    for i,(bond,L,R) in enumerate(SPECS[name],1):
        assert len(L)==len(R)==n2
        def boundary(q):
            y=[sum(basis[j][k]*q[k] for k in range(n2)) for j in range(n2)]
            return [sum(int(v)*int(t) for v,t in zip(row,y)) for row in B2]
        bL,bR=boundary(L),boundary(R)
        assert all(sum(u*v for u,v in zip(row,bL))==0 for row in case['boundary_1'])
        assert all(sum(u*v for u,v in zip(row,bR))==0 for row in case['boundary_1'])
        out.append({'name':f'pair_{i}', 'left_cycle':bL, 'right_cycle':bR,
                    'bond_strength':int(bond)})
    case['paired_observations']=out
    return case


def expected_for_name(case,private,name):
    from paired_oracle import robust_coupled_optimum
    U2=private['U2'];r2=len(private['rel']);n2=len(U2)
    K=[[U2[i][j] for i in range(n2)] for j in range(r2,n2)]
    ans=[]
    for entry,(bond,L,R) in zip(case['paired_observations'],SPECS[name]):
        left=[sum(U2[i][j]*L[j] for j in range(n2)) for i in range(n2)]
        right=[sum(U2[i][j]*R[j] for j in range(n2)) for i in range(n2)]
        result=robust_coupled_optimum(left,right,K,case['metrics'],bond)
        ans.append({'name':entry['name'], 'left_coefficients':result['left_coefficients'],
                    'right_coefficients':result['right_coefficients'],
                    'worst_scaled_energy':result['worst_scaled_energy'],
                    'total_scaled_energy':result['total_scaled_energy']})
    return ans
