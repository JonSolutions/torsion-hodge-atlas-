#!/usr/bin/env python3
import importlib.util, json, shutil, subprocess, sys, tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]

def load_checker():
    sys.path.insert(0,str(ROOT/'tests'))
    import checker
    return checker

def run_direct(solver,case_path):
    td=Path(tempfile.mkdtemp())
    try:
        out=td/'out.json'
        p=subprocess.run([sys.executable,str(solver),str(case_path),str(out)],capture_output=True,text=True,timeout=60)
        if p.returncode: return None,p.stderr
        return json.loads(out.read_text()),''
    finally: shutil.rmtree(td,ignore_errors=True)

def main():
    checker=load_checker(); expected=json.loads((ROOT/'tests/expected_topology.json').read_text())
    fillings=json.loads((ROOT/'tests/expected_fillings.json').read_text())
    robust=json.loads((ROOT/'tests/expected_robust_fillings.json').read_text())
    coherent=json.loads((ROOT/'tests/expected_group_fillings.json').read_text())
    for label,solver in [('starter',ROOT/'environment/solver.py'),('reference',ROOT/'solution/reference_solver.py')]:
        passed=0
        for name in expected:
            cp=ROOT/'tests/cases'/f'{name}.json'; case=json.loads(cp.read_text()); ans,err=run_direct(solver,cp)
            ok=False
            if ans is not None:
                try: checker.check_output(case,expected[name],ans,fillings[name],robust[name],coherent[name]); ok=True
                except AssertionError: pass
            passed+=ok; print(label,name,'PASS' if ok else 'FAIL')
        print(label,'passed',passed,'of',len(expected))
if __name__=='__main__': main()
