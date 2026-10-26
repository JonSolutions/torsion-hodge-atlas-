import json
from pathlib import Path
import pytest
from checker import run_solver, check_output

CASES=Path('/tests/cases')
EXPECTED=json.loads(Path('/tests/expected_topology.json').read_text())
FILLINGS=json.loads(Path('/tests/expected_fillings.json').read_text())
ROBUST=json.loads(Path('/tests/expected_robust_fillings.json').read_text())
COHERENT=json.loads(Path('/tests/expected_group_fillings.json').read_text())
NAMES=['atlas_01','atlas_02','atlas_03','atlas_04','atlas_05']

@pytest.mark.parametrize('name',NAMES)
def test_sealed_case(name):
    case_path=CASES/f'{name}.json'
    case=json.loads(case_path.read_text())
    ans=run_solver(case_path,timeout=60)
    check_output(case,EXPECTED[name],ans,FILLINGS[name],ROBUST[name],COHERENT[name])
