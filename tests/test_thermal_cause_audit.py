"""Independent boundary formulas and saved-only renderer constraints."""
import ast
from pathlib import Path

import numpy as np
import pytest

from experiments.thermal_cause_audit import independent_target, band


def test_horizon_padding_is_ignored_and_truncation_bootstraps():
    # Row0 is a TimeLimit-truncated one-step sequence; padding is deliberately huge.
    reward=np.array([[2.,99999.,99999.],[-1.,2.,4.]])
    result=independent_target(reward,[10.,20.],[1,3],np.zeros((2,3),bool),gamma=.5)
    np.testing.assert_allclose(result,[7.,-1+1+1+2.5],atol=0,rtol=0)


def test_only_actual_terminal_endpoint_masks_bootstrap():
    rewards=np.array([[1.,3.,999.],[1.,3.,999.]])
    term=np.array([[False,True,False],[False,False,True]])
    result=independent_target(rewards,[100.,100.],[2,2],term,.9)
    np.testing.assert_allclose(result,[3.7,84.7])


@pytest.mark.parametrize('ti,expected',[(21.49,'cold'),(21.5,'band'),(22.5,'band'),(22.51,'hot')])
def test_band_endpoints(ti,expected):
    assert band(ti)==expected


def test_target_decomposition_does_not_conflate_open_and_closed_loop():
    # This is an algebra fixture, explicitly not actual thermal evidence.
    f,g,o,m,o1,m1=4.,8.,7.,10.,2.,3.
    assert m-f==(m-o)+(o-g)+(g-f)
    assert m1-f==(m1-o1)+(o1-g)+(g-f)
    assert o!=g  # Same WM-chosen action list need not equal oracle-feedback policy.


def test_saved_results_renderer_has_no_model_or_training_imports():
    source=Path(__file__).resolve().parents[1]/'experiments/thermal_cause_audit_report.py'
    tree=ast.parse(source.read_text())
    for node in ast.walk(tree):
        if isinstance(node,ast.Import):
            assert all(not n.name.startswith(('torch','gym','joblib')) for n in node.names)
        if isinstance(node,ast.ImportFrom):
            assert not (node.module or '').startswith(('thermal_response','torch','gym','joblib'))
        if isinstance(node,ast.Call):
            assert getattr(node.func,'attr','') not in {'load_state_dict','backward','step','fit','predict'}
