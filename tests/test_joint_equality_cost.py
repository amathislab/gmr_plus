"""The joint-equality task cost is read from the IK config (`joint_equality_cost`, default 5.0)."""

import json

import mujoco as mj
import numpy as np
import pytest

from general_motion_retargeting import motion_retarget
from general_motion_retargeting.motion_retarget import GeneralMotionRetargeting
from general_motion_retargeting.params import IK_CONFIG_DICT

ROBOT = "myofullbody"  # has joint equality constraints (coupled joints)


def _equality_costs(monkeypatch, ik_config_path):
    """Builds GMR and returns the cost vectors passed to EqualityConstraintTask, plus the model."""
    costs = []

    class RecordingTask(motion_retarget.EqualityConstraintTask):
        def __init__(self, model, cost, **kwargs):
            costs.append(np.asarray(cost, dtype=float))
            super().__init__(model, cost=cost, **kwargs)

    monkeypatch.setattr(motion_retarget, "EqualityConstraintTask", RecordingTask)
    gmr = GeneralMotionRetargeting("smplh", ROBOT, ik_config_path=str(ik_config_path), verbose=False)
    return costs, gmr.model


def _joint_eq_mask(model):
    return np.array([model.eq_type[i] == mj.mjtEq.mjEQ_JOINT for i in range(model.neq)])


@pytest.mark.parametrize("override, expected", [(None, 5.0), (100.0, 100.0)])
def test_joint_equality_cost(monkeypatch, tmp_path, override, expected):
    with open(IK_CONFIG_DICT["smplh"][ROBOT]) as f:
        ik_config = json.load(f)
    assert "joint_equality_cost" not in ik_config
    if override is not None:
        ik_config["joint_equality_cost"] = override
    path = tmp_path / "ik_config.json"
    path.write_text(json.dumps(ik_config))

    costs, model = _equality_costs(monkeypatch, path)

    mask = _joint_eq_mask(model)
    assert mask.any()
    assert len(costs) == 2  # one task per IK match table
    for cost in costs:
        np.testing.assert_array_equal(cost[mask], expected)
        np.testing.assert_array_equal(cost[~mask], 0.0)
