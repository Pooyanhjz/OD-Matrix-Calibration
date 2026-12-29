"""Characterization tests for odcalib.calibration: they lock in the current behaviour.

Tests named test_known_bug_... assert a WRONG result on purpose. They pass while the bug exists.
The issue named in each test fixes the bug and replaces the test.

One link, one OD pair: the objective is 0.1 * (x - prior)^2 + 0.9 * (x - count)^2. Its optimum is
0.1 * prior + 0.9 * count. Each gradient step (eta = 0.005) multiplies the distance to the optimum
by 1 - 2 * 0.005 = 0.99. A full run has 20 outer loops * 20 steps = 400 steps.
"""

import numpy as np
import pandas as pd
import pytest

from odcalib.calibration import (
    ODCalibrator,
    build_soft_Pi_from_path_shares,
    calc_gradient_L2_linearized,
    projected_gradient_step_on_df,
)

EDGE_HEADER = "A_Node,B_Node,distance,one_way,sp_limit,count,section,type"
SHRINK = 0.99**400


@pytest.fixture
def calibrate(tmp_path):
    """Return a function that writes invented input files and runs the calibration on them."""

    def _calibrate(edges, od, **settings):
        edges_file = tmp_path / "edges.csv"
        od_file = tmp_path / "od.csv"
        edges_file.write_text("\n".join([EDGE_HEADER, *edges]) + "\n")
        od_file.write_text("\n".join(["origin;destination;demand", *od]) + "\n")
        calibrator = ODCalibrator(od_file, edges_file, verbose=False, **settings)
        return calibrator, calibrator.run(output_dir=tmp_path / "output")

    return _calibrate


def demand(results):
    """Return the calibrated demand as a list."""
    return results["od_calibrated"]["demand"].tolist()


# --- Gradient and gradient step ---


def test_gradient_worked_out_by_hand():
    current = pd.DataFrame({"demand": [10.0, 20.0]})
    prior = pd.DataFrame({"demand": [8.0, 25.0]})
    # Link 1 carries both OD pairs, link 2 half of the second. Link 3 is not observed.
    path_shares = np.array([[1.0, 1.0], [0.0, 0.5], [1.0, 0.0]])
    counts = np.array([24.0, 14.0, 999.0])
    weights = np.array([1.0, 1.0, 0.0])

    gradient = calc_gradient_L2_linearized(
        current, prior, path_shares, counts, weights, gamma=0.1
    )

    # Modelled minus counted: 30 - 24 = 6 and 10 - 14 = -4.
    # OD 1: 0.2 * (10 - 8) + 1.8 * 6 = 11.2
    # OD 2: 0.2 * (20 - 25) + 1.8 * (6 + 0.5 * -4) = 6.2
    assert gradient == pytest.approx([11.2, 6.2])


def test_gradient_step_never_goes_below_zero():
    od = pd.DataFrame({"demand": [10.0, 10.0]})

    stepped = projected_gradient_step_on_df(od, np.array([4.0, 100.0]), eta=0.5)

    # 10 - 0.5 * 4 = 8, and 10 - 0.5 * 100 = -40 becomes 0.
    assert stepped["demand"].tolist() == pytest.approx([8.0, 0.0])


def test_gradient_and_step_do_not_change_their_inputs():
    od = pd.DataFrame({"demand": [10.0]})
    prior = pd.DataFrame({"demand": [8.0]})
    path_shares, counts, weights = np.array([[1.0]]), np.array([5.0]), np.array([1.0])

    gradient = calc_gradient_L2_linearized(
        od, prior, path_shares, counts, weights, gamma=0.1
    )
    projected_gradient_step_on_df(od, gradient, eta=0.1)

    assert od["demand"].tolist() == [10.0]
    assert prior["demand"].tolist() == [8.0]
    assert path_shares.tolist() == [[1.0]]
    assert counts.tolist() == [5.0]
    assert weights.tolist() == [1.0]


def test_pi_holds_the_share_of_each_od_pair_on_each_link():
    link_idx = {(0, 1): 0, (0, 2): 1, (1, 3): 2, (2, 3): 3}
    od = pd.DataFrame({"_o": [0, 2], "_d": [3, 3]})
    path_shares = {(0, 3): {(0, 1, 3): 0.75, (0, 2, 3): 0.25}, (2, 3): {(2, 3): 1.0}}

    pi = build_soft_Pi_from_path_shares(path_shares, od, link_idx)

    np.testing.assert_allclose(pi, [[0.75, 0], [0.25, 0], [0.75, 0], [0.25, 1]])


# --- Full runs: behaviour to keep ---


@pytest.mark.parametrize(
    ("count", "optimum"),
    [
        (150, 145.0),  # 0.1 * 100 + 0.9 * 150
        (0, 10.0),  # 0.1 * 100 + 0.9 * 0: a count of exactly 0 is a real observation
    ],
)
def test_one_link_moves_from_prior_towards_count(calibrate, count, optimum):
    _, results = calibrate([f"1,2,1,1,50,{count},S1,trunk"], ["1;2;100"])

    expected = optimum + (100.0 - optimum) * SHRINK  # 144.192 and 11.616
    assert demand(results) == pytest.approx([expected])


def test_count_without_section_is_ignored(calibrate):
    _, results = calibrate(["1,2,1,1,50,150,,trunk"], ["1;2;100"])

    assert results["w"].tolist() == [0.0]
    assert demand(results) == pytest.approx([100.0])


def test_two_explicit_directions_keep_their_own_counts(calibrate):
    edges = ["1,2,1,0,50,100,S1,trunk", "2,1,1,0,50,80,S1,trunk"]

    _, results = calibrate(edges, ["1;2;100", "2;1;80"])

    assert results["y"].tolist() == [100.0, 80.0]
    assert results["w"].tolist() == [1.0, 1.0]
    assert demand(results) == pytest.approx([100.0, 80.0])


TWO_ROUTE_EDGES = [
    "1,2,1.0,1,50,900,S1,secondary",
    "2,4,1.0,1,50,,,secondary",
    "1,3,1.1,1,50,500,S2,tertiary",
    "3,4,1.1,1,50,,,tertiary",
    "4,5,0.8,1,50,1500,S3,trunk",
]
TWO_ROUTE_OD = ["1;4;500,5", "1;5;700", "2;5;250"]


def test_two_route_network_recorded_output(calibrate):
    _, results = calibrate(TWO_ROUTE_EDGES, TWO_ROUTE_OD)

    # Recorded output of the original code, not worked out by hand.
    # Links in order: 1->2, 1->3, 2->4, 3->4, 4->5.
    assert demand(results) == pytest.approx([478.542323, 946.722377, 518.680054])
    assert results["F_DUE"] == pytest.approx(
        [724.710864, 700.553836, 1243.390919, 700.553836, 1465.402432]
    )


def test_modelled_flows_equal_assigned_flows(calibrate):
    _, results = calibrate(TWO_ROUTE_EDGES, TWO_ROUTE_OD, max_outer=2)

    np.testing.assert_allclose(results["Pi"] @ demand(results), results["F_DUE"])


def test_output_files_and_columns(calibrate, tmp_path):
    calibrate(["1,2,1,1,50,150,S1,trunk"], ["1;2;100"], max_outer=1)

    output = tmp_path / "output"
    assert sorted(p.name for p in output.iterdir()) == [
        "calibrated_OD_list.csv",
        "calibration_artifacts.pkl",
        "final_F_DUE_edges.csv",
    ]
    od = pd.read_csv(output / "calibrated_OD_list.csv")
    assert list(od.columns) == ["origin", "destination", "demand"]
    flows = pd.read_csv(output / "final_F_DUE_edges.csv")
    assert list(flows.columns) == [
        "A_Node",
        "B_Node",
        "flow",
        "count_used",
        "section",
        "type",
        "capacity",
    ]
    assert flows.loc[0, "capacity"] == 1800.0


# --- Full runs: known bugs ---


def test_known_bug_f1_blank_count_is_treated_as_zero(calibrate):
    """KNOWN BUG F1, fixed in #4. Correct result: weight 0, demand stays at 100."""
    _, results = calibrate(["1,2,1,1,50,,S1,trunk"], ["1;2;100"])

    assert results["y"].tolist() == [0.0]
    assert results["w"].tolist() == [1.0]
    assert demand(results) == pytest.approx([10.0 + 90.0 * SHRINK])  # 11.616


def test_known_bug_f2_reverse_direction_gets_a_zero_count(calibrate):
    """KNOWN BUG F2, fixed in #4. Correct result: 2->1 not observed, demand stays at 100."""
    _, results = calibrate(["1,2,1,0,50,100,S1,trunk"], ["1;2;100", "2;1;100"])

    assert results["y"].tolist() == [100.0, 0.0]
    assert results["w"].tolist() == [1.0, 1.0]
    assert demand(results) == pytest.approx([100.0, 10.0 + 90.0 * SHRINK])  # 11.616


def test_known_bug_f3_duplicate_links_are_merged(calibrate):
    """KNOWN BUG F3, fixed in #5. Correct result: a ValueError that lists the pair 1 -> 2."""
    edges = ["1,2,1,1,50,100,S1,trunk", "1,2,1,1,50,70,S1,trunk"]

    calibrator, results = calibrate(edges, ["1;2;1"], max_outer=0)

    # The travel time 1/50 is added twice, and the count of the last row wins.
    assert calibrator.Gs_[0, 1] == pytest.approx(2 * 1 / 50)
    assert results["y"].tolist() == [70.0]


def test_known_bug_f4_unknown_od_node_is_accepted(calibrate):
    """KNOWN BUG F4, fixed in #5. Correct result: a ValueError that lists node 99."""
    _, results = calibrate(["1,2,1,1,50,100,S1,trunk"], ["1;2;100", "1;99;70"])

    # The 70 trips to node 99 stay in the OD list, but no link carries them.
    assert demand(results) == pytest.approx([100.0, 70.0])
    assert results["F_DUE"] == pytest.approx([100.0])
