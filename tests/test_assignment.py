"""Characterization tests for odcalib.assignment: they lock in the current behaviour.

The invented network has two routes from node 0 to node 3 (free-flow time, capacity 100):

    route A: 0 -> 1 -> 3   (1.0 + 1.0 = 2.0)
    route B: 0 -> 2 -> 3   (1.2 + 1.0 = 2.2)
"""

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix

from odcalib.assignment import TrafficAssignment

LINKS = [(0, 1), (0, 2), (1, 3), (2, 3)]
ROUTE_A = (0, 1, 3)
ROUTE_B = (0, 2, 3)


def make_assignment(times=(1.0, 1.2, 1.0, 1.0)):
    """Build the two-route network. Flows are in the order of LINKS."""
    rows, cols = zip(*LINKS, strict=True)
    graph = csr_matrix((times, (rows, cols)), shape=(4, 4))
    link_idx = {link: position for position, link in enumerate(LINKS)}
    return TrafficAssignment(graph, link_idx, cap_arr=[100.0] * 4)


def make_od(*rows):
    """Build an OD table from (origin index, destination index, demand) rows."""
    return pd.DataFrame(rows, columns=["_o", "_d", "demand"])


def test_shortest_paths_give_node_sequences():
    ta = make_assignment()

    paths = ta.shortest_paths_from_origin(ta.G_base, 0)

    assert [p.tolist() for p in paths] == [[0], [0, 1], [0, 2], [0, 1, 3]]


def test_shortest_path_is_empty_when_unreachable():
    ta = make_assignment()

    paths = ta.shortest_paths_from_origin(ta.G_base, 1)

    assert paths[0].tolist() == []


def test_all_or_nothing_adds_flows_on_shared_links():
    ta = make_assignment()
    od = make_od((0, 3, 10.0), (0, 1, 5.0), (2, 3, 7.0))

    flows = ta.DNL(od, ta.G_base)

    # 0->1 carries 10 + 5, 0->2 nothing, 1->3 carries 10, 2->3 carries 7.
    assert flows == pytest.approx([15.0, 0.0, 10.0, 7.0])


@pytest.mark.parametrize(
    ("iterations", "flow_a", "flow_b"),
    [
        # 1: route A is faster on the empty network and takes everything.
        (1, 300.0, 0.0),
        # 2: A is congested (v/c = 3), so all go to B: (300 + 0) / 2 and (0 + 300) / 2.
        (2, 150.0, 150.0),
        # 3: both have v/c = 1.5, so A is faster again: (2 * 150 + 300) / 3 and (2 * 150) / 3.
        (3, 200.0, 100.0),
    ],
)
def test_msa_first_iterations_worked_out_by_hand(iterations, flow_a, flow_b):
    ta = make_assignment()

    flows, _, iters, _, shares = ta.run_DUE(make_od((0, 3, 300.0)), max_s=iterations)

    assert iters == iterations
    assert flows == pytest.approx([flow_a, flow_b, flow_a, flow_b])
    assert shares[(0, 3)].get(ROUTE_A, 0.0) == pytest.approx(flow_a / 300.0)
    assert shares[(0, 3)].get(ROUTE_B, 0.0) == pytest.approx(flow_b / 300.0)


def test_msa_splits_demand_equally_over_identical_routes():
    ta = make_assignment(times=(1.0, 1.0, 1.0, 1.0))

    flows, _, _, last_change, shares = ta.run_DUE(make_od((0, 3, 300.0)))

    # By symmetry the equilibrium is 150 per route. MSA stops close to it.
    assert flows == pytest.approx([150.0] * 4, abs=3.0)
    assert last_change <= 0.01
    assert sum(shares[(0, 3)].values()) == pytest.approx(1.0)


def test_msa_runs_at_least_19_iterations():
    ta = make_assignment()

    _, _, iters, last_change, _ = ta.run_DUE(make_od((0, 3, 1.0)))

    # Nothing changes after the first iteration, but the loop has a fixed minimum.
    assert iters == 19
    assert last_change == pytest.approx(0.0, abs=1e-9)


def test_congested_cost_follows_bpr():
    ta = make_assignment()

    _, costs, _, _, _ = ta.run_DUE(make_od((0, 1, 100.0)))

    # v/c = 1 on link 0->1, so its cost is 1.0 * (1 + 0.15). Other links are empty.
    assert costs[0, 1] == pytest.approx(1.15)
    assert costs[0, 2] == pytest.approx(1.2)


def test_zero_demand_gives_no_flow_and_no_path_shares():
    ta = make_assignment()

    flows, _, _, _, shares = ta.run_DUE(make_od((0, 3, 0.0)))

    assert flows == pytest.approx([0.0] * 4)
    assert dict(shares) == {}


def test_assignment_does_not_change_its_inputs():
    ta = make_assignment()
    od = make_od((0, 3, 300.0))
    od_before = od.copy(deep=True)
    costs_before = ta.G_base.toarray().copy()

    ta.DNL(od, ta.G_base)
    ta.run_DUE(od)

    pd.testing.assert_frame_equal(od, od_before)
    np.testing.assert_array_equal(ta.G_base.toarray(), costs_before)
