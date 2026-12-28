"""#3224: an index that cannot serve a step must not take it off the plain single-hop lane. No skips.

The lane records no trace step, so it is watched directly. Edges: 0->1, 0->2, 3->0, 0->4, 4->0, 2->5.
Either direction from 0: 1, 2, 3, 4.
"""
import pytest

pytest.importorskip("polars")
pytestmark = pytest.mark.route_engaged("polars-plain")

import graphistry
from graphistry.compute.gfql.lazy.engine.polars import chain as polars_chain

EDGES = [(0, 1), (0, 2), (3, 0), (0, 4), (4, 0), (2, 5)]
PATTERNS = {"either": "-[e]-", "out": "-[e]->", "in": "<-[e]-"}
WANT = {"either": [1, 2, 3, 4], "out": [1, 2, 4], "in": [3, 4]}


def graph():
    import polars as pl

    nodes = pl.DataFrame({"id": [0, 1, 2, 3, 4, 5], "kind": ["s", "a", "a", "b", "b", "b"]})
    edges = pl.DataFrame({"src": [s for s, _ in EDGES], "dst": [d for _, d in EDGES], "type": ["F"] * len(EDGES)})
    return graphistry.nodes(nodes, "id").edges(edges, "src", "dst")


def node_id(g):
    return g.create_index("node_id", engine="polars")


INDEXES = {  # name: (build, directions a resident adjacency can serve)
    "none": (lambda g: g, set()),
    "node property only": (lambda g: g.create_index("node_prop", column="kind", engine="polars"), set()),
    "forward and typed": (
        lambda g: node_id(g).gfql_index_edges("forward", engine="polars", type_column="type", type_values=["F"]),
        {"out"}),
    "reverse": (lambda g: node_id(g).create_index("edge_in_adj", engine="polars"), {"in"}),
    "both": (lambda g: node_id(g).gfql_index_edges("both", engine="polars"), {"out", "in", "either"}),
}


def run(g, query, monkeypatch, **kwargs):
    real = polars_chain._plain_single_hop_polars
    served = []

    def spy(*args):
        result = real(*args)
        served.append(result is not None)
        return result

    monkeypatch.setattr(polars_chain, "_plain_single_hop_polars", spy)
    out = g.gfql(query, engine="polars", **kwargs)._nodes
    monkeypatch.setattr(polars_chain, "_plain_single_hop_polars", real)
    return out, any(served)


@pytest.mark.parametrize("direction", sorted(PATTERNS))
@pytest.mark.parametrize("name", sorted(INDEXES))
def test_counts_and_rows_match_and_only_a_covering_index_takes_over(monkeypatch, name, direction):
    build, covered = INDEXES[name]
    head = "MATCH (a {id: 0})" + PATTERNS[direction] + "(b) "
    count, _ = run(build(graph()), head + "RETURN count(DISTINCT b.id) AS n", monkeypatch)
    rows, lane = run(build(graph()), head + "RETURN b.id AS v ORDER BY v", monkeypatch)
    assert count["n"].to_list() == [len(set(WANT[direction]))], (name, direction, count)
    assert sorted(set(rows["v"].to_list())) == WANT[direction], (name, direction, rows)
    plain, _ = run(graph(), head + "RETURN b.id AS v ORDER BY v", monkeypatch)
    assert rows.rows() == plain.rows() and rows.dtypes == plain.dtypes, (rows, plain)
    if direction in covered:
        assert not lane, (name, direction, "the index should serve")


@pytest.mark.parametrize("name", ["forward and typed", "reverse"])
def test_the_lane_serves_an_uncovered_either_direction_step(monkeypatch, name):
    _, lane = run(INDEXES[name][0](graph()), "MATCH (a {id: 0})-[e]-(b) RETURN count(DISTINCT b.id) AS n", monkeypatch)
    assert lane, name


def test_a_filter_index_still_defers_the_lane(monkeypatch):
    g = INDEXES["node property only"][0](graph())
    _, lane = run(g, "MATCH (a {id: 0})-[e]-(b) RETURN count(DISTINCT b.id) AS n", monkeypatch)
    assert not lane


@pytest.mark.parametrize("policy", ["auto", "force"])
def test_auto_and_force_are_unchanged(monkeypatch, policy):
    g = INDEXES["forward and typed"][0](graph())
    out, lane = run(g, "MATCH (a {id: 0})-[e]-(b) RETURN count(DISTINCT b.id) AS n", monkeypatch, index_policy=policy)
    assert out["n"].to_list() == [4] and not lane
