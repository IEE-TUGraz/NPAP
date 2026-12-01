"""
Test suite for AttributePartitioning.

Tests cover:
- Grouping by a categorical node attribute and deterministic cluster IDs
- AC-island splitting (on/off, with and without AC-island data)
- Missing attribute handling ('error' and 'own_cluster')
- n_clusters / unrelated kwargs handling
- Cluster labelling helper
- End-to-end path through PartitionAggregatorManager
"""

import networkx as nx
import pytest

import npap
from npap.exceptions import PartitioningError, ValidationError
from npap.interfaces import AggregationMode
from npap.partitioning import AttributePartitioning
from test.conftest import all_nodes_assigned, nodes_in_different_clusters, nodes_in_same_cluster

# =============================================================================
# FIXTURES
# =============================================================================


@pytest.fixture
def zone_graph() -> nx.DiGraph:
    """
    6-node graph with three bidding zones and no AC-island data.

    Zones: DE_LU = {0, 2, 5}, AT = {1, 4}, FR = {3}
    """
    G = nx.DiGraph()
    zones = ["DE_LU", "AT", "DE_LU", "FR", "AT", "DE_LU"]
    for i, zone in enumerate(zones):
        G.add_node(i, lat=float(i), lon=float(i), demand=10.0 * (i + 1), bidding_zone=zone)

    G.add_edge(0, 1, x=0.1, length=10.0, p_max=100.0)
    G.add_edge(1, 2, x=0.1, length=10.0, p_max=100.0)
    G.add_edge(2, 3, x=0.1, length=10.0, p_max=100.0)
    G.add_edge(3, 4, x=0.1, length=10.0, p_max=100.0)
    G.add_edge(4, 5, x=0.1, length=10.0, p_max=100.0)
    G.add_edge(5, 0, x=0.1, length=10.0, p_max=100.0)
    return G


@pytest.fixture
def zone_island_graph() -> nx.DiGraph:
    """
    Graph where zone DK spans two AC islands (like DK1/DK2 joined by HVDC).

    Island 0: nodes 0 (DE_LU), 1 (DK), 2 (DK)
    Island 1: nodes 3 (DK), 4 (SE)
    """
    G = nx.DiGraph()
    G.add_node(0, bidding_zone="DE_LU", ac_island=0)
    G.add_node(1, bidding_zone="DK", ac_island=0)
    G.add_node(2, bidding_zone="DK", ac_island=0)
    G.add_node(3, bidding_zone="DK", ac_island=1)
    G.add_node(4, bidding_zone="SE", ac_island=1)
    G.add_edge(0, 1, x=0.1)
    G.add_edge(1, 2, x=0.1)
    G.add_edge(2, 3, x=1.0, type="dc_link")
    G.add_edge(3, 4, x=0.1)
    return G


# =============================================================================
# BASIC GROUPING
# =============================================================================


class TestAttributeGrouping:
    def test_groups_by_attribute(self, zone_graph):
        strategy = AttributePartitioning(attribute="bidding_zone")
        partition = strategy.partition(zone_graph)

        assert len(partition) == 3
        assert all_nodes_assigned(partition, list(zone_graph.nodes()))
        assert nodes_in_same_cluster(partition, 0, 2)
        assert nodes_in_same_cluster(partition, 0, 5)
        assert nodes_in_same_cluster(partition, 1, 4)
        assert nodes_in_different_clusters(partition, 0, 1)
        assert nodes_in_different_clusters(partition, 0, 3)

    def test_cluster_ids_sorted_by_value(self, zone_graph):
        partition = AttributePartitioning(attribute="bidding_zone").partition(zone_graph)

        # Sorted by value: AT, DE_LU, FR; node order within a cluster follows graph order.
        assert partition == {0: [1, 4], 1: [0, 2, 5], 2: [3]}

    def test_cluster_ids_deterministic_across_runs(self, zone_graph):
        strategy = AttributePartitioning(attribute="bidding_zone")
        first = strategy.partition(zone_graph)

        # Same nodes inserted in a different order must yield the same cluster IDs.
        shuffled = nx.DiGraph()
        for node in reversed(list(zone_graph.nodes())):
            shuffled.add_node(node, **zone_graph.nodes[node])
        second = strategy.partition(shuffled)

        assert first == strategy.partition(zone_graph)
        assert {cid: sorted(nodes) for cid, nodes in second.items()} == first

    def test_non_string_values(self):
        G = nx.DiGraph()
        for node, area in [("a", 2), ("b", 1), ("c", 2)]:
            G.add_node(node, area=area)

        partition = AttributePartitioning(attribute="area").partition(G)

        assert partition == {0: ["b"], 1: ["a", "c"]}

    def test_single_value_gives_single_cluster(self, zone_graph):
        nx.set_node_attributes(zone_graph, "AT", "bidding_zone")
        partition = AttributePartitioning(attribute="bidding_zone").partition(zone_graph)

        assert partition == {0: list(zone_graph.nodes())}

    def test_required_attributes(self):
        strategy = AttributePartitioning(attribute="country")
        assert strategy.required_attributes == {"nodes": ["country"], "edges": []}

    def test_empty_graph_raises(self):
        with pytest.raises(PartitioningError, match="empty graph"):
            AttributePartitioning(attribute="bidding_zone").partition(nx.DiGraph())

    def test_unhashable_value_raises(self):
        G = nx.DiGraph()
        G.add_node(0, bidding_zone=["DE", "LU"])
        with pytest.raises(PartitioningError, match="unhashable"):
            AttributePartitioning(attribute="bidding_zone").partition(G)

    @pytest.mark.parametrize("attribute", ["", None])
    def test_invalid_attribute_name(self, attribute):
        with pytest.raises(ValueError, match="attribute"):
            AttributePartitioning(attribute=attribute)

    def test_invalid_missing_policy(self):
        with pytest.raises(ValueError, match="Unsupported missing policy"):
            AttributePartitioning(attribute="bidding_zone", missing="ignore")


# =============================================================================
# AC-ISLAND SPLITTING
# =============================================================================


class TestAttributeACIslands:
    def test_split_on_separates_islands(self, zone_island_graph):
        partition = AttributePartitioning(attribute="bidding_zone").partition(zone_island_graph)

        # Sorted by value, then island: DE_LU/0, DK/0, DK/1, SE/1
        assert partition == {0: [0], 1: [1, 2], 2: [3], 3: [4]}
        assert nodes_in_different_clusters(partition, 2, 3)

    def test_split_off_merges_islands(self, zone_island_graph):
        strategy = AttributePartitioning(attribute="bidding_zone", split_ac_islands=False)
        partition = strategy.partition(zone_island_graph)

        assert partition == {0: [0], 1: [1, 2, 3], 2: [4]}

    def test_no_ac_island_data_groups_by_attribute(self, zone_graph):
        # split_ac_islands=True is the default, but the graph has no ac_island data.
        partition = AttributePartitioning(attribute="bidding_zone").partition(zone_graph)
        assert len(partition) == 3

    def test_partial_ac_island_data_is_ignored(self, zone_island_graph):
        del zone_island_graph.nodes[4]["ac_island"]
        partition = AttributePartitioning(attribute="bidding_zone").partition(zone_island_graph)

        # Not all nodes have AC-island data, so only the attribute is used.
        assert partition == {0: [0], 1: [1, 2, 3], 2: [4]}

    def test_custom_ac_island_attr(self, zone_island_graph):
        for node, data in zone_island_graph.nodes(data=True):
            data["island"] = data.pop("ac_island")

        strategy = AttributePartitioning(attribute="bidding_zone", ac_island_attr="island")
        partition = strategy.partition(zone_island_graph)

        assert len(partition) == 4

    def test_islands_sorted_numerically(self):
        G = nx.DiGraph()
        G.add_node("a", zone="X", ac_island=10)
        G.add_node("b", zone="X", ac_island=2)

        partition = AttributePartitioning(attribute="zone").partition(G)

        assert partition == {0: ["b"], 1: ["a"]}


# =============================================================================
# MISSING ATTRIBUTE HANDLING
# =============================================================================


class TestAttributeMissing:
    @staticmethod
    def _graph_with_missing(n_missing: int) -> nx.DiGraph:
        G = nx.DiGraph()
        G.add_node("ok_1", bidding_zone="AT")
        G.add_node("ok_2", bidding_zone="FR")
        for i in range(n_missing):
            if i % 3 == 0:
                G.add_node(f"miss_{i}")  # attribute absent
            elif i % 3 == 1:
                G.add_node(f"miss_{i}", bidding_zone=None)
            else:
                G.add_node(f"miss_{i}", bidding_zone=float("nan"))
        return G

    def test_error_mode_raises_validation_error(self):
        G = self._graph_with_missing(3)
        with pytest.raises(ValidationError) as exc_info:
            AttributePartitioning(attribute="bidding_zone").partition(G)

        err = exc_info.value
        assert err.missing_attributes == {"nodes": ["bidding_zone"]}
        assert err.strategy == "attribute_bidding_zone"
        assert "'bidding_zone'" in str(err)
        assert "3 of 5 node(s)" in str(err)
        assert "miss_0" in str(err)
        assert "own_cluster" in str(err)

    def test_error_message_lists_only_first_few(self):
        G = self._graph_with_missing(8)
        with pytest.raises(ValidationError) as exc_info:
            AttributePartitioning(attribute="bidding_zone").partition(G)

        message = str(exc_info.value)
        assert "8 of 10 node(s)" in message
        assert "miss_4" in message
        assert "miss_5" not in message

    def test_own_cluster_mode(self):
        G = self._graph_with_missing(3)
        strategy = AttributePartitioning(attribute="bidding_zone", missing="own_cluster")
        partition = strategy.partition(G)

        assert partition == {0: ["ok_1"], 1: ["ok_2"], 2: ["miss_0", "miss_1", "miss_2"]}
        assert strategy.label_clusters(G, partition) == {0: "AT", 1: "FR", 2: None}

    def test_own_cluster_without_missing_nodes(self, zone_graph):
        strategy = AttributePartitioning(attribute="bidding_zone", missing="own_cluster")
        assert len(strategy.partition(zone_graph)) == 3

    def test_own_cluster_when_all_missing(self):
        G = nx.DiGraph()
        G.add_nodes_from([0, 1, 2])
        strategy = AttributePartitioning(attribute="bidding_zone", missing="own_cluster")

        assert strategy.partition(G) == {0: [0, 1, 2]}


# =============================================================================
# KWARGS HANDLING
# =============================================================================


class TestAttributeKwargs:
    def test_n_clusters_mismatch_warns_and_is_ignored(self, zone_graph):
        strategy = AttributePartitioning(attribute="bidding_zone")
        with pytest.warns(UserWarning, match="n_clusters=10 is ignored"):
            partition = strategy.partition(zone_graph, n_clusters=10)

        assert len(partition) == 3

    def test_n_clusters_matching_does_not_warn(self, zone_graph, recwarn):
        AttributePartitioning(attribute="bidding_zone").partition(zone_graph, n_clusters=3)
        assert not [w for w in recwarn if "n_clusters" in str(w.message)]

    def test_n_clusters_none_does_not_warn(self, zone_graph, recwarn):
        AttributePartitioning(attribute="bidding_zone").partition(zone_graph, n_clusters=None)
        assert not [w for w in recwarn if "n_clusters" in str(w.message)]

    def test_unrelated_kwargs_ignored(self, zone_graph):
        strategy = AttributePartitioning(attribute="bidding_zone")
        partition = strategy.partition(zone_graph, random_state=123, foo="bar")
        assert len(partition) == 3


# =============================================================================
# LABELS
# =============================================================================


class TestAttributeLabels:
    def test_label_clusters(self, zone_graph):
        strategy = AttributePartitioning(attribute="bidding_zone")
        partition = strategy.partition(zone_graph)

        assert strategy.label_clusters(zone_graph, partition) == {0: "AT", 1: "DE_LU", 2: "FR"}

    def test_label_clusters_with_split_islands(self, zone_island_graph):
        strategy = AttributePartitioning(attribute="bidding_zone")
        partition = strategy.partition(zone_island_graph)

        labels = strategy.label_clusters(zone_island_graph, partition)
        assert labels == {0: "DE_LU", 1: "DK", 2: "DK", 3: "SE"}

    def test_label_clusters_rejects_mixed_cluster(self, zone_graph):
        strategy = AttributePartitioning(attribute="bidding_zone")
        with pytest.raises(PartitioningError, match="several values"):
            strategy.label_clusters(zone_graph, {0: [0, 1]})


# =============================================================================
# MANAGER INTEGRATION
# =============================================================================


class TestAttributeManagerIntegration:
    def test_default_strategies_registered(self):
        manager = npap.PartitionAggregatorManager()
        strategies = manager.partitioning_manager._strategies

        assert strategies["attribute_bidding_zone"].attribute == "bidding_zone"
        assert strategies["attribute_country"].attribute == "country"

    def test_end_to_end_one_node_per_zone(self, zone_graph):
        manager = npap.PartitionAggregatorManager()
        manager.load_data("networkx_direct", graph=zone_graph)

        partition = manager.partition("attribute_bidding_zone", random_state=42)
        aggregated = manager.aggregate(mode=AggregationMode.SIMPLE)

        n_zones = len({d["bidding_zone"] for _, d in zone_graph.nodes(data=True)})
        assert partition.n_clusters == n_zones
        assert partition.strategy_name == "attribute_bidding_zone"
        assert aggregated.number_of_nodes() == n_zones

        # Total demand is preserved by the SIMPLE (sum) aggregation.
        total = sum(d["demand"] for _, d in zone_graph.nodes(data=True))
        assert sum(d["demand"] for _, d in aggregated.nodes(data=True)) == pytest.approx(total)

    def test_custom_registered_attribute(self, zone_graph):
        nx.set_node_attributes(
            zone_graph, {n: "north" if n < 3 else "south" for n in zone_graph}, "tso_area"
        )
        manager = npap.PartitionAggregatorManager()
        manager.partitioning_manager.register_strategy(
            "attribute_tso_area", AttributePartitioning(attribute="tso_area")
        )
        manager.load_data("networkx_direct", graph=zone_graph)

        partition = manager.partition("attribute_tso_area")

        assert partition.mapping == {0: [0, 1, 2], 1: [3, 4, 5]}
