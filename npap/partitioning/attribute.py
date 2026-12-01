import math
from collections.abc import Hashable
from typing import Any, Literal

import networkx as nx

from npap._logging import LogCategory, log_debug, log_info, log_warning
from npap.exceptions import PartitioningError, ValidationError
from npap.interfaces import PartitioningStrategy
from npap.utils import extract_ac_islands, has_ac_island_data, validate_partition

MissingPolicy = Literal["error", "own_cluster"]


class AttributePartitioning(PartitioningStrategy):
    """
    Partition nodes by the value of an existing categorical node attribute.

    Every distinct value of ``attribute`` becomes one cluster. This is useful
    when the clustering is already defined by external data, e.g. bidding
    zones, countries, TSO control areas or NUTS regions. NPAP does not compute
    the attribute; it must be written to the nodes before partitioning
    (``graph.nodes[n][attribute] = value``).

    AC-Island Awareness:
        When all nodes carry an ``ac_island`` attribute (set by ``va_loader``)
        and ``split_ac_islands`` is True, nodes that share an attribute value
        but belong to different AC islands are put into separate clusters.
        Without AC-island data, nodes are grouped by the attribute only.

    Cluster IDs are consecutive integers starting at 0. They are assigned in a
    deterministic order: sorted by the string form of the attribute value,
    then by AC island. Nodes inside a cluster keep the graph's node order.
    A cluster for nodes with a missing value (``missing="own_cluster"``)
    always gets the last ID.

    The number of clusters is defined by the data, so ``n_clusters`` is not
    used. Passing a value that differs from the resulting number of clusters
    logs a warning; the value is otherwise ignored.

    Examples
    --------
    >>> import networkx as nx
    >>> G = nx.DiGraph()
    >>> G.add_node("a", bidding_zone="DE_LU")
    >>> G.add_node("b", bidding_zone="AT")
    >>> G.add_node("c", bidding_zone="DE_LU")
    >>> strategy = AttributePartitioning(attribute="bidding_zone")
    >>> mapping = strategy.partition(G)
    >>> mapping
    {0: ['b'], 1: ['a', 'c']}
    >>> strategy.label_clusters(G, mapping)
    {0: 'AT', 1: 'DE_LU'}
    """

    SUPPORTED_MISSING_POLICIES = ("error", "own_cluster")

    def __init__(
        self,
        attribute: str,
        split_ac_islands: bool = True,
        missing: MissingPolicy = "error",
        ac_island_attr: str = "ac_island",
    ):
        """
        Initialize attribute-based partitioning strategy.

        Parameters
        ----------
        attribute : str
            Node attribute to group by (e.g. ``"bidding_zone"``, ``"country"``).
        split_ac_islands : bool, default=True
            If True and the graph has AC-island data, nodes with the same
            attribute value but in different AC islands go into separate
            clusters.
        missing : {'error', 'own_cluster'}, default='error'
            How to handle nodes where the attribute is absent, None or NaN.
            ``'error'`` raises a :class:`~npap.exceptions.ValidationError`;
            ``'own_cluster'`` collects all such nodes into one extra cluster.
        ac_island_attr : str, default='ac_island'
            Node attribute name containing the AC island ID.

        Raises
        ------
        ValueError
            If ``attribute`` is empty or ``missing`` is not supported.
        """
        if not isinstance(attribute, str) or not attribute:
            raise ValueError("'attribute' must be a non-empty string.")
        if missing not in self.SUPPORTED_MISSING_POLICIES:
            raise ValueError(
                f"Unsupported missing policy: {missing!r}. "
                f"Supported: {', '.join(self.SUPPORTED_MISSING_POLICIES)}"
            )

        self.attribute = attribute
        self.split_ac_islands = split_ac_islands
        self.missing = missing
        self.ac_island_attr = ac_island_attr

        log_debug(
            f"Initialized AttributePartitioning: attribute={attribute}, "
            f"split_ac_islands={split_ac_islands}, missing={missing}",
            LogCategory.PARTITIONING,
        )

    @property
    def required_attributes(self) -> dict[str, list[str]]:
        """
        Required node attributes for attribute-based partitioning.

        Notes
        -----
        ``partition()`` validates this attribute itself instead of using the
        ``validate_required_attributes`` decorator, because the decorator
        rejects any node without the attribute, which would make
        ``missing="own_cluster"`` impossible.
        """
        return {"nodes": [self.attribute], "edges": []}

    def _get_strategy_name(self) -> str:
        """Get descriptive strategy name for error messages."""
        return f"attribute_{self.attribute}"

    def partition(self, graph: nx.Graph, **kwargs) -> dict[int, list[Any]]:
        """
        Partition nodes by the value of ``self.attribute``.

        Parameters
        ----------
        graph : nx.Graph
            NetworkX graph whose nodes carry ``self.attribute``.
        **kwargs : dict
            Additional parameters:

            - n_clusters : Ignored. A warning is logged if it is not None and
              differs from the resulting number of clusters.

            All other keyword arguments (e.g. ``random_state``) are accepted
            and ignored.

        Returns
        -------
        dict[int, list[Any]]
            Dictionary mapping cluster_id -> list of node_ids.

        Raises
        ------
        ValidationError
            If ``missing='error'`` and any node lacks the attribute.
        PartitioningError
            If the graph is empty or an attribute value is not hashable.
        """
        nodes = list(graph.nodes())
        if not nodes:
            raise PartitioningError(
                "Cannot partition an empty graph.", strategy=self._get_strategy_name()
            )

        values, missing_nodes = self._extract_values(graph, nodes)

        if missing_nodes and self.missing == "error":
            sample = missing_nodes[:5]
            raise ValidationError(
                f"Attribute partitioning requires node attribute '{self.attribute}' "
                f"on all nodes. {len(missing_nodes)} of {len(nodes)} node(s) are missing it "
                f"or have None/NaN (first few: {sample}). Set the attribute on all nodes "
                f"or use missing='own_cluster'.",
                missing_attributes={"nodes": [self.attribute]},
                strategy=self._get_strategy_name(),
            )

        ac_islands = self._get_ac_islands(graph, nodes)

        log_info(
            f"Starting attribute partitioning: attribute='{self.attribute}', "
            f"ac_island_split={ac_islands is not None}",
            LogCategory.PARTITIONING,
        )

        partition_map, cluster_keys = self._group(nodes, values, ac_islands)
        validate_partition(partition_map, len(nodes), self._get_strategy_name())

        n_clusters = kwargs.get("n_clusters")
        if n_clusters is not None and n_clusters != len(partition_map):
            log_warning(
                f"n_clusters={n_clusters} is ignored by attribute partitioning; the number "
                f"of clusters is defined by the distinct values of '{self.attribute}' "
                f"({len(partition_map)} clusters).",
                LogCategory.PARTITIONING,
            )

        log_info(
            f"Attribute partitioning complete: {len(partition_map)} clusters "
            f"from attribute '{self.attribute}'",
            LogCategory.PARTITIONING,
        )
        log_debug(
            "Attribute value -> cluster mapping: "
            + ", ".join(
                f"{key[0]!r}"
                + (f" (ac_island={key[1]!r})" if ac_islands is not None else "")
                + f" -> {cid}"
                for cid, key in cluster_keys.items()
            ),
            LogCategory.PARTITIONING,
        )

        return partition_map

    def label_clusters(self, graph: nx.Graph, mapping: dict[int, list[Any]]) -> dict[int, Any]:
        """
        Return the attribute value that defines each cluster.

        Useful for naming aggregated nodes (e.g. ``"DE_LU"``, ``"AT"``) after
        partitioning, e.g. with ``PartitionResult.mapping``. When AC islands
        were split, several clusters can share the same label.

        Parameters
        ----------
        graph : nx.Graph
            The graph that was partitioned.
        mapping : dict[int, list[Any]]
            Mapping of cluster_id to list of node_ids.

        Returns
        -------
        dict[int, Any]
            Mapping of cluster_id to attribute value (None for the cluster of
            nodes with a missing value).

        Raises
        ------
        PartitioningError
            If a cluster contains nodes with different attribute values.
        """
        labels: dict[int, Any] = {}
        for cluster_id, cluster_nodes in mapping.items():
            values, _ = self._extract_values(graph, cluster_nodes)
            distinct = list(dict.fromkeys(values))
            if len(distinct) > 1:
                raise PartitioningError(
                    f"Cluster {cluster_id} contains several values of '{self.attribute}': "
                    f"{distinct[:5]}. The mapping was not produced by this strategy.",
                    strategy=self._get_strategy_name(),
                )
            labels[cluster_id] = distinct[0] if distinct else None
        return labels

    # =========================================================================
    # HELPERS
    # =========================================================================

    @staticmethod
    def _is_missing(value: Any) -> bool:
        """Return True for None and float NaN (as produced by pandas for empty cells)."""
        return value is None or (isinstance(value, float) and math.isnan(value))

    def _extract_values(self, graph: nx.Graph, nodes: list[Any]) -> tuple[list[Any], list[Any]]:
        """
        Read the attribute value of each node.

        Parameters
        ----------
        graph : nx.Graph
            NetworkX graph.
        nodes : list[Any]
            List of node IDs.

        Returns
        -------
        tuple[list[Any], list[Any]]
            Attribute value per node (None where missing) and the list of
            nodes with a missing value.

        Raises
        ------
        PartitioningError
            If an attribute value is not hashable.
        """
        values = []
        missing_nodes = []
        for node in nodes:
            value = graph.nodes[node].get(self.attribute)
            if self._is_missing(value):
                missing_nodes.append(node)
                value = None
            elif not isinstance(value, Hashable):
                raise PartitioningError(
                    f"Node {node!r} has an unhashable value for '{self.attribute}' "
                    f"({type(value).__name__}). Attribute values must be hashable "
                    f"(e.g. str or int).",
                    strategy=self._get_strategy_name(),
                )
            values.append(value)
        return values, missing_nodes

    def _get_ac_islands(self, graph: nx.Graph, nodes: list[Any]) -> list[Any] | None:
        """
        Return AC island IDs per node if splitting applies, otherwise None.

        Parameters
        ----------
        graph : nx.Graph
            NetworkX graph.
        nodes : list[Any]
            List of node IDs.

        Returns
        -------
        list[Any] or None
            AC island ID per node, or None if splitting is disabled or the
            graph has no AC-island data.
        """
        if not self.split_ac_islands:
            return None
        if not has_ac_island_data(graph, nodes, self.ac_island_attr):
            return None
        return extract_ac_islands(graph, nodes, self.ac_island_attr, self._get_strategy_name())

    @staticmethod
    def _sort_rank(items: list[Any]) -> dict[Any, int]:
        """Rank distinct items naturally if comparable, else by string form."""
        distinct = list(dict.fromkeys(items))
        try:
            ordered = sorted(distinct)
        except TypeError:
            ordered = sorted(distinct, key=str)
        return {item: rank for rank, item in enumerate(ordered)}

    def _group(
        self,
        nodes: list[Any],
        values: list[Any],
        ac_islands: list[Any] | None,
    ) -> tuple[dict[int, list[Any]], dict[int, tuple[Any, Any]]]:
        """
        Group nodes into clusters with deterministic, consecutive IDs.

        Parameters
        ----------
        nodes : list[Any]
            Node IDs in graph order.
        values : list[Any]
            Attribute value per node (None for missing).
        ac_islands : list[Any] or None
            AC island per node, or None to group by attribute only.

        Returns
        -------
        tuple[dict[int, list[Any]], dict[int, tuple[Any, Any]]]
            Partition map and the (value, ac_island) key of each cluster.
            The missing-value cluster has key (None, None).
        """
        groups: dict[tuple[Any, Any], list[Any]] = {}
        missing_group: list[Any] = []

        for i, node in enumerate(nodes):
            if values[i] is None:
                missing_group.append(node)
                continue
            island = ac_islands[i] if ac_islands is not None else None
            groups.setdefault((values[i], island), []).append(node)

        island_rank = self._sort_rank([key[1] for key in groups])
        # Python's sort is stable, so equal sort keys keep first-appearance order.
        ordered_keys = sorted(groups, key=lambda key: (str(key[0]), island_rank[key[1]]))

        partition_map: dict[int, list[Any]] = {}
        cluster_keys: dict[int, tuple[Any, Any]] = {}
        for cluster_id, key in enumerate(ordered_keys):
            partition_map[cluster_id] = groups[key]
            cluster_keys[cluster_id] = key

        if missing_group:
            cluster_id = len(partition_map)
            partition_map[cluster_id] = missing_group
            cluster_keys[cluster_id] = (None, None)

        return partition_map, cluster_keys
