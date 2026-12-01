# Attribute Partitioning

Groups nodes by the value of an existing categorical node attribute. Each distinct value becomes one cluster.

Use this when the regions are already defined outside NPAP, for example **bidding zones**, countries, TSO control areas or NUTS regions. A typical use case is aggregating a European grid model to one node per bidding zone. NPAP does not look up these regions: your loader or pre-processing step writes the value to each node, and NPAP partitions by it.

## Required Attributes

- **Nodes**: the attribute to group by (e.g. `bidding_zone`)

## Available Strategies

| Strategy | Attribute |
|----------|-----------|
| `attribute_bidding_zone` | `bidding_zone` |
| `attribute_country` | `country` |

Any other attribute can be used by registering your own instance (see [below](#custom-attributes)).

## Basic Usage

```python
import networkx as nx
import npap
from npap.interfaces import AggregationMode

G = nx.DiGraph()
G.add_node("bus_1", lat=48.2, lon=16.4, demand=50.0)
G.add_node("bus_2", lat=47.1, lon=15.4, demand=30.0)
G.add_node("bus_3", lat=48.1, lon=11.6, demand=80.0)
G.add_edge("bus_1", "bus_2", x=0.1)
G.add_edge("bus_2", "bus_3", x=0.2)

# Write the region of each bus to a node attribute
zones = {"bus_1": "AT", "bus_2": "AT", "bus_3": "DE_LU"}
nx.set_node_attributes(G, zones, "bidding_zone")

manager = npap.PartitionAggregatorManager()
manager.load_data("networkx_direct", graph=G)

partition = manager.partition("attribute_bidding_zone")
print(partition.mapping)
# {0: ['bus_1', 'bus_2'], 1: ['bus_3']}

aggregated = manager.aggregate(mode=AggregationMode.SIMPLE)
print(aggregated.number_of_nodes())
# 2
```

## Cluster IDs and Labels

Cluster IDs are consecutive integers starting at 0, in a deterministic order: sorted by the string form of the attribute value, then by AC island. Nodes inside a cluster keep the graph's node order. Running the same partition twice gives the same IDs.

To name the clusters by their attribute value (e.g. for the aggregated nodes), use `label_clusters`:

```python
from npap.partitioning import AttributePartitioning

labels = AttributePartitioning(attribute="bidding_zone").label_clusters(G, partition.mapping)
print(labels)
# {0: 'AT', 1: 'DE_LU'}
```

## Number of Clusters

The number of clusters is set by the data, so `n_clusters` is not used. If you pass an `n_clusters` that differs from the number of distinct values, NPAP logs a warning and ignores it. Other keyword arguments such as `random_state` are accepted and ignored, so the strategy can be used in code that passes the same arguments to every strategy.

## AC-Island Handling

If every node has an `ac_island` attribute (set automatically by `va_loader`), nodes with the same attribute value but in **different AC islands** are put into separate clusters. For example, a bidding zone that spans two AC islands connected only by HVDC results in two clusters, both labelled with that zone. This keeps each aggregated node within one synchronous area.

If the graph has no AC-island data, nodes are grouped by the attribute only. To turn off the split, set `split_ac_islands=False`:

```python
strategy = AttributePartitioning(attribute="bidding_zone", split_ac_islands=False)
```

## Missing Values

A node's value counts as missing if the attribute is absent, `None`, or `NaN` (as produced by pandas for empty cells). The `missing` parameter controls what happens:

| `missing` | Behaviour |
|-----------|-----------|
| `"error"` (default) | Raises {py:class}`~npap.exceptions.ValidationError` listing the first few affected nodes and the total count |
| `"own_cluster"` | Puts all nodes with a missing value into one extra cluster, which gets the last cluster ID |

```python
strategy = AttributePartitioning(attribute="bidding_zone", missing="own_cluster")
```

## Custom Attributes

Register an {py:class}`~npap.partitioning.AttributePartitioning` instance under a name of your choice to partition by any other node attribute:

```python
from npap.partitioning import AttributePartitioning

manager = npap.PartitionAggregatorManager()
manager.partitioning_manager.register_strategy(
    "attribute_tso_area",
    AttributePartitioning(attribute="tso_area", missing="own_cluster"),
)

manager.load_data("networkx_direct", graph=G)
partition = manager.partition("attribute_tso_area")
```
