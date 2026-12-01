"""
Partitioning strategies for network partitioning and aggregation.

This module provides strategies for partitioning network graphs into clusters.

Strategies
----------
AttributePartitioning
    Partition by the value of an existing categorical node attribute
    (e.g. bidding zone, country), optionally split by AC island.
GeographicalPartitioning
    Partition based on geographical coordinates using various algorithms
    (kmeans, kmedoids, dbscan, hdbscan, hierarchical).
ElectricalDistancePartitioning
    Partition based on electrical distance using PTDF analysis.
InputDataCongestionSensitivePartitioning
    Partition based on congestion sensitivity using PTDF and network data.
VAGeographicalPartitioning
    Voltage-aware geographical partitioning respecting voltage level boundaries.
VAElectricalDistancePartitioning
    Voltage-aware electrical distance partitioning with AC island awareness.
"""

from .attribute import AttributePartitioning
from .electrical import ElectricalDistancePartitioning
from .geographical import GeographicalPartitioning
from .input_data_congestion_sensitive import InputDataCongestionSensitivePartitioning
from .locational_marginal_price import LMPConfig, LMPPartitioning
from .va_electrical import VAElectricalDistancePartitioning
from .va_geographical import VAGeographicalPartitioning

__all__ = [
    "AttributePartitioning",
    "ElectricalDistancePartitioning",
    "GeographicalPartitioning",
    "InputDataCongestionSensitivePartitioning",
    "LMPConfig",
    "LMPPartitioning",
    "VAElectricalDistancePartitioning",
    "VAGeographicalPartitioning",
]
