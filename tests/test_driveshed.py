from __future__ import annotations

import math

import h3
import networkx as nx
import pytest
from shapely.geometry import Point

from osmh3nx import driveshed as dshed


def test_estimate_driveshed_buffer_miles_matches_45km_default() -> None:
    buffer_miles = dshed.estimate_driveshed_buffer_miles(
        max_travel_minutes=20.0,
        buffer_speed_mph=60.0,
        buffer_factor=dshed.DEFAULT_SEARCH_BUFFER_FACTOR,
        min_buffer_miles=0.0,
    )

    assert math.isclose(buffer_miles, 27.96170365068003, rel_tol=0.0, abs_tol=1e-9)


def test_estimate_driveshed_buffer_miles_respects_minimum() -> None:
    buffer_miles = dshed.estimate_driveshed_buffer_miles(
        max_travel_minutes=1.0,
        buffer_speed_mph=10.0,
        buffer_factor=1.0,
        min_buffer_miles=2.0,
    )

    assert buffer_miles == 2.0


def test_build_driveshed_search_polygon_contains_origin() -> None:
    origin = Point(-79.94143, 37.27097)
    polygon = dshed.build_driveshed_search_polygon(
        origin,
        max_travel_minutes=5.0,
        min_buffer_miles=0.0,
    )

    assert polygon.contains(origin) or polygon.touches(origin)


def test_build_h3_driveshed_from_prebuilt_graph(
    sample_h3_cells: dict[str, str],
) -> None:
    origin_cell = sample_h3_cells["origin_cell"]
    neighbor_cell = sample_h3_cells["neighbor_cell"]
    lat, lng = h3.cell_to_latlng(origin_cell)
    origin = Point(lng, lat)

    graph = nx.Graph()
    graph.add_edge(
        origin_cell,
        neighbor_cell,
        travel_time_route=120.0,
        observed_step_time_raw_sec=120.0,
        step_time_floored_sec=120.0,
        step_time_route_sec=120.0,
        step_time_postcalibrated_sec=120.0,
        centroid_dist_miles=0.5,
        floor_applied=False,
    )

    result = dshed.build_h3_driveshed_from_point(
        origin,
        max_travel_minutes=5.0,
        h3_res=10,
        weight_attr="travel_time_route",
        h3_graph=graph,
        search_polygon_wgs84=None,
        snap_max_k=0,
    )

    assert result.origin_h3_cell == origin_cell
    assert result.origin_h3_cell_graph == origin_cell
    assert set(result.reachable_cells_gdf["h3_cell"]) == {origin_cell, neighbor_cell}
    assert result.reachable_edges_gdf["travel_time_sec"].tolist() == [120.0]


@pytest.mark.parametrize("edge_seconds", [None, 120.0], ids=["isolated", "over-cutoff"])
def test_build_h3_driveshed_with_only_origin_reachable(
    sample_h3_cells: dict[str, str], edge_seconds: float | None
) -> None:
    origin_cell = sample_h3_cells["origin_cell"]
    lat, lng = h3.cell_to_latlng(origin_cell)
    graph = nx.Graph()
    graph.add_node(origin_cell)
    if edge_seconds is not None:
        graph.add_edge(
            origin_cell,
            sample_h3_cells["neighbor_cell"],
            travel_time_route=edge_seconds,
        )

    result = dshed.build_h3_driveshed_from_point(
        Point(lng, lat), h3_graph=graph, h3_res=10, max_travel_minutes=1.0, snap_max_k=0
    )

    assert result.distances_seconds == {origin_cell: 0.0}
    assert result.paths == {origin_cell: [origin_cell]}
    cells = result.reachable_cells_gdf
    assert cells["h3_cell"].tolist() == [origin_cell]
    assert cells["travel_time_sec"].tolist() == [0.0]
    assert result.driveshed_gdf["n_cells"].tolist() == [1]
    assert result.driveshed_gdf.geometry.iloc[0].equals(cells.geometry.iloc[0])

    edges = result.reachable_edges_gdf
    assert edges.empty
    assert edges.geometry.name == "geometry"
    assert edges.crs.to_epsg() == 4326
    assert list(edges.columns) == [
        "from_h3_cell",
        "to_h3_cell",
        "is_directed_graph",
        "travel_time_sec",
        "travel_time_minutes",
        "observed_step_time_raw_sec",
        "step_time_floored_sec",
        "step_time_route_sec",
        "step_time_postcalibrated_sec",
        "centroid_dist_miles",
        "floor_applied",
        "geometry",
    ]


def test_build_h3_driveshed_rejects_empty_graph() -> None:
    with pytest.raises(ValueError, match="h3_graph has no edges"):
        dshed.build_h3_driveshed_from_point(
            Point(-79.94143, 37.27097), h3_graph=nx.Graph()
        )


def test_build_h3_driveshed_from_prebuilt_graph_rejects_missing_weight(
    sample_h3_cells: dict[str, str],
) -> None:
    origin_cell = sample_h3_cells["origin_cell"]
    neighbor_cell = sample_h3_cells["neighbor_cell"]
    lat, lng = h3.cell_to_latlng(origin_cell)
    origin = Point(lng, lat)

    graph = nx.Graph()
    graph.add_edge(origin_cell, neighbor_cell, some_other_weight=30.0)

    with pytest.raises(ValueError, match="weight_attr 'travel_time_route' not present"):
        dshed.build_h3_driveshed_from_point(
            origin,
            max_travel_minutes=5.0,
            h3_res=10,
            weight_attr="travel_time_route",
            h3_graph=graph,
            snap_max_k=0,
        )
