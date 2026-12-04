from __future__ import annotations

import hashlib
import heapq
from itertools import count
from typing import Any, Mapping

from road_network import _location_data, _stable_hash


Cell = tuple[int, int]
_NEIGHBORS = tuple(
    (dx, dy)
    for dy in (-1, 0, 1)
    for dx in (-1, 0, 1)
    if dx or dy
)


def _fraction(seed: int, namespace: str) -> float:
    digest = hashlib.sha256(f"{seed}:{namespace}".encode("utf-8")).hexdigest()
    return int(digest[:16], 16) / 16**16


def _hash_index(seed: int, namespace: str, size: int) -> int:
    if size <= 0:
        raise ValueError("Cannot choose an index from an empty collection")
    return int(_stable_hash(f"{seed}:{namespace}"), 16) % size


def _in_bounds(cell: Cell, grid_size: int) -> bool:
    return 0 <= cell[0] < grid_size and 0 <= cell[1] < grid_size


def _adjacent_cells(cell: Cell, grid_size: int) -> set[Cell]:
    x, y = cell
    return {
        candidate
        for candidate in (
            (x - 1, y),
            (x + 1, y),
            (x, y - 1),
            (x, y + 1),
        )
        if _in_bounds(candidate, grid_size)
    }


def _cells_at_distance(
    cell: Cell,
    distance: int,
    grid_size: int,
    blocked: set[Cell],
) -> set[Cell]:
    x, y = cell
    return {
        (candidate_x, candidate_y)
        for candidate_y in range(max(0, y - distance), min(grid_size, y + distance + 1))
        for candidate_x in range(max(0, x - distance), min(grid_size, x + distance + 1))
        if abs(candidate_x - x) + abs(candidate_y - y) == distance
        and (candidate_x, candidate_y) not in blocked
    }


def _fallback_path(
    starts: set[Cell],
    ends: set[Cell],
    blocked: set[Cell],
    seed: int,
    grid_size: int,
) -> list[Cell] | None:
    ordered_starts = sorted(
        starts - blocked,
        key=lambda cell: _stable_hash(f"{seed}:fallback-start:{cell[0]}:{cell[1]}"),
    )
    targets = ends - blocked
    for start in ordered_starts:
        pending = [start]
        previous: dict[Cell, Cell | None] = {start: None}
        target = None
        cursor = 0
        while cursor < len(pending):
            current = pending[cursor]
            cursor += 1
            if current in targets:
                target = current
                break
            for dx, dy in _NEIGHBORS:
                neighbor = (current[0] + dx, current[1] + dy)
                if (
                    _in_bounds(neighbor, grid_size)
                    and neighbor not in blocked
                    and neighbor not in previous
                ):
                    previous[neighbor] = current
                    pending.append(neighbor)
        if target is None:
            continue
        path = []
        current = target
        while current is not None:
            path.append(current)
            current = previous[current]
        path.reverse()
        return path
    return None


def _route_cells(
    start: Cell,
    goals: set[Cell],
    blocked: set[Cell],
    seed: int,
    grid_size: int,
    route_jitter: float,
    diagonal_step_cost: float,
    straight_run_threshold: int,
    straight_run_penalty: float,
) -> list[Cell] | None:
    available_goals = goals - blocked
    if start in blocked or not available_goals:
        return None

    serial = count()
    start_state = (start[0], start[1], -1, 0)
    distances = {start_state: 0.0}
    previous: dict[
        tuple[int, int, int, int],
        tuple[int, int, int, int],
    ] = {}
    queue = [(0.0, next(serial), start_state)]
    final_state = None

    while queue:
        cost, _, state = heapq.heappop(queue)
        if cost != distances.get(state):
            continue
        cell = (state[0], state[1])
        if cell in available_goals:
            final_state = state
            break
        previous_direction, previous_run = state[2], state[3]
        for direction, (dx, dy) in enumerate(_NEIGHBORS):
            neighbor = (cell[0] + dx, cell[1] + dy)
            if not _in_bounds(neighbor, grid_size) or neighbor in blocked:
                continue
            run_length = (
                min(straight_run_threshold, previous_run + 1)
                if direction == previous_direction
                else 1
            )
            step_cost = diagonal_step_cost if dx and dy else 1.0
            step_cost += _fraction(
                seed,
                f"river-edge:{min(cell, neighbor)}:{max(cell, neighbor)}",
            ) * route_jitter
            if (
                direction == previous_direction
                and run_length >= straight_run_threshold
            ):
                step_cost += straight_run_penalty
            next_state = (neighbor[0], neighbor[1], direction, run_length)
            next_cost = cost + step_cost
            if next_cost >= distances.get(next_state, float("inf")):
                continue
            distances[next_state] = next_cost
            previous[next_state] = state
            heapq.heappush(queue, (next_cost, next(serial), next_state))

    if final_state is None:
        return None
    path: list[Cell] = []
    current = final_state
    while True:
        path.append((current[0], current[1]))
        if current == start_state:
            break
        current = previous[current]
    path.reverse()
    return path


def _append_segment(path: list[Cell], segment: list[Cell]) -> None:
    if not path:
        path.extend(segment)
    elif segment:
        path.extend(segment[1:])


def _river_path_points(
    cells: list[Cell],
    seed: int,
    river_id: str,
    cell_jitter: float,
) -> list[dict[str, float]]:
    points = []
    for index, (cell_x, cell_y) in enumerate(cells):
        x_jitter = (
            _fraction(seed, f"{river_id}:{index}:x") * 2.0 - 1.0
        ) * cell_jitter
        y_jitter = (
            _fraction(seed, f"{river_id}:{index}:y") * 2.0 - 1.0
        ) * cell_jitter
        points.append({
            "x": round(cell_x + 0.5 + x_jitter, 4),
            "y": round(cell_y + 0.5 + y_jitter, 4),
        })
    return points


def _feature(
    river_id: str,
    name: str,
    cells: list[Cell],
    seed: int,
    river_rules: Mapping[str, Any],
    warnings: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "type": "river",
        "id": river_id,
        "name": name,
        "width": float(river_rules["width"]),
        "path": _river_path_points(
            cells,
            seed,
            river_id,
            float(river_rules["cell_jitter"]),
        ),
        "cells": [[x, y] for x, y in cells],
        "bridges": [],
        "riverWarnings": list(warnings or []),
    }


def _tributary_cells(
    main_cells: list[Cell],
    blocked: set[Cell],
    seed: int,
    grid_size: int,
    river_rules: Mapping[str, Any],
) -> list[Cell] | None:
    if not river_rules["tributary_enabled"]:
        return None
    if _fraction(seed, "river-tributary-choice") >= float(
        river_rules["tributary_chance"]
    ):
        return None
    if len(main_cells) < 4:
        return None

    origin_index = 1 + _hash_index(
        seed,
        "river-tributary-origin",
        len(main_cells) - 2,
    )
    origin = main_cells[origin_index]
    desired_length = int(river_rules["tributary_min_length"]) + _hash_index(
        seed,
        "river-tributary-length",
        int(river_rules["tributary_max_length"])
        - int(river_rules["tributary_min_length"])
        + 1,
    )
    targets = {
        (x, y)
        for y in range(grid_size)
        for x in range(grid_size)
        if abs(x - origin[0]) + abs(y - origin[1]) == desired_length
        and (x, y) not in blocked
        and (x, y) not in main_cells
    }
    if not targets:
        return None
    tributary_blocked = blocked | (set(main_cells) - {origin})
    route = _route_cells(
        origin,
        targets,
        tributary_blocked,
        seed + 1,
        grid_size,
        float(river_rules["route_jitter"]),
        float(river_rules["diagonal_step_cost"]),
        int(river_rules["straight_run_threshold"]),
        float(river_rules["straight_run_penalty"]),
    )
    if route is None or len(route) - 1 > int(river_rules["tributary_max_length"]):
        return None
    if len(route) - 1 < int(river_rules["tributary_min_length"]):
        return None
    return route


def generate_river_features(
    locations: list[dict[str, Any]],
    seed: int,
    grid_size: int,
    river_rules: Mapping[str, Any],
    *,
    require_all_waypoints: bool = True,
) -> list[dict[str, Any]]:
    if grid_size < 2:
        raise ValueError("grid_size must be at least two for river generation")
    by_id, coordinates = _location_data(locations, grid_size)

    blocked = set(coordinates.values())
    gate_cells = {
        (x, y - 1)
        for x, y in coordinates.values()
        if y > 0
    }
    blocked.update(gate_cells)

    horizontal = _hash_index(seed, "river-edge-axis", 2) == 0
    if horizontal:
        start_edge = {(0, y) for y in range(grid_size)}
        end_edge = {(grid_size - 1, y) for y in range(grid_size)}
        projection = lambda cell: (cell[0], cell[1])
    else:
        start_edge = {(x, 0) for x in range(grid_size)}
        end_edge = {(x, grid_size - 1) for x in range(grid_size)}
        projection = lambda cell: (cell[1], cell[0])

    starts = sorted(start_edge - blocked)
    ends = sorted(end_edge - blocked)
    warnings: list[str] = []
    if not starts or not ends:
        warnings.append(
            "Primary river routing failed: no free opposing edge cell; "
            "used a deterministic fallback route"
        )
        fallback = _fallback_path(
            start_edge,
            end_edge,
            blocked,
            seed,
            grid_size,
        )
        main_river = _feature(
            "river_main",
            "Ashen River",
            fallback or [],
            seed,
            river_rules,
            warnings,
        )
        return [main_river]
    current = starts[_hash_index(seed, "river-start-cell", len(starts))]
    river_cells = [current]

    required_types = tuple(river_rules["required_location_types"])
    optional_types = tuple(river_rules.get("optional_location_types", ()))
    waypoint_records: list[tuple[tuple[int, int], str, set[Cell], bool]] = []
    by_type: dict[str, list[dict[str, Any]]] = {}
    for location in by_id.values():
        by_type.setdefault(str(location.get("type", "")).casefold(), []).append(location)

    for location_type in required_types:
        matching = sorted(by_type.get(location_type, []), key=lambda item: item["id"])
        if not matching:
            if require_all_waypoints:
                raise ValueError(
                    f"River waypoint location type {location_type!r} is missing"
                )
            continue
        location = matching[0]
        location_cell = coordinates[location["id"]]
        candidates = _adjacent_cells(location_cell, grid_size) - blocked
        if not candidates:
            candidates = _cells_at_distance(
                location_cell,
                2,
                grid_size,
                blocked,
            )
        if not candidates:
            warnings.append(
                f"Skipped required river waypoint {location['id']!r}: "
                "no free cell at distance 1 or 2"
            )
            continue
        waypoint_records.append(
            (location_cell, location["id"], candidates, True)
        )

    for location_type in optional_types:
        for location in sorted(by_type.get(location_type, []), key=lambda item: item["id"]):
            location_cell = coordinates[location["id"]]
            candidates = _adjacent_cells(location_cell, grid_size) - blocked
            if candidates:
                waypoint_records.append(
                    (location_cell, location["id"], candidates, False)
                )

    waypoint_records.sort(
        key=lambda item: (*projection(item[0]), item[1])
    )
    for _, location_id, waypoint_cells, required in waypoint_records:
        segment = _route_cells(
            current,
            waypoint_cells,
            blocked,
            seed,
            grid_size,
            float(river_rules["route_jitter"]),
            float(river_rules["diagonal_step_cost"]),
            int(river_rules["straight_run_threshold"]),
            float(river_rules["straight_run_penalty"]),
        )
        if segment is None:
            if required:
                warnings.append(
                    f"Skipped required river waypoint {location_id!r}: "
                    "no route found"
                )
            continue
        _append_segment(river_cells, segment)
        current = river_cells[-1]

    end_order = sorted(
        ends,
        key=lambda cell: _stable_hash(f"{seed}:river-end-cell:{cell[0]}:{cell[1]}"),
    )
    final_segment = None
    for endpoint in end_order:
        final_segment = _route_cells(
            current,
            {endpoint},
            blocked,
            seed,
            grid_size,
            float(river_rules["route_jitter"]),
            float(river_rules["diagonal_step_cost"]),
            int(river_rules["straight_run_threshold"]),
            float(river_rules["straight_run_penalty"]),
        )
        if final_segment is not None:
            break
    if final_segment is None:
        warnings.append(
            "Primary river routing failed; used a deterministic fallback route"
        )
        fallback = _fallback_path(
            start_edge,
            end_edge,
            blocked,
            seed,
            grid_size,
        )
        river_cells = fallback or []
    else:
        _append_segment(river_cells, final_segment)

    rivers = [
        _feature(
            "river_main",
            "Ashen River",
            river_cells,
            seed,
            river_rules,
            warnings,
        )
    ]
    tributary = _tributary_cells(
        river_cells,
        blocked,
        seed,
        grid_size,
        river_rules,
    )
    if tributary:
        rivers.append(
            _feature(
                "river_tributary",
                "Ashen River Tributary",
                tributary,
                seed,
                river_rules,
            )
        )
    return rivers
