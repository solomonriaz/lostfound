from itertools import pairwise, product

import numpy as np
import pytest

from lostfound import (
    MOVES,
    Area,
    Planner,
    ahead,
    drift,
    follow,
    lanes,
    nearest_best,
    square,
    wilderness,
    without_travel,
)


def random_area(seed, shape=(4, 5), wander=0.0):
    rng = np.random.default_rng(seed)
    return Area(
        rng.dirichlet(np.ones(shape[0] * shape[1])).reshape(shape),
        rng.uniform(0.2, 1, shape),
        wander,
    )


def every_route(shape, at, steps):
    for moves in product(MOVES, repeat=steps):
        route, (r, c) = [], at
        for dr, dc in moves:
            r, c = r + dr, c + dc
            if not (0 <= r < shape[0] and 0 <= c < shape[1]):
                break
            route.append((r, c))
        else:
            yield route


@pytest.mark.parametrize("wander", [0.0, 0.3, 1.0])
@pytest.mark.parametrize("seed", range(6))
def test_the_plan_is_the_best_of_all_routes(seed, wander):
    area, at = random_area(seed, wander=wander), (1, 2)
    seen = follow(area, [at])
    best = (
        max(follow(area, [at, *route])[0][-1] for route in every_route((4, 5), at, 5)) - seen[0][0]
    )
    planner = Planner(area, 5)
    route, worth = planner.plan(seen[1], at)
    assert worth == pytest.approx(best)
    assert follow(area, [at, *route])[0][-1] - seen[0][0] == pytest.approx(best)
    assert planner.nodes < 5**4 / 2  # and most of them were never looked at


@pytest.mark.parametrize("wander", [0.0, 0.4])
@pytest.mark.parametrize("pull", [0.0, 0.5])
def test_the_bound_is_never_too_low(wander, pull):
    for seed in range(10):
        area, at = random_area(seed, wander=wander), (2, 2)
        chance = follow(area, [at])[1]
        planner = Planner(area, 4, pull)
        promise = planner._promise(chance.ravel(), 4)[:, 2 * 5 + 2].max()
        for route in every_route((4, 5), at, 4):
            gained, left = follow(area, [at, *route])
            r, c = route[-1]
            real = gained[-1] - gained[0] + planner._end(left.ravel())[r * 5 + c]
            assert real <= promise + 1e-12


def test_the_numbers_match_simulated_hikers():
    """Lets 20,000 hikers walk around and counts how many are found."""
    area, at = random_area(3, (6, 6), wander=0.3), (3, 3)
    route = ahead(area, at, 15, steps=4, use=2)
    promised = follow(area, route)[0]
    rng = np.random.default_rng(0)
    n = 20_000
    cells = rng.choice(36, size=n, p=area.chance.ravel())
    r, c = cells // 6, cells % 6
    lost, found = np.ones(n, bool), []
    for number, cell in enumerate(route):
        if number:
            walks = rng.random(n) < area.wander
            way = np.array(MOVES[1:])[rng.integers(4, size=n)]
            r = np.where(walks, np.clip(r + way[:, 0], 0, 5), r)
            c = np.where(walks, np.clip(c + way[:, 1], 0, 5), c)
        lost &= ~((r == cell[0]) & (c == cell[1]) & (rng.random(n) < area.sight[cell]))
        found.append(1 - lost.mean())
    assert np.abs(found - promised).max() < 0.015


def test_drift_keeps_everyone_on_the_map():
    area = random_area(0)
    assert drift(area.chance, 0.7).sum() == pytest.approx(1)
    assert (drift(area.chance, 0.0) == area.chance).all()


@pytest.mark.parametrize("strategy", [ahead, nearest_best, square, lanes])
@pytest.mark.parametrize("wander", [0.0, 0.2])
def test_routes_are_walkable(strategy, wander):
    area, start = wilderness(12, 1, wander)
    route = strategy(area, start, 60)
    assert len(route) == 60 and route[0] == start
    assert all(abs(a[0] - b[0]) + abs(a[1] - b[1]) <= 1 for a, b in pairwise(route))
    assert all(0 <= r < 12 and 0 <= c < 12 for r, c in route)
    found, left = follow(area, route)
    assert found[-1] + left.sum() == pytest.approx(1)
    if not wander:
        assert found[-1] <= without_travel(area, 60) + 1e-12


def test_lanes_cover_the_whole_map():
    area, start = wilderness(8, 0)
    assert len(set(lanes(area, start, 100))) == 64
