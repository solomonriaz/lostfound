"""Plan a search for a missing hiker, and learn from every place that turned out to be empty.

The map says how likely the hiker is to be in each cell. Looking at a cell and seeing nothing makes
that cell less likely and all others a bit more likely. How much less depends on the ground: in a
forest you can walk past someone. The hiker may also be walking.

The searcher moves one cell per step, so the best place to look is not always worth the way. Finding
the best route is a hard problem. This plans a number of steps ahead exactly, with branch and bound,
goes a part of the way, and plans again.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import NamedTuple

import numpy as np

Cell = tuple[int, int]
MOVES = ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1))


class Area(NamedTuple):
    chance: np.ndarray  # where the hiker may be, adds up to 1
    sight: np.ndarray  # chance to see someone who is in the cell, when looking there
    wander: float = 0.0  # chance that the hiker walks to a neighbouring cell in one step


def drift(chance: np.ndarray, wander: float) -> np.ndarray:
    """The map one step later. Whoever would leave the map stays where they are."""
    if not wander:
        return chance
    padded = np.pad(chance, 1, mode="edge")
    around = padded[:-2, 1:-1] + padded[2:, 1:-1] + padded[1:-1, :-2] + padded[1:-1, 2:]
    return (1 - wander) * chance + wander / 4 * around


def follow(area: Area, route: Sequence[Cell]) -> tuple[np.ndarray, np.ndarray]:
    """What happens on a route: the chance to have found the hiker after every step, and the map of
    where they still can be. The map adds up to the chance that they are not found yet."""
    chance, found = area.chance.copy(), []
    for number, cell in enumerate(route):
        if number and area.wander:
            chance = drift(chance, area.wander)
        found.append(chance[cell] * area.sight[cell])
        chance[cell] -= found[-1]
    return np.cumsum(found), chance


class Planner:
    """The best route over the next `steps` steps, by branch and bound.

    The bound comes from Lau, Huang and Dissanayake (2008). It adds up the chances of all looks as if
    earlier looks had not lowered them, except for the look right before. That is never too low, and
    it can be computed for all cells at once.

    `pull` says how much it is worth to end up close to where the hiker still may be. Without it, a
    planner that sees only empty cells would not know where to go.
    """

    def __init__(self, area: Area, steps: int, pull: float = 0.0, fade: float = 0.85) -> None:
        self.steps, self.wander, self.pull = steps, area.wander, pull
        self.shape, self.sight = area.sight.shape, area.sight.ravel()
        rows, columns = self.shape
        n = rows * columns
        r, c = np.indices(self.shape).reshape(2, -1)
        self.to = np.stack([np.where((r + dr >= 0) & (r + dr < rows) & (c + dc >= 0) & (c + dc < columns), (r + dr) * columns + c + dc, n) for dr, dc in MOVES])  # fmt: skip
        self.back = np.where(self.to < n, self.to, np.arange(n))  # who walks off the map stays
        # What a look takes away from the next one, for every cell and every move from it.
        stays = np.array([1 - area.wander, *[area.wander / 4] * 4])[:, None]
        self.taken = stays * self.sight * np.append(self.sight, 0.0)[self.to]
        self.near = [
            fade ** np.abs(np.subtract.outer(np.arange(k), np.arange(k))) for k in self.shape
        ]
        self.nodes = 0

    def _drift(self, chance: np.ndarray) -> np.ndarray:
        if not self.wander:
            return chance
        return (1 - self.wander) * chance + self.wander / 4 * chance[self.back[1:]].sum(axis=0)

    def _end(self, chance: np.ndarray) -> np.ndarray:
        """What it is worth to stop in each cell: chances nearby, less the farther away they are."""
        if not self.pull:
            return np.zeros_like(chance)
        worth = (chance * self.sight).reshape(self.shape)
        return self.pull * (self.near[0] @ worth @ self.near[1]).ravel()

    def _promise(self, chance: np.ndarray, left: int) -> np.ndarray:
        """[move, cell]: at most this much can still be gained by making this move from this cell.
        `chance` is the map after the latest look, before the hiker's next step."""
        maps = [chance]
        for _ in range(left):
            maps.append(self._drift(maps[-1]))
        after = self._end(maps[-1])
        for t in range(left, 0, -1):
            gain = np.append(maps[t] * self.sight + after, -np.inf)[self.to]
            if t > 1:  # the look before this one has already taken its share away
                gain -= self.taken * maps[t - 1]
            after = gain.max(axis=0)
        return gain

    def plan(self, chance: np.ndarray, at: Cell) -> tuple[list[Cell], float]:
        """The route from here, without the starting cell, and what it is worth."""
        self.best, self.route, self.nodes, self.known = -1.0, [], 0, set()
        self._search(chance.ravel(), at[0] * self.shape[1] + at[1], self.steps, 0.0, [])
        return [divmod(cell, self.shape[1]) for cell in self.route], self.best

    def _search(self, chance: np.ndarray, at: int, left: int, gained: float, route: list[int]) -> None:  # fmt: skip
        if left == 0:
            total = gained + self._end(chance)[at]
            if total > self.best + 1e-12:
                self.best, self.route = total, route
            return
        if not self.wander:  # the order of the looks does not matter for a hiker who rests
            same = (at, tuple(sorted(route)))
            if same in self.known:
                return
            self.known.add(same)
        self.nodes += 1
        promise = self._promise(chance, left)[:, at]
        moved = self._drift(chance)
        for number in np.argsort(-promise):
            if gained + promise[number] <= self.best + 1e-12:
                break
            cell = int(self.to[number, at])
            seen = moved[cell] * self.sight[cell]
            later = moved.copy()
            later[cell] -= seen
            self._search(later, cell, left - 1, gained + seen, [*route, cell])


Strategy = Callable[[Area, Cell, int], list[Cell]]  # a route with this many cells, start included


def ahead(area: Area, start: Cell, length: int, steps: int = 8, use: int = 4, pull: float = 0.3) -> list[Cell]:  # fmt: skip
    """Plans some steps, walks a part of them, and plans again."""
    route, planner = [start], Planner(area, steps, pull)
    chance = follow(area, route)[1]
    while len(route) < length:
        for cell in planner.plan(chance, route[-1])[0][: min(use, length - len(route))]:
            route.append(cell)
            chance = drift(chance, area.wander).copy()
            chance[cell] *= 1 - area.sight[cell]
    return route


def nearest_best(area: Area, start: Cell, length: int) -> list[Cell]:
    """Always walks to the cell with the highest chance to see the hiker, and looks on the way."""
    route = [start]
    chance = follow(area, route)[1]
    goal = None
    while len(route) < length:
        if goal is None or goal == route[-1]:
            goal = np.unravel_index((chance * area.sight).argmax(), chance.shape)
        r, c = route[-1]
        if r != goal[0]:
            cell = (r + (1 if goal[0] > r else -1), c)
        else:
            cell = (r, c + int(np.sign(goal[1] - c)))
        route.append((int(cell[0]), int(cell[1])))
        chance = drift(chance, area.wander).copy()
        chance[cell] *= 1 - area.sight[cell]
    return route


def square(area: Area, start: Cell, length: int) -> list[Cell]:
    """The expanding square that rescue handbooks teach: round and round, away from the start."""
    route, (r, c), side = [start], start, 1
    turns = ((0, 1), (1, 0), (0, -1), (-1, 0))
    number = 0
    while len(route) < length:
        for _ in range(side):
            r, c = r + turns[number % 4][0], c + turns[number % 4][1]
            inside = (int(np.clip(r, 0, area.sight.shape[0] - 1)), int(np.clip(c, 0, area.sight.shape[1] - 1)))  # fmt: skip
            if inside != route[-1]:
                route.append(inside)
        number += 1
        side += number % 2 == 0
    return route[:length]


def lanes(area: Area, start: Cell, length: int) -> list[Cell]:
    """Up and down the whole map in parallel lanes, from the corner closest to the start."""
    rows, columns = area.sight.shape
    order = [(r, c if r % 2 == 0 else columns - 1 - c) for r in range(rows) for c in range(columns)]
    if start[0] >= rows / 2:
        order = [(rows - 1 - r, c) for r, c in order]
    if start[1] >= columns / 2:
        order = [(r, columns - 1 - c) for r, c in order]
    route = [start]
    for goal in order * (length // len(order) + 2):
        while route[-1] != goal and len(route) < length:
            (r, c), dr = route[-1], np.sign(goal[0] - route[-1][0])
            route.append((int(r + dr), c) if dr else (r, int(c + np.sign(goal[1] - c))))
    return route[:length]


def without_travel(area: Area, looks: int) -> float:
    """At most this much can be found by anyone who looks at one cell per step. It assumes that the
    searcher can be anywhere at once. Only for a hiker who stays in one place."""
    if area.wander:
        raise ValueError("this bound needs a hiker who does not move")
    gains = area.chance.ravel() * area.sight.ravel()
    left = 1 - area.sight.ravel()
    every = np.concatenate([gains * left**k for k in range(looks)])
    return float(np.sort(every)[::-1][:looks].sum())


def wilderness(size: int = 24, seed: int = 0, wander: float = 0.0) -> tuple[Area, Cell]:
    """A made-up map. The hiker was last seen in the middle, and is more likely to be on or near a
    path. Half of the ground is forest, where people are easy to miss."""
    rng = np.random.default_rng(seed)
    rough = rng.normal(size=(size, size))
    for _ in range(4):
        padded = np.pad(rough, 1, mode="edge")
        rough = (padded[:-2, 1:-1] + padded[2:, 1:-1] + padded[1:-1, :-2] + padded[1:-1, 2:] + rough) / 5  # fmt: skip
    sight = np.where(rough > np.median(rough), 0.25, 0.85)
    middle = (size // 2, size // 2)
    rows, columns = np.indices((size, size))
    away = np.hypot(rows - middle[0], columns - middle[1])
    chance = np.exp(-0.5 * ((away - size / 5) / (size / 7)) ** 2)
    path = np.zeros((size, size), bool)
    for _ in range(3):
        at, way = np.array(middle, float), rng.uniform(0, 2 * np.pi)
        while (at >= 0).all() and (at < size).all():
            path[int(at[0]), int(at[1])] = True
            way += rng.normal(scale=0.25)
            at += 0.5 * np.array([np.sin(way), np.cos(way)])
    chance *= np.where(path, 6, 1) * rng.gamma(2, size=chance.shape)
    return Area(chance / chance.sum(), sight, wander), middle
