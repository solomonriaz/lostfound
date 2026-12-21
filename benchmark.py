"""Four ways to search 20 maps, with a hiker who rests, walks, or is not where the map says.
Writes results.json."""

import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np

from lostfound import ahead, follow, lanes, nearest_best, square, wilderness, without_travel

SIZE, STEPS, MAPS = 24, 240, 20
WAYS = {
    "lanes": lanes,
    "expanding square": square,
    "nearest best cell": nearest_best,
    "planned ahead": ahead,
}
CASES = {"resting": (0.0, 0.0), "walking": (0.2, 0.0), "map half wrong": (0.0, 0.5)}


def run(job):
    case, way, seed = job
    wander, wrong = CASES[case]
    area, start = wilderness(SIZE, seed, wander)
    route = WAYS[way](area, start, STEPS)
    # With a wrong map, the hiker is really somewhere else: half of the time, anywhere at all.
    truth = area._replace(chance=(1 - wrong) * area.chance + wrong / area.chance.size)
    found = follow(truth, route)[0]
    bound = without_travel(area, STEPS) if case == "resting" else None
    return float(found[59]), float(found[119]), float(found[-1]), bound


if __name__ == "__main__":
    table = []
    with ProcessPoolExecutor() as pool:
        for case, way in product(CASES, WAYS):
            rows = list(pool.map(run, [(case, way, seed) for seed in range(MAPS)]))
            mean = [round(float(np.mean([r[i] for r in rows])), 3) for i in range(3)]
            table.append(
                {
                    "hiker": case,
                    "way": way,
                    "found_60": mean[0],
                    "found_120": mean[1],
                    "found_240": mean[2],
                }
            )
            if rows[0][3]:
                table[-1]["bound_240"] = round(float(np.mean([r[3] for r in rows])), 3)
            print(table[-1])
    with open("results.json", "w") as file:
        json.dump(table, file, indent=2)
