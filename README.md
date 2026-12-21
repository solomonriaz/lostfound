# lostfound

[![tests](https://github.com/solomonriaz/lostfound/actions/workflows/tests.yml/badge.svg)](https://github.com/solomonriaz/lostfound/actions/workflows/tests.yml)

Plans a search for a missing hiker. The map says how likely the hiker is to be in each place, and every look that finds nobody changes the map. On 20 made-up maps, planning ahead found the hiker in 40% of the cases after 120 steps. Always walking to the best place found 31%, and the expanding square from the rescue handbooks 27%.

```python
from lostfound import ahead, follow, square, wilderness

area, start = wilderness(size=24, seed=1)
for plan in (square, ahead):
    found, _ = follow(area, plan(area, start, 120))
    print(plan.__name__, round(found[-1], 2))
# square 0.27
# ahead 0.46
```

## Inspired by Anduril

Anduril wrote about [civilian uses of Lattice](https://blog.anduril.com/andurils-lattice-a-trusted-dual-use-commercial-and-military-platform-for-public-safety-770b83c082e9), and one of them is search and rescue. The article describes how teams start at the last known point and get areas to search. That is a beautiful math problem with a good purpose, so I tried to solve a small version of it.

This is an independent project. It is not affiliated with Anduril and uses nothing of theirs.

## How it works

- **Learning from nothing.** In a forest you can walk past someone, so a look there says less than a look at a meadow. `follow` keeps the map up to date with Bayes' rule. The hiker may also be walking, and then the map spreads out a little with every step.
- **Planning.** `Planner` finds the best route over the next 8 steps, and it is the best one for sure. It goes through the possible routes and drops a branch as soon as a bound says that it cannot win. The bound is from Lau, Huang and Dissanayake (2008).
- **Going on.** `ahead` walks 4 of the 8 steps and plans again with the new map.

The tests compare the planner with a search through all routes on small maps, and check that the bound is never too low.

## Results

From `results.json`, written by `python benchmark.py`. 20 maps of 24 by 24 cells, half of them forest. The searcher moves one cell per step. The number is the chance that the hiker has been found by then.

| Hiker | Way to search | 60 steps | 120 steps | 240 steps |
|---|---|---|---|---|
| rests | lanes over the whole map | 3% | 5% | 18% |
| | expanding square | 13% | 27% | 43% |
| | always to the best place | 21% | 31% | 44% |
| | planned ahead | **28%** | **40%** | **55%** |
| walks | expanding square | 11% | 19% | 28% |
| | always to the best place | 16% | 24% | 35% |
| | planned ahead | **19%** | **29%** | **41%** |
| rests, map half wrong | expanding square | 10% | 19% | 33% |
| | always to the best place | 13% | 21% | 31% |
| | planned ahead | **17%** | **25%** | **37%** |

For a resting hiker there is also a limit. Someone who could be anywhere at once, with the same 240 looks, would find the hiker in 59% of the cases. The planned route gets to 55%.

I repeated this on 20 other maps and with other settings. The order stayed the same. Planning only 4 steps ahead was almost as good as 8 (54% against 56% after 240 steps), so most of the gain comes from thinking ahead at all.

## Where it is weak

The planner believes its map. In the last case, the hiker is really somewhere random half of the time, and the lead gets smaller. The expanding square needs no map at all, which is why it is in the handbooks.

## Run it

```
git clone https://github.com/solomonriaz/lostfound
cd lostfound
pip install -e ".[dev]"
pytest
python benchmark.py
```

## Limitations

- One searcher. Several would have to share the area.
- The maps are made up. Real ones come from records of where lost people were found.
- This is a study of the math. Please do not plan a real rescue with it.

## License

MIT, for the code in this repository.
