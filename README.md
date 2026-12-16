# EECE-5550-final-project
Final Project for EECE 5550 Mobile Robotics

A robot with a limited battery explores unknown indoor maps using frontier-based exploration. Before every trip it checks that it still has enough energy to get back to a charging station. If it doesn't, it returns to the nearest station and recharges. Three frontier-selection strategies are compared: `nearest`, `lowest_energy` and `max_info_gain`.

See [src/info.md](src/info.md) for how the maps, sensor, battery model and strategies work.

## Setup

You need Python 3.11 or newer (developed on 3.14).

```bash
git clone https://github.com/emarkow1/EECE-5550-final-project.git
cd EECE-5550-final-project

python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Running the demos

The scripts live in `src/` and can be run from the repo root (`python src/<script>.py`) or from inside `src/`. They find the maps in `src/sample maps/` themselves. Paths passed to `--save` are relative to the folder you run from.

Without `--save`, each demo opens a matplotlib window. With `--save`, it writes a file and doesn't show anything.

### Frontier exploration (main demo)

```bash
python src/explore_demo.py                                   # nearest-frontier strategy on map 0
python src/explore_demo.py --strategy max_info_gain          # pick a strategy
python src/explore_demo.py --strategy all                    # all three strategies side by side
python src/explore_demo.py --strategy all --terrain patches  # add random rough terrain
python src/explore_demo.py --strategy all --save all.gif     # save the animation as a GIF
python src/explore_demo.py --strategy all --save all.png     # save a still figure of the final maps
```

With `--strategy all`, the demo also prints a table of distance, energy, recharges and percentage explored for each strategy.

| Option | Default | Meaning |
|---|---|---|
| `--map N` | `0` | Which map in `src/sample maps/` to use (0, 1 or 2, in sorted file-name order) |
| `--strategy` | `nearest` | `nearest`, `lowest_energy`, `max_info_gain`, or `all` |
| `--capacity` | 0.6 × (rows + cols) | Battery capacity in energy units |
| `--reserve` | `2.0` | Energy always kept back for the trip home |
| `--terrain` | `flat` | `flat` (every cell costs 1) or `patches` (seeded random patches that cost 2–5) |
| `--terrain-file` | none | Terrain cost from a grayscale image (black = 1, white = `--terrain-max`) or a `.npy` array. Overrides `--terrain`. Resized to the grid, so you can paint it over the full-size map |
| `--terrain-max` | `5.0` | Cost of a white pixel in `--terrain-file` |
| `--seed` | `0` | Seed for the terrain patches |
| `--radius` | `8` | Sensor radius in grid cells |
| `--scale` | `8` | How many times the map is shrunk (8 → one cell is 8 cm) |
| `--max-steps` | `500` | Maximum number of frontier trips |
| `--save FILE` | none | Save instead of showing (see above) |
| `--cells-per-frame`, `--fps`, `--dpi` | `2`, `15`, `60` | Trade GIF quality for file size and save time |

Saving the full comparison GIF takes several minutes. `--cells-per-frame 8` speeds it up.

### Battery demo

The robot moves randomly, without a frontier planner, so you can see the battery check and the recharge trips on their own.

```bash
python src/battery_demo.py
python src/battery_demo.py --map 1 --capacity 120 --steps 200 --seed 3
python src/battery_demo.py --save battery.gif
```

### Sensor demo

A figure showing how line-of-sight sensing leaves cells behind obstacles unknown.

```bash
python src/sensor_demo.py
python src/sensor_demo.py --radius 12 --save sensor_occlusion.png
```

### Charging stations

Stations are stored in `src/stations.json` as pixel coordinates on each map. To place or view them:

```bash
python src/stations.py pick "src/sample maps/<map>.png"   # left-click to add, right-click to undo, Enter to save
python src/stations.py show "src/sample maps/<map>.png"
```

`pick` replaces the stations already saved for that map.

## Producing all figures at once

`run_all.py` runs every demo with `--save`, several at a time, and doesn't open any windows. The output goes to `results/`, and each job writes a log to `results/logs/`.

```bash
python src/run_all.py                 # everything (the GIFs take a few minutes each)
python src/run_all.py --no-gif        # still PNGs only, which is much faster
python src/run_all.py --list          # show the jobs without running them
python src/run_all.py --only map1     # only jobs whose name contains "map1"
python src/run_all.py --jobs 2        # limit how many run at once
python src/run_all.py --out .         # write into the repo root, overwriting the figures there
```

## Reading-week assignment

`reading_week/` is a separate assignment: an implementation of the optimal speed controller from Smith, Schwager and Rus (ICRA 2011). See [reading_week/README.md](reading_week/README.md).

```bash
python reading_week/reading_week.py
```

## Repository layout

| Path | Contents |
|---|---|
| `src/explore_demo.py`, `battery_demo.py`, `sensor_demo.py` | Runnable demos |
| `src/run_all.py` | Generates every figure and animation |
| `src/robot.py` | Robot and frontier-exploration loop (`Robot.explore`) |
| `src/battery.py`, `costs.py` | Battery model and energy and path costs |
| `src/occupancy.py`, `sensor.py` | Belief grid and line-of-sight sensor |
| `src/stations.py`, `stations.json` | Charging stations |
| `src/sample maps/` | Floor plans from the HouseExpo dataset |
| `docs/` | Project brief, proposal and feedback |
