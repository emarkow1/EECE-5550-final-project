# Information about the Project

Maps are imported into the project as images. The maps are grayscale images where white areas are open and black areas are obstacles. The maps are used to create a grid representation of the environment for pathfinding algorithms. Each pixel in the image corresponds to a cell in the grid, and the color of the pixel determines whether the cell is traversable or not. 

## Sample maps

The images in `sample maps/` are floor plans from the **HouseExpo** dataset (https://github.com/TeaganLi/HouseExpo, MIT license), which has 35,126 2D indoor layouts built from the SUNCG dataset. Each file is named after its HouseExpo house ID, so `<id>.png` is the render of `HouseExpo/json/<id>.json`. All three maps were checked against the dataset's `json.tar.gz`; each has 8 rooms.

| File | Size (px) | Footprint (m) |
|---|---|---|
| `00a2a04afad84b16ff330f9038a3d126.png` | 1123 x 1160 | 10.7 x 11.1 |
| `0a2a5a0a42a6684ab190757cd4a48579.png` | 667 x 1252 | 6.2 x 12.0 |
| `0a2f9f9b603e3960459f332c5635051e.png` | 3740 x 1507 | 36.9 x 14.6 |

Every image is the house's bounding box at 100 px per meter plus a 25 px border on each side, which is HouseExpo's default rendering. So **1 pixel = 1 cm**, and after the 8x `downsample` one grid cell is 8 cm. More maps can be taken from the dataset's PNG collection (linked in its README) and dropped into the folder.

Cite it as: T. Li, D. Ho, C. Li, D. Zhu, C. Wang, M. Q.-H. Meng, "HouseExpo: A Large-scale 2D Indoor Layout Dataset for Learning-based Algorithms on Mobile Robots," IROS 2020 (arXiv:1903.09845).

## Robot and sensor

The robot takes up a point in the grid and has a sensor footprint that allows it to reveal the state of the surrounding cells. The sensor footprint is represented by a numpy array that defines the cells it can sense in the surrounding area.


`sensor_demo.py` draws a figure of how sensing works: every ray stops at the first occupied cell, so cells behind an obstacle stay unknown even when they are in range (`python sensor_demo.py --save sensor_occlusion.png`).


## Charging stations

Charging stations are fixed set points on each map, stored in `stations.json` as `[row, col]` pixel coordinates in the original map image, keyed by the map's file name. The robot starts docked at the first station (`S0`). A station placed on a wall is moved to the nearest free cell, with a warning. If a map has no saved stations, two random ones are used and a hint is printed.

- Place stations by clicking: `python stations.py pick "sample maps/<map>.png"` (left-click to add, right-click to undo, Enter to save). This replaces that map's saved stations.
- View the saved stations: `python stations.py show "sample maps/<map>.png"`
- Or edit `stations.json` by hand.

## Battery

`battery.py` holds the battery model and the energy planning. Moving between neighbouring cells costs `length * (cost[u] + cost[v]) / 2`, where length is 1 for side moves and sqrt(2) for diagonal moves, and `cost` is an optional terrain-cost array (all ones means energy = distance). `dist_to_stations` runs Dijkstra from every station over the robot's known-free cells, giving the energy needed to get home from any cell.

`battery_demo.py` animates it. Before each move, the robot checks that it will still have enough energy to reach a station (plus a small reserve) after the move. If no move passes that check, it drives to the nearest station and recharges to 100%. The robot only ever plans through cells it has already seen to be free, and the trip home can only get cheaper as it learns more of the map, so it never gets stranded.

- `python battery_demo.py` opens the animation (`--map 1`, `--capacity 120`, `--steps 200`, `--seed 3` to vary it).
- `python battery_demo.py --save battery.gif` saves a GIF for slides.

Maps are shrunk 8x for this (`downsample` in `main.py`); walls are at least 10 px thick and doorways about 90 px wide, so the layout survives. Exploration moves are still random (`choose_move`); a frontier planner replaces that function.

## Frontier exploration

`Robot.explore` (in `robot.py`) runs the full loop from the proposal: find frontiers, pick one with a strategy, check the battery covers the trip plus the way home, otherwise return to the nearest station and recharge, then drive there. Strategies are `nearest`, `lowest_energy` (uses the terrain cost) and `max_info_gain` (picks the frontier whose scan would reveal the most).

`explore_demo.py` shows it:

- `python explore_demo.py --strategy max_info_gain` animates one strategy: true map, the robot's map with each frontier in its own color and the current target marked, and the battery.
- `python explore_demo.py --strategy all` animates all three side by side on a shared clock (same driving or charging per frame), with explored % against energy used plotted underneath, and prints a table of distance, energy, recharges and how much was explored. `--save all.gif` saves that animation; `--save all.png` saves a still figure of the final maps instead.
- `--terrain patches` adds seeded random patches of rough terrain (cost 2-5), which is where `lowest_energy` and `nearest` start to differ. `--capacity`, `--reserve`, `--map`, `--seed` vary the run; `--save file.gif` saves the animation; `--dpi`, `--fps` and `--cells-per-frame` trade quality for file size and save time (the full comparison GIF takes about 5 minutes at `--cells-per-frame 8`).
