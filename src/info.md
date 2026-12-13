# Information about the Project

Maps are imported into the project as images. The maps are grayscale images where white areas are open and black areas are obstacles. The maps are used to create a grid representation of the environment for pathfinding algorithms. Each pixel in the image corresponds to a cell in the grid, and the color of the pixel determines whether the cell is traversable or not. 

The robot takes up a point in the grid and has a sensor footprint that allows it to reveal the state of the surrounding cells. The sensor footprint is represented by a numpy array that defines the cells it can sense in the surrounding area.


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
