# Information about the Project

Maps are imported into the project as images. The maps are grayscale images where white areas are open and black areas are obstacles. The maps are used to create a grid representation of the environment for pathfinding algorithms. Each pixel in the image corresponds to a cell in the grid, and the color of the pixel determines whether the cell is traversable or not. 

The robot takes up a point in the grid and has a sensor footprint that allows it to reveal the state of the surrounding cells. The sensor footprint is represented by a numpy array that defines the cells it can sense in the surrounding area.

