# Persistent Monitoring: Optimal Speed Control Along a Fixed Path

A Python implementation of the speed controllers from

> S. L. Smith, M. Schwager, and D. Rus, "Persistent Monitoring of Changing Environments Using a Robot with Limited Range Sensing," *IEEE ICRA*, 2011.

The paper is included in this folder. Equation, lemma and theorem numbers below refer to it.

## The problem

A robot drives around a closed path γ(θ), where θ ∈ [0, 1] is normalized arc length. It carries a circular sensor footprint of radius r. Each point of interest q has an *accumulation function* Z(q, t), for example uncertainty or dirt. Z grows at rate p(q) while q is outside the footprint and shrinks at rate c(q) − p(q) while q is inside it, never going below zero (eq. 1).

The path is fixed, so the only thing we control is the robot's speed v(θ) along it. The goals are:

1. **Stability.** Keep every Z(q, t) bounded. This holds if and only if each point is covered for more than a fraction p(q)/c(q) of every cycle (Lemma II.5).
2. **Optimality.** Among stable controllers, minimize the largest steady-state value of Z over all points (Theorem III.7).

The inverse speed is written as a sum of n rectangular basis functions, 1/v(θ) = Σ αⱼ βⱼ(θ) (eqs. 6–7), which makes both goals linear programs in α.

## Running it

Requires Python 3 with `numpy`, `scipy` and `matplotlib`.

```bash
python reading_week.py
```

This solves the LP for the example in `main()`, prints the optimal α and V, compares the LP's predicted peak for each point with a simulated one, and saves three plots:

| File | Shows |
|---|---|
| `<name>_robot_path.png` | The path, the points of interest, and the sensor footprint at one position |
| `<name>_speed_controller.png` | The optimal speed v(θ) |
| `<name>_accumulation_poi_0.png` | The simulated Z(q, t) for one point, with covered times shaded and the LP's predicted peak dashed |

`<name>` is the simulation's name (see below). The plots are saved to the simulation's `output_dir`, which defaults to the folder you run the script from.

## Using the simulation class

```python
path = Path(lemniscate)
robot = Robot(sensor_envelope=Envelope(radius=0.5))
pois = [PointOfInterest(position=(0.5, 0.5), production_function=1.0, consumption_function=4.0), ...]

sim = PersistentMonitoringSimulation(path, robot, pois, num_basis_functions=50, v_min=0.1, v_max=1.0)
alpha, V = sim.solve()        # Theorem III.7 LP
sim.run(num_cycles=10)        # simulate Z(q, t) for every point
sim.predicted_max(0), sim.simulated_max(0)
sim.plot_accumulation(0)
```

Each plot method takes `save=` and `show=`.

### Telling simulations apart

Pass `name=` (and optionally `output_dir=`) to label a simulation:

```python
sim = PersistentMonitoringSimulation(path, robot, pois, 50, 0.1, 1.0, name='r05_fine', output_dir='plots')
```

The name appears in every plot's window title, in its saved filename, and in a subtitle under the plot title together with the main parameters (n, m, r, speed limits, eps). If you leave `name` out, one is generated from the parameters plus a random suffix, such as `n50_m4_3fa2c1`. Simulations run at the same time, even in separate processes writing to the same folder, therefore never overwrite each other's plots.

## Code map

| Component | Paper |
|---|---|
| `Path`: re-parametrizes any closed curve by normalized arc length | γ(θ), Sec. II |
| `Envelope`, `Robot`, `PointOfInterest` | 𝓡 = (𝓑, v_min, v_max), q, p(q), c(q) |
| `AccumulationFunction`: Euler step of the field | eq. 1 |
| `basis_function`, `SpeedController` | eqs. 6–7 |
| `CoverageSet`: covered intervals F(q) = ∪[x_k, y_k], with endpoints refined by bisection | eq. 12 |
| `overlap`: ∫ βⱼ dθ over an interval, wrapping through θ = 1 | used for eqs. 8 and 19 |
| `StabilityCondition`: the K(qᵢ, βⱼ) matrix | eq. 8 |
| `StabilizingLP`: maximize the stability margin B | Theorem III.1, Remark III.2 |
| `SteadyStateUpperBound`: the X_{k,b}(qᵢ, βⱼ) rows | Lemma III.6, eq. 19 |
| `OptimizingLP`: minimize the steady-state peak V | Theorem III.7 |
| `PersistentMonitoringSimulation`: solve, simulate and plot | Sec. IV |

## Implementation notes

- **The strict inequality.** `linprog` can't enforce Kα > 0 exactly, so `OptimizingLP` enforces Kα ≥ `eps` (default `1e-3`). If the margin is much smaller, the field drains so slowly that it effectively never reaches the steady state the LP assumes.
- **X_{k,b} limits.** These follow Lemma III.6: the production integral runs from y_{k−b} to x_{k+1}, and b ranges over 0…ℓ−1. Eq. 19 as printed integrates only to y_k.
- **Coverage endpoints.** Each endpoint of F(q) is found by bisection. Snapping endpoints to a sample grid overstates coverage by up to one grid step per interval, which can be larger than the stability margin and can make the "optimal" controller slightly unstable.
- **Simulation time step.** `run()` defaults to 20,000 steps per cycle. Each time the robot enters or leaves a point's footprint, the step size adds an error of about c·dt, and this has to stay well below the stability margin.

## When the LP is infeasible

`OptimizingLP.solve()` raises `The problem is infeasible` when no controller in the chosen basis can cover every point for more than p/c of each cycle. Two things limit this:

- **The task itself.** Coverage time is shared. If points are covered on different parts of the path, giving more time to one takes it from the others. For example, four points that each need p/c = 0.25 have to split the cycle four ways.
- **The basis.** With n bins, each αⱼ sets the speed over a stretch of 1/n of the path. If a bin is much longer than a coverage interval, slowing down for a point also slows the robot over the uncovered parts of that bin, which wastes coverage time. More basis functions remove this limit.

To check which limit applies, rerun with a larger `num_basis_functions`. If the task stays infeasible, lower p/c, enlarge the footprint, or move the points.
