# Speaker Notes: Implementing Optimal Speed Control for Persistent Monitoring

Paper: Smith, Schwager & Rus, *Persistent Monitoring of Changing Environments Using a Robot with Limited Range Sensing*, ICRA 2011. Equation numbers refer to the paper. Code: `reading_week.py`.

Suggested order: two slides on the math, then each example as path → speed → accumulation, then the implementation lessons.

---

## Slide 1: The problem

- A robot drives laps of a fixed closed path γ(θ). θ ∈ [0, 1] is normalized arc length. The robot has a circular sensor footprint of radius r.
- Each point of interest q has a quantity Z(q, t), such as uncertainty or dirt. Z grows at rate p(q) while q is outside the footprint. It drains at rate c(q) − p(q) while q is inside, and never drops below zero (eq. 1).
- The path is fixed, so the only thing we choose is the **speed profile v(θ)**: where to slow down and where to rush.
- Two questions:
  1. **Stability:** does every Z stay bounded? This holds exactly when each point is covered for more than p/c of every lap (Lemma II.5).
  2. **Optimality:** among stable profiles, which one minimizes the worst steady-state peak of Z (Theorem III.7)?
- The key idea is to parameterize the *inverse* speed, not the speed. Time spent on a stretch of path is ∫ dθ/v. That is linear in 1/v, so both questions become linear programs.

## Slide 2: From the paper's math to code

Each mathematical object maps to one class:

| Paper | Code |
|---|---|
| γ(θ), normalized arc length | `Path`: samples the raw curve, builds cumulative arc length, and interpolates θ → t |
| Eq. 1, the accumulation ODE | `AccumulationFunction.update`: forward-Euler step with `max(0, …)` for the floor at zero |
| 1/v(θ) = Σ αⱼ βⱼ(θ), rectangular βⱼ (eqs. 6–7) | `basis_function`, `SpeedController` |
| Coverage set F(q) = ∪ [xₖ, yₖ] (eq. 12) | `CoverageSet`: sample θ, then bisect each endpoint |
| ∫ βⱼ dθ over an interval | `overlap()`: vectorized over all n bins, wraps through θ = 1 |
| K(qᵢ, βⱼ) = ∫_F βⱼ − (p/c) ∫₀¹ βⱼ (eq. 8) | `StabilityCondition.K_matrix`, an m × n matrix |
| X_{k,b}(q, βⱼ) peak bounds (Lemma III.6, eq. 19) | `SteadyStateUpperBound.compute_X_rows` |
| min V s.t. Xα ≤ V, Kα > 0, 1/v_max ≤ α ≤ 1/v_min | `OptimizingLP`, solved with `scipy.optimize.linprog` (HiGHS) |

Talking points:

- **Why rectangular bins help:** with βⱼ equal to 1 on [(j−1)/n, j/n), every integral the LP needs is the length of an interval's overlap with each bin. `overlap()` computes all n of them in one numpy expression: clip(min(hi, right edge) − max(lo, left edge), 0). An interval that wraps past θ = 1 is split into two pieces first.
- **Decision vector:** [α₁ … αₙ, V], with n + 1 variables. Bounds on α come straight from the speed limits: α ∈ [1/v_max, 1/v_min] = [1, 10].
- **linprog only accepts ≤ constraints**, so each constraint is rearranged:
  - Peak bound: `[X_row, −1] · [α, V] ≤ 0`.
  - Stability: `[−K_row, 0] · [α, V] ≤ −eps`. The paper's strict inequality Kα > 0 becomes Kα ≥ eps, with eps = 10⁻³.
- **The X_{k,b} rows:** for each coverage interval k and look-back b, X is the Z that builds up from the end of interval k−b until the start of interval k+1, minus what drained during the b intervals in between. The steady-state peak of q is the largest of these. Each row is one LP constraint, so a point with ℓ coverage intervals adds ℓ² rows.
- **The same rows serve as a predictor:** `predicted_max(i)` is just `max(row @ α)`, and we check it against the simulation.

---

## Example 1: four points on a figure-eight (n = 150 bins, r = 0.5)

### Slide 3: Robot path (`n150_m4_c273cc_robot_path.png`)

- This is the figure-eight from the paper's examples. The robot is drawn at θ = 0.25, at the bottom of the lower lobe, with its 0.5-radius footprint.
- There are four points of interest. Each has p/c = 0.25, so each must be covered for **more than a quarter of every lap**.
- The point at the origin sits on the crossing, so it gets covered on both passes through the center. The other three each sit inside the bend of a lobe and are seen on two separate passes.
- Every point has ℓ = 2 coverage intervals. That gives 4 X rows per point, 16 in total, plus 4 stability rows: an LP with 20 inequality constraints and 151 variables.
- This task is tight: four points that each need 25% of the lap's time come close to using the whole lap. The solution reflects that: all four stability constraints are active at the eps margin (Kα = 0.001 for every point).

### Slide 4: Speed controller (`n150_m4_c273cc_speed_controller.png`)

- The optimal profile is almost **bang-bang**. Of 150 bins, 129 run at v_max, 17 run at v_min, and only 4 take an intermediate value. That is what an LP solution looks like: the optimum sits at a vertex, so most variables are pushed to their bounds. Only a few, at most one per active constraint, can take a value in between.
- The slow regions line up with the coverage intervals that `CoverageSet` computes:
  - θ ≈ 0.95–0.05 and 0.45–0.55: the center point
  - 0.16–0.21: (−0.5, −0.5)
  - 0.29–0.34: (0.5, −0.5)
  - 0.79–0.84: (0.5, 0.5)
- The robot crawls while a point is in view and races between points. Lap time is T = Σαⱼ / n ≈ 2.21. A full-speed lap would take 1.0.
- The intermediate steps at the edges of each slow region are bins that only partly overlap a coverage interval. More bins give sharper edges and waste less time.
- Units: v is measured in normalized arc length per unit time, so v = 1 means one lap per unit time.

### Slide 5: Accumulation at (0.5, 0.5) (`n150_m4_c273cc_accumulation_poi_0.png`)

- This is the simulated Z(q, t) over 10 laps, starting from Z = 0. Green shading marks when the point is inside the footprint. Gray lines mark lap boundaries.
- The sawtooth climbs at slope p = 1 while unobserved. Inside the footprint it falls at slope −(c − p) = −3. Each lap has two coverage visits: a long drain, a short gap where Z briefly rises (the small kink near 0.45), then a second visit that drains it to zero.
- **The red dashed line is the LP's prediction, not a fitted line.** The LP predicts a peak of 1.621 for this point. The simulation reaches 1.620. That agreement is the main check that the X_{k,b} rows are implemented correctly.
- All four points match to within 0.002:

  | Point | LP prediction | Simulated (last lap) |
  |---|---|---|
  | (0.5, 0.5) | 1.6206 | 1.6200 |
  | (−0.5, −0.5) | **2.4309** | 2.4295 |
  | (0, 0) | 1.4942 | 1.4927 |
  | (0.5, −0.5) | 1.6206 | 1.6201 |

- The point that sets the overall optimum V = 2.43 is (−0.5, −0.5), not the one plotted. The LP minimizes the *worst* point. The two points at 1.62 match each other because they mirror each other on the figure-eight.

---

## Example 2: a denser path with a large sensor (n = 200 bins, r = 2.5)

### Slide 6: Robot path (`n200_m4_4bd95b_robot_path.png`)

- The same lemniscate code, re-parameterized with partial(): centered at (5, 5), scaled by 2.5, with x oscillating four times per vertical sweep. The `Path` class handles any closed curve, because it computes arc length numerically rather than assuming a closed form.
- The footprint is large (r = 2.5) relative to the path, shown here at θ = 0.667. Points get covered on many different passes.
- The number of coverage intervals now varies from point to point: ℓ = 3 for (3, 4), ℓ = 4 for (7, 5), and ℓ = 2 for the two points on the edges. The ℓ² row count gives 9 + 4 + 16 + 4 = 33 peak constraints plus 4 stability constraints.
- The points at (2, 7) and (9, 7) lie outside the path's horizontal extent, so they are only seen from a few short stretches. Those are the hard points.

### Slide 7: Speed controller (`n200_m4_4bd95b_speed_controller.png`)

- The profile is again nearly bang-bang: 187 bins at v_max, 10 at v_min, 3 in between. Lap time T ≈ 1.48.
- **The robot never slows down in the first 59% of the lap**, even though points are covered there. The reason is the LP's min-max objective. The points covered in that stretch, (3, 4) and (7, 5), have slack: their stability margins are 0.023 and 0.36, well above eps. Their peaks (1.29 and 0.37) are below the binding V. The LP gains nothing by spending time on them.
- All the slowdowns (θ ≈ 0.59, 0.68–0.71, 0.84–0.86, 0.94–0.95) fall in coverage intervals of the two binding points, (2, 7) and (9, 7). Both end up with peak V = 1.453 and stability margins at eps.
- Takeaway: the controller spends time only where it improves the worst case. Any extra time on an easy point lengthens the lap, and a longer lap raises the peaks of the binding points.

### Slide 8: Accumulation at (3, 4) (`n200_m4_4bd95b_accumulation_poi_0.png`)

- This plot shows why the X_{k,b} formula sums over b previous intervals.
- This point gets three coverage visits per lap, and **the first two don't drain it to zero**. Z drops to about 0.65, rises again, drops to about 0.22, rises, and only the third visit empties it.
- When a visit doesn't reach zero, the next peak depends on what was left over from earlier visits. X_{k,0} looks only at the gap after interval k. X_{k,1} and X_{k,2} reach back across one or two earlier visits. The true peak is the largest of these, so all ℓ² combinations have to be LP constraints.
- The first lap shows a transient: the robot starts inside the footprint, so Z stays at zero. From the second lap on, the sawtooth is periodic and peaks exactly at the predicted 1.290. The simulation gives 1.289.

  | Point | LP prediction | Simulated (last lap) |
  |---|---|---|
  | (3, 4) | 1.2897 | 1.2891 |
  | (2, 7) | **1.4529** | 1.4527 |
  | (7, 5) | 0.3653 | 0.3651 |
  | (9, 7) | **1.4529** | 1.4534 |

- (9, 7) overshoots the prediction by 0.0005. That comes from the Euler time step in the simulation, not from the LP (see slide 9).

---

## Slide 9: What took the most work to implement correctly

These are the places where a direct transcription of the paper's equations didn't work:

1. **Coverage endpoints need bisection.** Snapping xₖ, yₖ to a 1000-point θ grid overstates coverage by up to one grid step per interval. That error can be larger than the stability margin, and an "optimal" controller can then turn out to be slightly unstable. `CoverageSet.find_boundary` bisects each endpoint to a tolerance of 10⁻¹⁰.
2. **Strict inequality versus eps.** The LP solver can't enforce Kα > 0, only Kα ≥ eps. If eps is too small, Z drains so slowly that it effectively never reaches the steady state the LP assumes. In both examples the binding points sit exactly at eps.
3. **Limits of the X_{k,b} integral.** Lemma III.6 integrates production from y_{k−b} to x_{k+1}, with b = 0 … ℓ−1. Eq. 19 as printed stops at y_k. The code follows the lemma, and the match between prediction and simulation supports that choice.
4. **Wrap-around at θ = 0/1.** A coverage interval can cross the start of the loop, such as (0.947, 0.053) for the center point in Example 1. `merge_intervals` joins the two halves into one interval, and `overlap()` handles a > b by splitting it into [a, 1] and [0, b]. Without this, the center point would appear to have three coverage intervals.
5. **Simulation step size.** Each time a point enters or leaves the footprint, Euler stepping adds an error of about c·dt. The simulation uses 20,000 steps per lap so this stays below the eps margin. It is the source of the small overshoot seen at (9, 7).

## Slide 10: Wrap-up

- The paper's two theorems turn into code directly: build K and X from interval overlaps, stack them into one `linprog` call, and read off α.
- The LP's predicted peaks match the simulation to within 0.002 at all eight points across two quite different setups. That validates the math and the implementation together.
- Choosing 1/v as the decision variable is what makes this a linear program. The cost is a nearly bang-bang profile, which a real robot couldn't follow exactly; smoothing it would be future work.
- If the LP reports infeasible, there are two possible causes. Either the task really is infeasible (the coverage time can't be split that way), or the basis is too coarse. Rerunning with more bins tells you which.
