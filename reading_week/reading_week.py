## Example code for the reading week asignment
# Implements a speed controller for a mobile robot exploring a 2D environment along a fixed path.
# The robot has a sensor envelope that can sense the environment around it.
# There are points of interest spread throughout the environment that the robot must explore.
# The environment has an accumulation function which increases when a poi is not sensed and decreases to zero when a point is within the sensor envelope.

import numpy as np
import matplotlib.pyplot as plt
from functools import partial
from scipy.optimize import linprog

# First, try to recreate one of the example plots from the paper.

# the path θ is a function of time and has range [0, 1]
# Since the path must be closed, we can define it as a function of time that is periodic with period T.
# 
def lemniscate(t, cx=0.0, cy=0.0, a=1.0, b=1.0):
    '''Raw figure-eight curve, t in [0, 2π]. Not arc-length parameterized.'''
    return (cx - a * np.sin(2*t), cy - b * np.sin(t))

class Path():
    '''The paper defines the path as a closed curve γ: [0, 1] → ℝ², θ ↦ γ(θ) = (x(θ), y(θ)) with γ(0) = γ(1).
    θ is the normalized arc-length parameter.'''

    def __init__(self, raw_curve, t_max = 2*np.pi, num_samples=1000):
        self.raw_curve = raw_curve
        t = np.linspace(0, t_max, num_samples)
        points = np.column_stack(raw_curve(t))
        seg = np.linalg.norm(np.diff(points, axis=0), axis=1) # (num_samples, 2)
        s = np.concatenate(([0.0], np.cumsum(seg)))
        self.path_length = s[-1]
        self._theta_samples = s / self.path_length # θ(t), 0 → 1
        self._t_samples = t

    def theta_to_t(self, theta):
        '''Convert normalized arc-length parameter θ to time t.'''
        return np.interp(np.mod(theta, 1.0), self._theta_samples, self._t_samples)

    def get_position(self, theta):
        '''γ(θ). Works for a scalar θ or an array of θ values.'''
        return np.column_stack(self.raw_curve(self.theta_to_t(theta))).squeeze()

def path_function(cx, cy, a, b, t):
    '''Define the path of the robot as a function of time.'''
    # Example from the paper: lemniscate of Gerono
    return (cx - a * np.sin(2*t), cy - b * np.sin(t))

class Envelope():
    '''The sensor envelope of the robot is defined as a function of the position of the robot on the path. 
    The sensor envelope is a circle with radius r centered at the position of the robot.'''

    def __init__(self, radius):
        self.radius = radius

    def contains(self, point, robot_position):
        '''Check if a point is within the sensor envelope of the robot.'''
        return np.linalg.norm(np.array(point) - np.array(robot_position)) <= self.radius

class PointOfInterest():
    '''A point of interest is defined by its position and its production function.'''

    def __init__(self, position: tuple, production_function: float, consumption_function: float):
        assert consumption_function > production_function > 0, "Consumption function must be greater than production function and both must be positive."
        self.position = position
        self.production_function = production_function
        self.consumption_function = consumption_function

class Robot():
    '''From the paper: 
    A robot is described my the triple 𝓡 = (𝓑, v_min, v_max)
    where 𝓑 is the sensor envelope, v_min is the minimum speed, and v_max is the maximum speed.)
    
    For the implementation, it also makes sense to include the state variables of the robot:
    - position: (x, y) coordinates of the robot in the environment
    - speed: current speed of the robot'''

    def __init__(self, sensor_envelope: Envelope, position=(0, 0), speed=0):
        self.sensor_envelope = sensor_envelope
        self.theta = 0.0  # normalized arc-length parameter, θ ∈ [0, 1]
        self.position = position
        self.speed = speed

    def update_position(self, v, path, dt):
        '''Update the position of the robot based on its speed and the path it is following.'''
        theta = (self.theta + v * dt) % 1.0
        self.position = path.get_position(theta)
        self.theta = theta
        return theta, self.position

class AccumulationFunction():
    '''
    The accumulation function is defined with the differential equation:
    Ż(q, t) = {
        p(q)            if q is not in 𝓑(θ(t))
        p(q) - c(q)     if q is in 𝓑(θ(t)) and Z(q, t) > 0
        0               if q is in 𝓑(θ(t)) and Z(q, t) = 0
        }
    Where: 
        p(q) is the accumulation rate
        c(q) is the consumption rate
        𝓑(θ(t)) is the sensor envelope of the robot at time t
        θ(t) is the position of the robot on the path at time t'''

    def __init__(self, initial_value=0, Q=None):
        self.POIs = Q
        self.values = [initial_value for _ in range(len(Q))]


    def update(self, robot: Robot, dt):
        '''Update the accumulation function based on the position of the robot and the set of points of interest Q.'''
        for i, poi in enumerate(self.POIs):
            if robot.sensor_envelope.contains(poi.position, robot.position):
                self.values[i] = max(0, self.values[i] + (poi.production_function - poi.consumption_function) * dt)
            else:
                self.values[i] += poi.production_function * dt

def basis_function(j, n, theta):
    '''The basis functions used in the paper are rectangular functions:
    for a set of n basis functions, the jth basis function is defined as: 
    β_j(θ) = {
        1   if θ ∈ [(j-1)/n, j/n)
        0   otherwise
    }'''
    theta = theta % 1.0  # ensure theta is in [0, 1]
    if j < 1 or j > n:
        raise ValueError("j must be in the range [1, n]")
    if (j-1)/n <= theta < j/n:
        return 1.0
    else:
        return 0.0

# The paper defines an inverse speed controller that uses a linear combination of basis functions to define the speed of the robot as a function of its position on the path.
# That formulation is given by:
# v^-1(θ) = 1/v(θ) = Σ_{j=1}^{n} α_j β_j(θ)
# Our goal will eventually be to find the optimal coefficients α_j that minimize the cost function defined in the paper.

class SpeedController():
    '''The speed controller is defined by a set of basis functions and a set of coefficients.'''

    def __init__(self, basis_functions, coefficients, v_min, v_max):
        self.basis_functions = basis_functions
        self.coefficients = coefficients
        self.v_min = v_min
        self.v_max = v_max

    def get_speed(self, theta):
        '''Get the speed of the robot at position θ on the path.'''
        v_inv = sum(alpha * beta(theta) for alpha, beta in zip(self.coefficients, self.basis_functions))
        assert v_inv != 0, "Inverse speed is zero, cannot compute speed."
        return 1 / v_inv 

class CoverageSet():
    '''The coverage set extracts the intervals of θ where the robot's sensor envelope covers some point q.'''
    def __init__(self, path: Path, robot: Robot, poi: PointOfInterest, num_samples=1000):
        self.path = path
        self.robot = robot
        self.poi = poi
        self.num_samples = num_samples
        self.coverage_intervals = self.compute_coverage_intervals()
        assert len(self.coverage_intervals) > 0, f"No coverage intervals found. The robot's sensor envelope does not cover the point {self.poi.position}."
        self.merged_intervals = self.merge_intervals()

    def compute_coverage_intervals(self):
        '''Compute the intervals of θ where the robot's sensor envelope covers the point of interest.'''
        theta_samples = np.linspace(0, 1, self.num_samples)
        coverage = [self.robot.sensor_envelope.contains(self.poi.position, self.path.get_position(theta)) for theta in theta_samples]
        intervals = []
        start = None
        for i, covered in enumerate(coverage):
            if covered and start is None:
                start = theta_samples[i]
            elif not covered and start is not None:
                intervals.append((start, theta_samples[i]))
                start = None
        if start is not None:
            intervals.append((start, 1.0))
        return intervals

    def merge_intervals(self):
        '''Join the interval ending at θ=1 with the one starting at θ=0 (they are one interval on the loop).'''
        iv = list(self.coverage_intervals)
        if len(iv) > 1 and iv[0][0] == 0.0 and iv[-1][1] == 1.0:
            iv[0] = (iv[-1][0], iv[0][1])   # wrapped interval, a > b
            iv.pop()
        return iv

# The stability condition for the inverse speed controller is given by:
# Σ_{j=1}^{n} α_j ∫_{F(q_i)} β_j(θ) dθ > p(q_i)/c(q_i) Σ_{j=1}^{n} α_j ∫_{0}^{1} β_j(θ) dθ for all q_i ∈ Q
# This then becomes:
# Σ_{j=1}^{n} α_j K(q_i, β_j) > 0
# where:
# K(q_i, β_j) = ∫_{F(q_i)} β_j(θ) dθ - p(q_i)/c(q_i)∫_{0}^{1} β_j(θ) dθ

def overlap(a, b, n):
    '''∫_a^b β_j dθ for all j, going forward around the loop (a > b wraps through θ=1).'''
    e = np.arange(n + 1) / n
    pieces = [(a, b)] if a <= b else [(a, 1.0), (0.0, b)]
    return sum(np.clip(np.minimum(hi, e[1:]) - np.maximum(lo, e[:-1]), 0, None) for lo, hi in pieces)

class StabilityCondition():
    '''The stability condition for the inverse speed controller is defined by a set of inequalities that must be satisfied for all points of interest.'''

    def __init__(self, path: Path, robot: Robot, pois: list, basis_functions: list):
        self.path = path
        self.robot = robot
        self.pois = pois
        self.basis_functions = basis_functions
        self.K_matrix = self.compute_K_matrix()

    def compute_K_matrix(self):
        n = len(self.basis_functions)
        edges = np.arange(n + 1) / n
        K = np.zeros((len(self.pois), n))
        for i, poi in enumerate(self.pois):
            for a, b in CoverageSet(self.path, self.robot, poi).coverage_intervals:

                # length of [a, b] that falls inside bin [edges[j], edges[j+1])
                K[i] += overlap(a, b, n)

            K[i] -= (poi.production_function / poi.consumption_function) / n

        return K

# A linear program cannot handle strict > 0 so we use Remark III.2 to convert the optimization to:
# maximize B subject to the constraints:
# Σ_{j=1}^{n} α_j K(q_i, β_j) ≥ B for all q_i ∈ Q
# 1/v_max_j ≤ α_j ≤ 1/v_min_j for all j = 1, ..., n

# since linprog only handles ≤ constraints

class StabilizingLP():
    '''The stabilizing linear program is defined by the stability condition and the bounds on the coefficients of the inverse speed controller.'''
    def __init__(self, stability_condition: StabilityCondition, v_min, v_max):
        self.stability_condition = stability_condition
        self.v_min = v_min
        self.v_max = v_max
        self.num_basis_functions = len(stability_condition.basis_functions)
        self.num_pois = len(stability_condition.pois)
        self.K_matrix = stability_condition.K_matrix
        self.A_ub, self.b_ub, self.bounds = self.construct_lp_constraints()

    def construct_lp_constraints(self):
        '''Construct the constraints for the linear program.'''
        # We want to maximize B subject to the constraints:
        # Σ_{j=1}^{n} α_j K(q_i, β_j) ≥ B for all q_i ∈ Q
        # 1/v_max_j ≤ α_j ≤ 1/v_min_j for all j = 1, ..., n

        # Since linprog only handles ≤ constraints, we can rewrite the first constraint as:
        # −Σ αⱼ K(qᵢ,βⱼ) + B ≤ 0 for all q_i ∈ Q

        A_ub = np.hstack([-self.K_matrix, np.ones((self.num_pois, 1))])
        b_ub = np.zeros(self.num_pois)

        bounds = [(1/self.v_max, 1/self.v_min) for _ in range(self.num_basis_functions)] + [(None, None)]

        return A_ub, b_ub, bounds

    def solve(self):
        '''Solve the linear program to find the optimal coefficients of the inverse speed controller.'''
        c = np.zeros(self.num_basis_functions + 1)
        c[-1] = -1  # maximize B
        res = linprog(c, A_ub=self.A_ub, b_ub=self.b_ub, bounds=self.bounds, method='highs')
        if res.success:
            if res.x[-1] <= 0:
                raise ValueError("Linear program did not find a stabilizing solution: B <= 0")
            return res.x[:-1], res.x[-1]  # return α and B
        else:
            raise ValueError("Linear program did not converge: " + res.message)

# For an optimal controller, we want to minimize the maximum value of the accumulation field over the region of interest Q.
# Our goal is therefore to minimize the cost function:
# 𝓗(v) = max_{q ∈ Q} (lim sup _{t→∞} Z(q, t))
# Over all possible speed controllers v
# The maximum steady state value for a given point of interest q is given by:
# 𝓗(q, v) = (lim sup _{t→∞} Z(q, t))
# They go through some intermediate steps to show  that for any finite time T, the accumulation function is bounded by 𝓗(v)
# Essentially, since the robot is moving along a closed path, it will eventually return to any point of interest q and the accumulation function will be bounded by the maximum value of the accumulation function over a finite time interval.

# 𝓗(q, v) = max_{k ∈ {1, ..., l}}_{b ∈ {1, ..., l-1}} X_{k,b}(q)
# where:
# X_{k,b} = p(q)∫_{y_{k-b}}^{x_{k+1}} dθ/v(θ) - c(q)Σ_{w=0}^{b-1} ∫_{x_{k-w}}^{y_{k-w}} dθ/v(θ)
class SteadyStateUpperBound():
    '''Rows X_{k,b}(q, β_j) of the Theorem III.7 LP for one point q.
    Each row is a length-n vector; X_{k,b}(q) for a given controller is row @ alpha.'''
    def __init__(self, path: Path, robot: Robot, poi: PointOfInterest, n: int):
        self.coverage_set = CoverageSet(path, robot, poi)
        self.X_rows = self.compute_X_rows(poi.production_function, poi.consumption_function, n)

    def compute_X_rows(self, p, c, n):
        intervals = self.coverage_set.merged_intervals
        l = len(intervals)
        rows = []
        for k in range(l):
            x_next = intervals[(k + 1) % l][0]                 # x_{k+1}
            for b in range(l):                                  # b = 0 … l-1
                y_start = intervals[(k - b) % l][1]             # y_{k-b}
                row = p * overlap(y_start, x_next, n)           # p ∫_{y_{k-b}}^{x_{k+1}} β_j
                for w in range(b):
                    xw, yw = intervals[(k - w) % l]
                    row -= c * overlap(xw, yw, n)               # c ∫_{x_{k-w}}^{y_{k-w}} β_j
                rows.append(row)
        return rows

# Minimizing the steady state field with a speed controller v results in the following linear program:
# minimize V subject to :
# Σ_{j=1}^{n} α_j X_{k,b}(q_i,β_j) ≤ V for all q_i ∈ Q, k = 1, ..., l(q_i), b = 0, ..., l_i-1
# Σ_{j=1}^{n} α_j K(q_i, β_j) > 0 
# 1/v_max_j ≤ α_j ≤ 1/v_min_j for all j = 1, ..., n

class OptimizingLP():
    '''The steady state linear program for minimizing the steady state field with a speed controller.'''
    def __init__(self, path: Path, robot: Robot, pois: list, basis_functions: list, v_min, v_max, eps=1e-6):
        self.path = path
        self.robot = robot
        self.pois = pois
        self.basis_functions = basis_functions
        self.v_min = v_min
        self.v_max = v_max
        self.num_basis_functions = len(basis_functions)
        self.num_pois = len(pois)
        self.K_matrix = StabilityCondition(path, robot, pois, basis_functions).K_matrix
        self.eps = eps
        self.X_matrices = self.X_matrices = [SteadyStateUpperBound(path, robot, poi, self.num_basis_functions).X_rows for poi in pois]
        self.A_ub, self.b_ub, self.bounds = self.construct_lp_constraints()

    def construct_lp_constraints(self):
        '''Construct the constraints for the linear program.'''
        # We want to minimize V subject to the constraints:
        # Σ_{j=1}^{n} α_j X_{k,b}(q_i,β_j) ≤ V for all q_i ∈ Q, k = 1, ..., l(q_i), b = 0, ..., l(q_i)-1
        # Σ_{j=1}^{n} α_j K(q_i, β_j) > 0 
        # 1/v_max_j ≤ α_j ≤ 1/v_min_j for all j = 1, ..., n

        # Since linprog only handles ≤ constraints, we can rewrite the first constraint as:
        # Σ αⱼ X_{k,b}(qᵢ,βⱼ) - V ≤ 0 for all q_i ∈ Q

        A_ub = []
        b_ub = []
        for i in range(self.num_pois):
            for X_k_b in self.X_matrices[i]:
                A_ub.append(np.hstack([X_k_b, -1]))  # -V
                b_ub.append(-self.eps)

        A_ub = np.array(A_ub)
        b_ub = np.array(b_ub)

        bounds = [(1/self.v_max, 1/self.v_min) for _ in range(self.num_basis_functions)] + [(None, None)]

        return A_ub, b_ub, bounds

    def solve(self):
        '''Solve the linear program to find the optimal coefficients of the inverse speed controller.'''
        c = np.zeros(self.num_basis_functions + 1)
        c[-1] = 1  # minimize V
        res = linprog(c, A_ub=self.A_ub, b_ub=self.b_ub, bounds=self.bounds, method='highs')
        if res.success:
            alpha = res.x[:-1]
            V = res.x[-1]
            if self.K_matrix @ alpha <= 0:
                raise ValueError("Linear program did not find a stabilizing solution: K @ α <= 0")
            return alpha, V  # return α and V
        else:
            raise ValueError("Linear program did not converge: " + res.message)

def main():
    # Example usage of the classes defined above
    path = Path(lemniscate)
    sensor_envelope = Envelope(radius=0.5)
    robot = Robot(sensor_envelope=sensor_envelope, position=path.get_position(0))
    
    pois = [
        PointOfInterest(position=(0.5, 0.5), production_function=1.0, consumption_function=2.0),
        PointOfInterest(position=(-0.5, -0.5), production_function=1.5, consumption_function=3.0)
    ]
    
    basis_functions = [partial(basis_function, j=j, n=10) for j in range(1, 11)]
    
    stability_condition = StabilityCondition(path, robot, pois, basis_functions)
    optimizing_lp = OptimizingLP(stability_condition, v_min=0.1, v_max=1.0)
    
    alpha, V = optimizing_lp.solve()
    print("Optimal coefficients (α):", alpha)
    print("Optimal V:", V)

if __name__ == "__main__":
    main()