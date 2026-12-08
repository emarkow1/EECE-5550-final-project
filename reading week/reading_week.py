## Example code for the reading week asignment
# Implements a speed controller for a mobile robot exploring a 2D environment along a fixed path.
# The robot has a sensor envelope that can sense the environment around it.
# There are points of interest spread throughout the environment that the robot must explore.
# The environment has an accumulation function which increases when a poi is not sensed and decreases to zero when a point is within the sensor envelope.

import numpy as np
import matplotlib.pyplot as plt
from functools import partial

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
        self.position = position
        self.speed = speed

    def update_position(self, v, path, dt):
        '''Update the position of the robot based on its speed and the path it is following.'''
        theta = (theta + v * dt) % 1.0
        self.position = path.get_position(theta)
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

    def __init__(self, initial_value=0, Q=[]):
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
        return 1 / v_inv if v_inv != 0 else self.v_min

class CoverageSet():
    '''The coverage set extracts the intervals of θ where the robot's sensor envelope covers some point q.'''
    def __init__(self, path: Path, robot: Robot, poi: PointOfInterest, num_samples=1000):
        self.path = path
        self.robot = robot
        self.poi = poi
        self.num_samples = num_samples
        self.coverage_intervals = self.compute_coverage_intervals()

    ## This implementation returns θ intervals, however, the paper defines the intervals in terms of x and y. I believe this is fine since x and y position can always be computed from θ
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

