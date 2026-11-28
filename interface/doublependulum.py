import numpy as np
from physics import phys

DEFAULT_PENDULUM_PARAMS = (1, 1, 0.1, 1, 0.1, 0) # (m_0, m_1, l_1, m_2, l_2, k)
DT = 0.001

class DoublePendulum:
    def __init__(self, pendulum_params):
        # Parameters (m_0, m_1, l_1, m_2, l_2, k)
        self.pendulum_params = pendulum_params

        # Initial state variables
        self.x_0 = 0.0
        self.x_0_dot = 0.0
        self.theta_1 = 0.0
        self.theta_1_dot = 0.0
        self.theta_2 = 0.0
        self.theta_2_dot = 0.0

        self.state_vector = np.array([self.x_0, self.theta_1, self.theta_2, self.x_0_dot, self.theta_1_dot, self.theta_2_dot])

    def compute_cartesian_coordinates(self):
        '''
        Computes the cartesian coordinate representation of the double pendulum's position and stores the result. This function is just for the sake of rendering in PyGame and does NOT perform a RK4 step.
        '''
        # Cart
        # x_0 is already cartesian, so no update needed
        self.y_0 = 0

        # First sphere
        self.x_1 = self.x_0 + self.l_1 * np.sin(self.theta_1)
        self.y_1 = - self.l_1 * np.cos(self.theta_1)

        # Second sphere
        self.x_2 = self.x_0 + self.x_1 + self.l_2 * np.sin(self.theta_2)
        self.y_2 = self.y_0 + self.y_1 - self.l_2 * np.cos(self.theta_2)

    def update_state_vector(self, F=0):
        '''
        Updates the state vector s via numerical integration.

        Args:
            F (float): Applied force on the cart in the x_0-coordinate.
        '''
        s = self.state_vector
        s_new = phys.numerically_integrate(s, F, self.pendulum_params, DT)
        self.state_vector = s_new