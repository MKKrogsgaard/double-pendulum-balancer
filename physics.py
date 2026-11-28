### EVERYTHING IS IN SI-UNITS ###

# Hard-coded constants
g = 9.80 # Gravitational acceleration (I don't care if it's 'not pythonic', it's just wrong to write this with a capital g :P)
DEFAULT_PENDULUM_PARAMS = (1, 1, 0.1, 1, 0.1, 0) # (m_0, m_1, l_1, m_2, l_2, k)

# This file should implement the numerical integration.
import numpy as np

def compute_A_matrix(s, pendulum_params):
    '''
    Computes the A matrix in the equations of motion.
    
    Args:
        s (numpy.ndarray): State vector
        pendulum_params (Tuple): Parameter list in the format (m_0, m_1, l_1, m_2, l_2, k)

    Returns:
        np.ndarray: The matrix A
    '''
    x_0, theta_1, theta_2, x_0_dot, theta_1_dot, theta_2_dot = s
    m_0, m_1, l_1, m_2, l_2, k = pendulum_params

    M = m_0 + m_1 + m_2
    Mm = M - m_0
    dtheta = theta_1 - theta_2

    return np.array([[M, Mm * l_1 * np.cos(theta_1), m_2 * l_2 * np.cos(theta_2)],
                    [Mm * l_1 * np.cos(theta_1), Mm * l_1**2, m_2 * l_1 * l_2 * np.cos(dtheta)],
                    [m_2 * l_2 * np.cos(theta_2), m_2 * l_1 * l_2 * np.cos(dtheta), m_2 * l_2**2]])



def compute_b_vector(s, F, pendulum_params):
    '''
    Computes the b vector in the equations of motion.
    
    Args:
        s (numpy.ndarray): State vector
        F (float): Applied force
        pendulum_params (Tuple): Parameter list in the format (m_0, m_1, l_1, m_2, l_2, k)

    Returns:
        np.ndarray: The b vector
    '''
    x_0, theta_1, theta_2, x_0_dot, theta_1_dot, theta_2_dot = s
    m_0, m_1, l_1, m_2, l_2, k = pendulum_params

    M = m_0 + m_1 + m_2
    Mm = M - m_0
    dtheta = theta_1 - theta_2

    return np.array([F - k * x_0_dot + Mm * l_1 * theta_1_dot**2 * np.sin(theta_1) + m_2 * l_2 * theta_2_dot**2 * np.sin(theta_2),
                    - m_2 * l_1 * l_2 * theta_2_dot**2 * np.sin(dtheta) - Mm * g * l_1 * np.sin(theta_1),
                    m_2 * l_1 * l_2 * theta_1_dot**2 * np.sin(dtheta) - m_2 * g * l_2 * np.sin(theta_2)])



def compute_f_vector(s, F, pendulum_params):
    '''
    Implements the function f(s, F) from the derivation.
    
    Args:
        s (numpy.ndarray): State vector
        F (float): Applied force
        pendulum_params (Tuple): Parameter list in the format (m_0, m_1, l_1, m_2, l_2, k)

    Returns:
        numpy.ndarray: Value of f(s, F)
    '''
    x_0, theta_1, theta_2, x_0_dot, theta_1_dot, theta_2_dot = s

    A, b = compute_A_matrix(s, pendulum_params), compute_b_vector(s, F, pendulum_params)

    x_0_ddot, theta_1_ddot, theta_2_ddot = np.linalg.solve(A, b)

    return np.array([x_0_dot, theta_1_dot, theta_2_dot, x_0_ddot, theta_1_ddot, theta_2_ddot])



def compute_kinetic_energy(s, pendulum_params):
    '''
    Computes the kinetic energy T using the quadratic form.
    
    Args: 
        s (numpy.ndarray): State vector
        pendulum_params (Tuple): Parameter list in the format (m_0, m_1, l_1, m_2, l_2, k)

    Returns:
        float: T
    '''
    q_dot = np.array(s[3:])

    A = compute_A_matrix(s, pendulum_params)

    T = (1 / 2) * q_dot.dot(A).dot(q_dot)
    return T



def compute_potential_energy(s, pendulum_params):
    '''
    Computes the potential energy V.
    
    Args: 
        s (numpy.ndarray): State vector
        pendulum_params (Tuple): Parameter list in the format (m_0, m_1, l_1, m_2, l_2, k)

    Returns:
        float: V
    '''
    x_0, theta_1, theta_2, x_0_dot, theta_1_dot, theta_2_dot = s
    m_0, m_1, l_1, m_2, l_2, k = pendulum_params

    M = m_0 + m_1 + m_2
    Mm = M - m_0

    V = - g * (Mm * l_1 * np.cos(theta_1) + m_2 * l_2 * np.cos(theta_2))
    return V



def compute_total_energy(s, pendulum_params):
    '''
    Computes the total energy E = T + V.
    
    Args: 
        s (numpy.ndarray): State vector
        pendulum_params (Tuple): Parameter list in the format (m_0, m_1, l_1, m_2, l_2, k)

    Returns:
        float: E
    '''
    T = compute_kinetic_energy(s, pendulum_params)
    V = compute_potential_energy(s, pendulum_params)

    return T + V



def numerically_integrate(s, F, pendulum_params, dt=0.1):
    '''
    Given a state vector and the force that is applied to the cart, returns the updated state vector via numerical integration using RK4.
    
    Args:
        s (numpy.ndarray): State vector
        F (float): Applied force
        pendulum_params (Tuple): Parameter list in the format (m_0, m_1, l_1, m_2, l_2, k)
        dt (float): Time step size

    Returns:
        numpy.ndarray: Updated state vector
    '''

    k_1 = compute_f_vector(s, F, pendulum_params) * dt
    k_2 = compute_f_vector(s + (1 / 2) * k_1, F, pendulum_params) * dt
    k_3 = compute_f_vector(s + (1 / 2) * k_2, F, pendulum_params) * dt
    k_4 = compute_f_vector(s + k_3, F, pendulum_params) * dt

    s_new = s + (1 / 6) * (k_1 + 2 * k_2 + 2 * k_3 + k_4)

    return s_new