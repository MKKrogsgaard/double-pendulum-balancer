import numpy as np

import matplotlib.pyplot as plt
from utils import plot_style as ps
ps.use_style(context="notebook", palette="okabe-ito")  # Use the project style for plots

import tqdm

from physics import phys

# This is just a quick test to see if energy is conserved over time for different values of dt.
# Also helpful to find the suitable value of dt for the simulation!

SIMULATION_TIME = 10 # s
N_SAMPLES = 20

# Initial conditions (random perturbations are added later)
S_0 = np.array([0, np.pi, 0, 0, 1, -10])
PENDULUM_PARAMS = (1, 1, 0.1, 1, 0.1, 0)

dts = np.logspace(-4, -2, 30, base=10) # dts from 0.0001 to 0.01 seconds
final_relative_errors = np.empty(dts.shape)
    
def simulate_pendulum_energy_drift(s_0, simulation_time, pendulum_params, dt):
    '''
    Simulates one run of the pendulum from time 0 to time T with timestep size dt. Returns the final relative energy drift.

    Args:
        s_0 (ndarray): Initial conditions for the pendulum
        simulation_time (float): Length of the simulated time interval in seconds
        pendulum_params (int): Pendulum parameters in the format (m_0, m_1, l_1, m_2, l_2, k)
        dt (float): Timestep size in seconds

    Returns:
        float: The relative energy drift (E(T) - E(0)) / E(0)
    '''
    n_timesteps = int(simulation_time / dt)
    s = s_0.copy()
    initial_energy = phys.compute_total_energy(s, pendulum_params)
    for _ in range(n_timesteps):
        s = phys.numerically_integrate(s, F=0, pendulum_params=pendulum_params, dt=dt)

    final_energy = phys.compute_total_energy(s, pendulum_params)
    return (final_energy - initial_energy) / initial_energy

mean_energy_drifts = []
mean_energy_drift_std = []
for dt in tqdm.tqdm(dts, desc="Simulating energy drift for different dt values"):
    energy_drifts = []
    for i in range(N_SAMPLES):
        s = S_0.copy() + np.random.normal(loc=0.0, scale=0.01, size=S_0.size)
        relative_energy_drift = simulate_pendulum_energy_drift(s, SIMULATION_TIME, PENDULUM_PARAMS, dt)
        energy_drifts.append(relative_energy_drift)
    mean_energy_drifts.append(np.mean(energy_drifts))
    mean_energy_drift_std.append(np.std(energy_drifts))

dts_arr = np.asarray(dts)
drifts = np.abs(np.asarray(mean_energy_drifts))
stds = np.asarray(mean_energy_drift_std)

fig, ax = plt.subplots()
ax.errorbar(dts_arr, drifts, yerr=stds, fmt='o', capsize=5, label="Observed |ΔE/E₀|")

# Reference power laws dt^4 and dt^5 fitted to the data for comparison
import scipy.optimize as opt
def p_4(x, a):
    return a*x**4

def p_5(x, a):
    return a*x**5

# Fit the power laws to the data
popt_4, cov_4 = opt.curve_fit(p_4, dts_arr, drifts, sigma=stds, absolute_sigma=True)
popt_5, cov_5 = opt.curve_fit(p_5, dts_arr, drifts, sigma=stds, absolute_sigma=True)

ax.plot(dts_arr, p_4(dts_arr, *popt_4), '--', label=r"$\propto \Delta t^4$")
ax.plot(dts_arr, p_5(dts_arr, *popt_5), '--', label=r"$\propto \Delta t^5$")

ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel(r"$\Delta t$ [s]")
ax.set_ylabel(r"$|\Delta E / E_0|$")
ax.legend()
ps.savefig(fig, "energy_conservation_test")   # -> plots/*.pdf and *.png
plt.show()