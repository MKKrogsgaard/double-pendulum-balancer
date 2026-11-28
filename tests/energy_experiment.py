import numpy as np

import matplotlib.pyplot as plt
from utils import plot_style as ps
ps.use_style(context="notebook", palette="muted")  # Use the project style for plots

import tqdm

from physics import phys

# This is just a quick test to see if energy is conserved over time for different values of dt.
# Also helpful to find the suitable value of dt for the simulation!

# Initial conditions
s_0 = np.array([0, 0.05, -0.05, 0, 0, 0])

# Plot the relative error over time on a log scale for different values of dt
dts = [0.0001, 0.0005, 0.001, 0.005, 0.01]
fig, ax = plt.subplots()
for dt in dts:
    time_arr = np.arange(0, 60, dt) # Simulate 1 minute of motion
    energies = np.empty(time_arr.shape)
    relative_errors = np.empty(time_arr.shape)
    s_arr = np.array([s_0 for x in range(len(time_arr))])

    for i in tqdm.tqdm(range(len(time_arr))):
        if i == 0:
            s_current = s_arr[i]
        else:
            s_current = phys.numerically_integrate(s=s_arr[i-1], F=0, pendulum_params=phys.DEFAULT_PENDULUM_PARAMS, dt=dt)

        s_arr[i] = s_current

        E_current = phys.compute_total_energy(s=s_current, pendulum_params=phys.DEFAULT_PENDULUM_PARAMS)

        energies[i] = E_current

        if i == 0:
            relative_errors[i] = 0
        else:
            relative_errors[i] = abs(E_current - energies[0]) / abs(energies[0])

    ax.plot(time_arr, relative_errors, label=f"$dt = {dt}$ s")

ax.set_xlabel("$t$ (s)")
ax.set_ylabel("$\\frac{|E(t) - E(0)|}{|E(0)|}$")
ax.set_yscale("log")
ax.legend()
ps.savefig(fig, "energy_conservation_test")
plt.show()

# Turns out that dt=0.001 is a good value. It keeps the relative error low, and lower values approach machine error (1e-16) and give negligible benefit...