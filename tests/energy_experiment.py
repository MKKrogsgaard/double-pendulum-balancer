import numpy as np

import matplotlib.pyplot as plt
from utils import plot_style as ps
ps.use_style(context="notebook", palette="std-colors")  # Use the project style for plots

import tqdm

from physics import phys

# This is just a quick test to see if energy is conserved over time for different values of dt.
# Also helpful to find the suitable value of dt for the simulation!

SIMULATION_TIME = 60 # s

# Initial conditions
s_0 = np.array([0, 0.05, -0.05, 0, 0, 0])
pendulum_params = (1, 1, 0.1, 1, 0.1, 0)

dts = np.linspace(0.0001, 0.001, 10)
final_relative_errors = np.empty(dts.shape)

fig, ax = plt.subplots(2, 1)
for dt in dts:
    times = []
    s = s_0.copy()
    energies = []

    for n in tqdm.tqdm(range(int(SIMULATION_TIME / dt))):
        times.append(n*dt)
        energies.append(phys.compute_total_energy(s, pendulum_params))
        s = phys.numerically_integrate(s, 0, pendulum_params, dt)

    energies = np.array(energies)
    relative_errors = (energies - energies[0]) / energies[0]

    final_relative_errors[np.where(dts == dt)] = relative_errors[-1]

    ax[0].plot(times, relative_errors, label=f"dt={dt}")

ax[0].set_xlabel("$t$ (s)")
ax[0].set_ylabel("$\Delta E(t) / E(0)$")
ax[1].plot(dts, final_relative_errors, label="Observed scaling")
ax[1].set_xlabel("$\Delta t$ (s)")
ax[1].set_ylabel("$\Delta E(T) / E(0)$")

# Error should scale as dt^4
expected_scaling = final_relative_errors[-1] * (dts / dts[-1]) ** 4
ax[1].plot(dts, expected_scaling, "--", label="Expected scaling")
ax[1].legend()

ps.savefig(fig, "energy_conservation_test")
plt.show()