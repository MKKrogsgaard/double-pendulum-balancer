import numpy as np
import matplotlib.pyplot as plt
import tqdm

from physics import phys

# This is just a quick test to see if energy is conserved over time for different values of dt.
# Also helpful to find the suitable value of dt for the simulation!

# Initial conditions
s_0 = np.array([0, 0.05, -0.05, 0, 0, 0])

# Plot the relative error over time on a log scale for different values of dt
dts = [0.1, 0.01, 0.001, 0.0001]

plt.figure(figsize=(10, 6))
for dt in dts:
    time_arr = np.arange(0, 1e2, dt)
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

    plt.plot(time_arr, relative_errors, label=f"dt={dt}")

plt.title("Relative Error of Total Energy Over Time")
plt.xlabel("Time (s)")
plt.ylabel("Relative Error")
plt.yscale("log")
plt.legend()
plt.savefig("plots/energy_conservation_test.png", dpi=300)
plt.show()

# Turns out that dt=0.001 is a good value. It keeps the relative error low, and lower values approach machine error (1e-16) and give negligible benefit...