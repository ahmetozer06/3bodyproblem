import numpy as np
import matplotlib.pyplot as plt

# --- Parametreler ve başlangıç koşulları ---
G = 1.0
m = np.array([1.0, 1.0, 1.0])

r0 = np.array([[-1.0, 0.0],
               [0.5, np.sqrt(3)/2],
               [0.5, -np.sqrt(3)/2]])

omega = 0.5
v0 = np.array([[0.0, -omega],
               [-omega*np.sqrt(3)/2, -omega*0.5],
               [omega*np.sqrt(3)/2, omega*0.5]])

dt = 0.00008
n_steps = 60000
epsilon = 1e-3  # Güçlü softening


# --- İvme fonksiyonu (softened) ---
def compute_acceleration(r):
    a = np.zeros_like(r)
    for i in range(3):
        for j in range(3):
            if i == j: continue
            diff = r[j] - r[i]
            denom = (np.linalg.norm(diff) ** 2 + epsilon ** 2) ** 1.5
            a[i] += G * m[j] * diff / denom
    return a


# --- Toplam enerji (softened) ---
def total_energy(r, v):
    KE = 0.5 * np.sum(m[:, None] * v ** 2)
    PE = 0.0
    for i in range(3):
        for j in range(i + 1, 3):
            dist = np.linalg.norm(r[j] - r[i])
            PE -= G * m[i] * m[j] / np.sqrt(dist ** 2 + epsilon ** 2)
    return KE + PE


# --- Velocity-Verlet entegrasyonu ---
r = r0.copy()
v = v0.copy()
a = compute_acceleration(r)

trajectories = np.zeros((3, n_steps, 2))
energies = np.zeros(n_steps)

for t in range(n_steps):
    trajectories[:, t] = r
    energies[t] = total_energy(r, v)

    # 1) v' = v + ½ a dt
    v_half = v + 0.5 * a * dt
    # 2) r_next = r + v' dt
    r = r + v_half * dt
    # 3) a_next = a(r_next)
    a_next = compute_acceleration(r)
    # 4) v_next = v' + ½ a_next dt
    v = v_half + 0.5 * a_next * dt
    # 5) güncelle
    a = a_next

# --- Grafik: Trajektoryalar ---
plt.figure(figsize=(6, 6))
for i in range(3):
    plt.plot(trajectories[i, :, 0], trajectories[i, :, 1], label=f'Cisim {i + 1}')
plt.scatter(r0[:, 0], r0[:, 1], marker='x', color='k', label='Başlangıç')
plt.legend()
plt.title('Üç-Cisim Trajektoryaları (Velocity-Verlet)')
plt.xlabel('x');
plt.ylabel('y')
plt.axis('equal')
plt.show()

# --- Grafik: Enerji korunum ---
plt.figure(figsize=(6, 4))
plt.plot(np.arange(n_steps) * dt, energies)
plt.title('Toplam Mekanik Enerji vs Zaman')
plt.xlabel('Zaman');
plt.ylabel('Enerji')
plt.show()
