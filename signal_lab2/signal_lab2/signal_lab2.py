import numpy as np
import matplotlib.pyplot as plt
import time

# ==========================================
# ЧАСТИНА I
# ==========================================
n_var = 27
N_part1 = 10 + n_var  # N = 37

# Генерація довільного вхідного вектора
np.random.seed(42)
f_input = np.random.rand(N_part1)

def compute_dft_k(f_arr, k, N):
    """Підпрограма обчислення k-го члена ДПФ у тригонометричній формі"""
    Ak, Bk = 0.0, 0.0
    for i in range(N):
        angle = 2 * np.pi * k * i / N
        Ak += f_arr[i] * np.cos(angle)
        Bk -= f_arr[i] * np.sin(angle)
    return Ak / N, Bk / N

def compute_dft_full(f_arr, N):
    """Головна програма для обчислення ДПФ"""
    C_k = np.zeros(N, dtype=complex)
    for k in range(N):
        Ak, Bk = compute_dft_k(f_arr, k, N)
        C_k[k] = Ak + 1j * Bk
    return C_k

# Оцінка часу обчислення
start_time = time.perf_counter()
C_part1 = compute_dft_full(f_input, N_part1)
execution_time = time.perf_counter() - start_time

print("=== ЧАСТИНА I ===")
print(f"N = {N_part1}")
print(f"Час виконання ДПФ: {execution_time:.6f} сек")
print(f"Кількість операцій множення: 2 * N^2 = {2 * N_part1**2}")
print(f"Кількість операцій додавання: 2 * N * (N-1) = {2 * N_part1 * (N_part1 - 1)}")

# Графіки для Частини I
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.stem(range(N_part1), np.abs(C_part1), basefmt="k-")
plt.title("Спектр амплітуд $|C_k|$")
plt.xlabel("k")
plt.ylabel("Амплітуда")
plt.grid(True)

plt.subplot(1, 2, 2)
plt.stem(range(N_part1), np.angle(C_part1), basefmt="k-")
plt.title("Спектр фаз $\\arg C_k$ (в радіанах)")
plt.xlabel("k")
plt.ylabel("Фаза")
plt.grid(True)
plt.tight_layout()
plt.show()

# ==========================================
# ЧАСТИНА II
# ==========================================
N_base = 96 + n_var # 123
# 123 в двійковій: 1111011 (7 біт). Додаємо 1 в 8-й розряд -> 11111011
s_n = np.array([1, 1, 1, 1, 1, 0, 1, 1])
N_part2 = len(s_n)

C_part2 = compute_dft_full(s_n, N_part2)

print("\n=== ЧАСТИНА II ===")
print("Комплексні коефіцієнти ДПФ для s(n):")
for k in range(N_part2):
    mag = np.abs(C_part2[k])
    phase = np.angle(C_part2[k])
    print(f"C_{k} = {C_part2[k].real: .4f} + j({C_part2[k].imag: .4f}) | Модуль: {mag:.4f} | Фаза: {phase:.4f}")

# Відтворення аналогового сигналу s(t)
def s_analog(t_norm, C):
    N = len(C)
    s_val = np.abs(C[0])
    for k in range(1, N // 2):
        s_val += 2 * np.abs(C[k]) * np.cos(2 * np.pi * k * t_norm + np.angle(C[k]))
    s_val += np.abs(C[N // 2]) * np.cos(2 * np.pi * (N // 2) * t_norm + np.angle(C[N // 2]))
    return s_val

t_vals = np.linspace(0, 2, 400)
s_t = [s_analog(t, C_part2) for t in t_vals]

# 16 дискретних точок на 2 періоди
t_discrete_16 = np.arange(2 * N_part2) / N_part2
s_discrete_16 = np.tile(s_n, 2)

plt.figure(figsize=(12, 5))
plt.plot(t_vals, s_t, 'b-', label='Відтворений сигнал s(t)')
plt.stem(t_discrete_16, s_discrete_16, linefmt='r--', markerfmt='ro', basefmt='k-', label='Дискретні відліки s(nT_δ)')
plt.axvline(x=1.0, color='gray', linestyle=':', linewidth=1.5, label='Межа періоду $T_c$')
plt.title("Відтворення аналогового сигналу на 2 періодах ($2 T_c$)")
plt.xlabel("Нормований час $t / T_c$")
plt.ylabel("Амплітуда s(t)")
plt.legend(loc='upper right')
plt.grid(True)
plt.show()

# ==========================================
# ЧАСТИНА III (ОДПФ)
# ==========================================
def compute_idft_n(C_arr, n, N):
    """Обернене ДПФ для одного відліку n"""
    s_val = 0j
    for k in range(N):
        angle = 2 * np.pi * k * n / N
        s_val += C_arr[k] * (np.cos(angle) + 1j * np.sin(angle))
    return s_val.real

print("\n=== ЧАСТИНА III ===")
for n in range(N_part2):
    s_reconstructed = compute_idft_n(C_part2, n, N_part2)
    print(f"Відновлене значення s({n}) за ОДПФ: {s_reconstructed:.4f} (Оригінал: {s_n[n]})")
