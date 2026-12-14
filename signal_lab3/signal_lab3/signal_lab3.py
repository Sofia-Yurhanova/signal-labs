import numpy as np
import time

n_var = 65
N_orig = 10 + n_var 

np.random.seed(42)
f_orig = np.random.rand(N_orig)

# Доповнення нулями (zero-padding) до найближчого степеня двійки: N = 64 = 2^6
P = int(np.ceil(np.log2(N_orig)))  # P = 6
N = 2 ** P                         # N = 64
f_input = np.pad(f_orig, (0, N - N_orig), mode='constant')

def compute_dft(f_arr, N):
    C = np.zeros(N, dtype=complex)
    for k in range(N):
        for i in range(N):
            C[k] += f_arr[i] * np.exp(-1j * 2 * np.pi * k * i / N)
        C[k] /= N
    return C

# Класичний алгоритм ШПФ за методом «метелика» (Кулі-Тьюкі, N = 2^P)
def compute_fft_butterfly(x):
    n = len(x)
    if n <= 1:
        return x
    if n % 2 != 0:
        raise ValueError("Довжина масиву для класичного ШПФ має бути степенем двійки (N = 2^P)")
    
    even = compute_fft_butterfly(x[0::2])
    odd = compute_fft_butterfly(x[1::2])
    
    k = np.arange(n // 2)
    w = np.exp(-2j * np.pi * k / n) * odd
    return np.concatenate([even + w, even - w])

# Прогрів (warm-up), щоб виключити час ініціалізації C-бібліотек
_ = compute_dft(f_input, N)
_ = compute_fft_butterfly(f_input)
_ = np.fft.fft(f_input)

# Усереднення за 1000 прогонів для точного вимірювання
iterations = 1000

start_dft = time.perf_counter()
for _ in range(iterations):
    C_dft = compute_dft(f_input, N)
time_dft = (time.perf_counter() - start_dft) / iterations

start_fft_custom = time.perf_counter()
for _ in range(iterations):
    C_fft_custom = compute_fft_butterfly(f_input) / N
time_fft_custom = (time.perf_counter() - start_fft_custom) / iterations

start_fft_np = time.perf_counter()
for _ in range(iterations):
    C_fft_np = np.fft.fft(f_input) / N
time_fft_np = (time.perf_counter() - start_fft_np) / iterations

print("=== Порівняння ДПФ та ШПФ ===")
print(f"Початковий розмір (ЛР №2): {N_orig}, після доповнення нулями: N = {N} (2^{P})")
print(f"Спектри ДПФ та ШПФ збігаються: {np.allclose(C_dft, C_fft_custom) and np.allclose(C_dft, C_fft_np)}")
print(f"Час виконання ДПФ:               {time_dft:.6f} сек")
print(f"Час виконання ШПФ (метелик):     {time_fft_custom:.6f} сек")
print(f"Час виконання ШПФ (numpy.fft):   {time_fft_np:.6f} сек")
print(f"ШПФ (метелик) швидше за ДПФ у:   {time_dft / time_fft_custom:.1f} разів")
print(f"ШПФ (numpy.fft) швидше за ДПФ у: {time_dft / time_fft_np:.1f} разів")

print(f"\n=== Оцінка кількості операцій (N = {N}, P = {P}) ===")
dft_mults_complex = N ** 2
fft_mults_complex = (N * P) // 2
print(f"Комплексні множення (за підручником): ДПФ = {dft_mults_complex}, ШПФ = {fft_mults_complex} (виграш у {dft_mults_complex / fft_mults_complex:.1f} разів)")

dft_mults_real = 2 * (N ** 2)
dft_adds_real = 2 * N * (N - 1)
fft_mults_real = N * P       # 2 * (N * P / 2)
fft_adds_real = 2 * N * P    # 2 операції додавання/віднімання на кожен «метелик»
print(f"Дійсні множення:  ДПФ = {dft_mults_real}, ШПФ = {fft_mults_real}")
print(f"Дійсні додавання: ДПФ = {dft_adds_real}, ШПФ = {fft_adds_real}")
print(f"Загальний теоретичний виграш за операціями: {(dft_mults_real + dft_adds_real) / (fft_mults_real + fft_adds_real):.1f} разів")