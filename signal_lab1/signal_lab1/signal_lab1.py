import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import quad

n = 27
L = np.pi

def f(x):
    return n * np.sin(np.pi * n * x)

def compute_fourier_coefficients(N):
    integral_a0, _ = quad(f, 0, L, limit=500)
    a0 = (2.0 / L) * integral_a0

    ak = np.zeros(N)
    bk = np.zeros(N)

    for k in range(1, N + 1):
        # Частота k-ї гармоніки w_k = 2*k
        val_cos, _ = quad(lambda x: f(x) * np.cos(2 * k * x), 0, L, limit=500)
        val_sin, _ = quad(lambda x: f(x) * np.sin(2 * k * x), 0, L, limit=500)
        ak[k - 1] = (2.0 / L) * val_cos
        bk[k - 1] = (2.0 / L) * val_sin

    return a0, ak, bk

def fourier_approx(x, a0, ak, bk, N):
    y = np.full_like(x, a0 / 2.0)
    for k in range(1, N + 1):
        y += ak[k - 1] * np.cos(2 * k * x) + bk[k - 1] * np.sin(2 * k * x)
    return y

def relative_error(y_true, y_approx):
    norm_diff = np.linalg.norm(y_true - y_approx)
    norm_true = np.linalg.norm(y_true)
    return (norm_diff / norm_true) * 100.0 if norm_true != 0 else 0.0

def save_results_to_file(filename, N, a0, ak, bk, error):
    with open(filename, 'w', encoding='utf-8') as file:
        file.write(f"  Лабораторна робота №1. Варіант 27 (n = 27)\n")
        file.write(f"Функція: f(x) = 27 * sin(27 * pi * x), x in [0, pi]\n")
        file.write(f"Порядок наближення N: {N}\n")
        file.write(f"Постійна складова a0: {a0:+.6f}\n\n")
        file.write(f"{'k':<6}{'ak (косинусний)':<22}{'bk (синусний)':<22}\n")
        file.write("-" * 55 + "\n")
        for k in range(1, N + 1):
            file.write(f"{k:<6}{ak[k - 1]:<22.6f}{bk[k - 1]:<22.6f}\n")
        file.write("-" * 55 + "\n")
        file.write(f"Відносна похибка наближення: {error:.2f}%\n")

def main():
    N = 40
    a0, ak, bk = compute_fourier_coefficients(N)

    x_vals = np.linspace(0, L, 3000)
    y_true = f(x_vals)
    y_approx = fourier_approx(x_vals, a0, ak, bk, N)

    err = relative_error(y_true, y_approx)

    filename = "fourier_results_var27.txt"
    save_results_to_file(filename, N, a0, ak, bk, err)

    with open(filename, 'r', encoding='utf-8') as file:
        print(file.read())
    print(f"Результати збережено у файл '{filename}'")

    fig = plt.figure(figsize=(11, 9))

    # 1. Початковий сигнал і сума ряду Фур'є
    ax1 = plt.subplot(3, 1, 1)
    ax1.plot(x_vals, y_true, label=r"$f(x) = 27\sin(27\pi x)$", color='royalblue', alpha=0.5, linewidth=1)
    ax1.plot(x_vals, y_approx, label=f"Сума Фур'є ($N={N}$)", color='red', linestyle='--', linewidth=1.8)
    ax1.set_title(f"Наближення функції рядом Фур'є (Похибка = {err:.2f}%)")
    ax1.set_xlabel("x")
    ax1.set_ylabel("f(x)")
    ax1.grid(True)
    ax1.legend(loc="upper right")

    # 2. Окремі гармоніки k = 1..N та оригінальна функція
    ax2 = plt.subplot(3, 1, 2)
    
    ax2_twin = ax2.twinx()
    ax2_twin.plot(x_vals, y_true, label=r"$f(x)$ (оригінал)", color='black', alpha=0.15, linewidth=1)
    ax2_twin.set_ylabel("Амплітуда f(x) (оригінал)", color='gray')
    ax2_twin.tick_params(axis='y', labelcolor='gray')

    for k in range(1, min(N + 1, 6)):  
        harm = ak[k - 1] * np.cos(2 * k * x_vals) + bk[k - 1] * np.sin(2 * k * x_vals)
        ax2.plot(x_vals, harm, label=f"Гармоніка k={k}", alpha=0.8)
        
    ax2.set_title("Графіки окремих гармонік (k=1..5) на тлі оригінальної функції")
    ax2.set_xlabel("x")
    ax2.set_ylabel("Амплітуда гармонік")
    ax2.grid(True)
    
    lines_1, labels_1 = ax2.get_legend_handles_labels()
    lines_2, labels_2 = ax2_twin.get_legend_handles_labels()
    ax2.legend(lines_1 + lines_2, labels_1 + labels_2, loc="upper right", ncol=3, fontsize=8)

    # 3. Спектр у частотній області (ak, bk)
    ax3 = plt.subplot(3, 1, 3)
    k_vals = np.arange(1, N + 1)
    ax3.stem(k_vals - 0.1, ak, linefmt='b-', markerfmt='bo', basefmt='k-', label=r'$a_k$ (косинуси)')
    ax3.stem(k_vals + 0.1, bk, linefmt='r-', markerfmt='ro', basefmt='k-', label=r'$b_k$ (синуси)')
    ax3.set_title(f"Спектр коефіцієнтів Фур'є в частотній області ($k = 1..{N}$)")
    ax3.set_xlabel("Номер гармоніки k")
    ax3.set_ylabel("Амплітуда")
    
    tick_step = 5 if N > 20 else 1
    ax3.set_xticks(np.arange(0, N + 1, step=tick_step))
    ax3.set_xlim(0, N + 1) 
    
    ax3.grid(True)
    ax3.legend(loc="upper left")

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()
