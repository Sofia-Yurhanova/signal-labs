import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# Параметри варіанта №3 (пункт a)
# ==========================================
n_var = 3
N = 100 * n_var                  # N = 300
power = 2 * n_var                # степінь = 6
periods = [4, 8, 16, 32, 64, 128]

# Сітка інтегрування на симетричному відрізку [-300, 300]
num_points = 200001
t_vals = np.linspace(-N, N, num_points)
integrate_func = getattr(np, "trapezoid", None) or getattr(np, "trapz")


def f_signal(t):
    """Підінтегральна функція f(t) = t^(2n) = t^6"""
    return t ** power


f_vals = f_signal(t_vals)


def compute_ipf_k(f_arr, t_arr, k, T):
    """1. Підпрограма обчислення k-го члена інтегралу Фур'є: F(w_k) = Re F(w_k) + j * Im F(w_k)"""
    w_k = 2 * np.pi * k / T
    re_F = integrate_func(f_arr * np.cos(-w_k * t_arr), t_arr)
    im_F = integrate_func(f_arr * np.sin(-w_k * t_arr), t_arr)
    return re_F, im_F


def compute_amplitude_spectrum(re_F, im_F):
    """2. Підпрограма обчислення спектра амплітуд |F(w_k)|"""
    return np.sqrt(re_F ** 2 + im_F ** 2)


def plot_periods_group(periods_group, window_title):
    """3. Побудова графіків Re F(w_k), Im F(w_k) (власний масштаб) та |F(w_k)|"""
    k_vals = np.arange(0, 25)
    fig, axes = plt.subplots(len(periods_group), 3, figsize=(16, 9.5))
    if fig.canvas.manager is not None:
        fig.canvas.manager.set_window_title(window_title)

    for idx, T in enumerate(periods_group):
        w_vals = 2 * np.pi * k_vals / T
        re_list = []
        im_list = []
        amp_list = []

        for k in k_vals:
            re_val, im_val = compute_ipf_k(f_vals, t_vals, k, T)
            amp_val = compute_amplitude_spectrum(re_val, im_val)
            re_list.append(re_val)
            im_list.append(im_val)
            amp_list.append(amp_val)

        re_arr = np.array(re_list)
        im_arr = np.array(im_list)
        amp_arr = np.array(amp_list)

        # Масштаб для Re F та |F| (за гармоніками k >= 1)
        max_dev = np.max(np.abs(re_arr[1:])) * 1.45

        # Окремий збільшений масштаб ТІЛЬКИ для уявної частини Im F
        max_im = np.max(np.abs(im_arr))
        if max_im == 0:
            max_im = 1.0

        # 1. Лівий графік: дійсна частина Re F(w_k)
        ax_re = axes[idx, 0]
        ax_re.stem(w_vals, re_arr, linefmt="b-", markerfmt="bo", basefmt="k-")
        ax_re.plot(w_vals, re_arr, color="royalblue", linestyle="-", linewidth=1.2, alpha=0.85)
        ax_re.set_ylim(-max_dev * 0.88, max_dev)
        ax_re.text(
            w_vals[-1] * 0.03,
            max_dev * 0.80,
            f"↑ Пік у нулі: F(0) = {re_arr[0]:.2e}",
            fontsize=7.5,
            fontweight="bold",
            color="darkblue",
            bbox=dict(boxstyle="round,pad=0.22", fc="aliceblue", ec="royalblue", lw=0.8),
        )
        ax_re.set_title(f"Re F(w_k) при T = {T}", fontsize=10, pad=6)
        ax_re.set_xlabel("Кутова частота w_k (рад/с)", fontsize=8.5)
        ax_re.set_ylabel("Re F(w_k)", fontsize=8.5)
        ax_re.tick_params(labelsize=8)
        ax_re.grid(True)

        # 2. Середній графік: уявна частина Im F(w_k) зі збільшеним масштабом
        ax_im = axes[idx, 1]
        ax_im.stem(w_vals, im_arr, linefmt="g-", markerfmt="go", basefmt="k-")
        ax_im.plot(w_vals, im_arr, color="seagreen", linestyle="-", linewidth=1.2, alpha=0.85)
        ax_im.set_ylim(-max_im * 1.25, max_im * 1.45)
        ax_im.text(
            w_vals[-1] * 0.03,
            max_im * 1.18,
            f"Масштаб похибки: max|Im| = {max_im:.2f}",
            fontsize=7.5,
            fontweight="bold",
            color="darkgreen",
            bbox=dict(boxstyle="round,pad=0.22", fc="honeydew", ec="seagreen", lw=0.8),
        )
        ax_im.set_title(f"Im F(w_k) при T = {T}", fontsize=10, pad=6)
        ax_im.set_xlabel("Кутова частота w_k (рад/с)", fontsize=8.5)
        ax_im.set_ylabel("Im F(w_k)", fontsize=8.5)
        ax_im.tick_params(labelsize=8)
        ax_im.grid(True)

        # 3. Правий графік: спектр амплітуд |F(w_k)|
        ax_amp = axes[idx, 2]
        ax_amp.stem(w_vals, amp_arr, linefmt="r-", markerfmt="ro", basefmt="k-")
        ax_amp.plot(w_vals, amp_arr, color="crimson", linestyle="-", linewidth=1.2, alpha=0.85)
        ax_amp.set_ylim(-max_dev * 0.06, max_dev)
        ax_amp.text(
            w_vals[-1] * 0.03,
            max_dev * 0.80,
            f"↑ Пік у нулі: |F(0)| = {amp_arr[0]:.2e}",
            fontsize=7.5,
            fontweight="bold",
            color="darkred",
            bbox=dict(boxstyle="round,pad=0.22", fc="lavenderblush", ec="crimson", lw=0.8),
        )
        ax_amp.set_title(f"Спектр амплітуд |F(w_k)| при T = {T}", fontsize=10, pad=6)
        ax_amp.set_xlabel("Кутова частота w_k (рад/с)", fontsize=8.5)
        ax_amp.set_ylabel("|F(w_k)|", fontsize=8.5)
        ax_amp.tick_params(labelsize=8)
        ax_amp.grid(True)

    plt.subplots_adjust(left=0.06, right=0.98, top=0.94, bottom=0.08, hspace=0.72, wspace=0.28)
    plt.show()


if __name__ == "__main__":
    print(f"Варіант n = {n_var}, межі інтегрування [-{N}, {N}], f(t) = t^{power}")

    # Вивід розрахунків у консоль для всіх T = 4, 8, 16, 32, 64, 128
    for T in periods:
        print(f"\n=== Розрахунки для T = {T} ===")
        for k in range(5):
            w_k = 2 * np.pi * k / T
            re_val, im_val = compute_ipf_k(f_vals, t_vals, k, T)
            amp_val = compute_amplitude_spectrum(re_val, im_val)
            print(f"k = {k} | w_k = {w_k:.4f} | Re F = {re_val:.4e} | Im F = {im_val:.4e} | |F(w_k)| = {amp_val:.4e}")

    # Побудова графіків у двох вікнах без накладання підписів
    plot_periods_group([4, 8, 16], "ІПФ: T = 4, 8, 16")
    plot_periods_group([32, 64, 128], "ІПФ: T = 32, 64, 128")