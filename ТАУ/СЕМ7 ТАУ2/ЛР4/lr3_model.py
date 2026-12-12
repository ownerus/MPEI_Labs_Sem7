"""ТАУ2, ЛР3, пункты 1–2, вариант 2: расчёт и графики."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import quad
from scipy.signal import welch
from scipy.stats import norm


OUT = Path(__file__).resolve().parent


def spectrum_ii(omega, alpha, beta):
    return alpha / (1 + (beta - omega) ** 2) + alpha / (1 + (beta + omega) ** 2)


def synthesize(alpha, beta, count=32768, step=0.01, seed=42):
    omega = 2 * np.pi * np.fft.rfftfreq(count, step)
    dw = omega[1] - omega[0]
    spectrum = spectrum_ii(omega, alpha, beta)
    amplitude = np.sqrt(2 * spectrum * dw / np.pi)
    rng = np.random.default_rng(seed)
    phase = rng.uniform(0, 2 * np.pi, omega.size)
    coefficients = np.zeros(omega.size, dtype=complex)
    coefficients[1:-1] = (
        count * amplitude[1:-1] / 2 * np.exp(1j * (phase[1:-1] - np.pi / 2))
    )
    signal = np.fft.irfft(coefficients, n=count)
    return signal, omega, spectrum, coefficients, step


def estimate_acf(signal, step, max_lag):
    centered = signal - signal.mean()
    acf = np.fft.irfft(np.abs(np.fft.rfft(centered)) ** 2, n=centered.size) / centered.size
    size = int(max_lag / step) + 1
    return np.arange(size) * step, acf[:size]


def save_statistics_figure():
    alpha, beta = 2.0, 2.5
    signal, omega, spectrum, _, step = synthesize(alpha, beta)
    r0 = alpha
    sx0 = 2 * alpha / (1 + beta**2)
    tau0 = sx0 / (2 * r0)
    omega0 = np.pi * r0 / sx0

    time = np.arange(signal.size) * step
    lags, acf = estimate_acf(signal, step, 5)
    f, pxx = welch(signal, fs=1 / step, nperseg=8192, noverlap=4096)
    omega_welch = 2 * np.pi * f
    grid = np.linspace(-4 * np.sqrt(alpha), 4 * np.sqrt(alpha), 300)

    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5), layout="constrained")
    fig.suptitle("ТАУ2 · ЛР3 · п. 1 · вариант 2 · спектр типа II", fontsize=15)
    axes[0, 0].plot(time[:800], signal[:800], lw=0.8)
    axes[0, 0].set(title="Фрагмент реализации", xlabel="$t$, с", ylabel="$x(t)$")
    axes[0, 1].plot(lags, acf, label="Оценка")
    axes[0, 1].plot(lags, alpha * np.exp(-lags) * np.cos(beta * lags), "--", label="Расчёт")
    axes[0, 1].set(title="Автокорреляционная функция", xlabel="$\\tau$, с", ylabel="$R_x(\\tau)$")
    axes[0, 1].legend()
    shown = omega_welch <= 20
    axes[1, 0].plot(omega_welch[shown], pxx[shown] / 2, label="Оценка")
    axes[1, 0].plot(omega[1:-1], spectrum[1:-1], "--", label="Заданная $S_x(\\omega)$")
    axes[1, 0].set(
        title="Спектральная плотность",
        xlabel="$\\omega$, рад/с",
        ylabel="$S_x(\\omega)$",
        xlim=(0, 20),
    )
    axes[1, 0].legend()
    axes[1, 1].hist(signal, bins=70, density=True, alpha=0.55, label="Оценка по реализации")
    axes[1, 1].plot(grid, norm.pdf(grid, scale=np.sqrt(alpha)), label="Нормальный закон")
    axes[1, 1].set(title="Дифференциальный закон распределения", xlabel="$x$", ylabel="$f_X(x)$")
    axes[1, 1].legend()
    ordered = np.sort(signal)
    axes[0, 2].step(
        ordered,
        np.arange(1, ordered.size + 1) / ordered.size,
        where="post",
        label="Эмпирическая оценка",
    )
    axes[0, 2].plot(grid, norm.cdf(grid, scale=np.sqrt(alpha)), "--", label="Нормальный закон")
    axes[0, 2].set(
        title="Интегральный закон распределения",
        xlabel="$x$",
        ylabel="$F_X(x)$",
    )
    axes[0, 2].legend()
    axes[1, 2].axis("off")
    axes[1, 2].text(
        0.03,
        0.95,
        "\n".join(
            (
                "$S_x(\\omega)$: тип II",
                f"$\\alpha={alpha}$, $\\beta={beta}$",
                f"$m_x$: модель {signal.mean():.4f}; расчёт 0",
                f"$D_x$: модель {signal.var():.4f}; расчёт {r0:.4f}",
                f"$S_x(0)={sx0:.4f}$",
                f"$\\tau_0={tau0:.4f}$ с",
                f"$\\omega_0={omega0:.4f}$ рад/с",
            )
        ),
        va="top",
        fontsize=12,
    )
    fig.savefig(OUT / "lr3_p1_statistics.png", dpi=180)
    plt.close(fig)

    betas = np.linspace(0.5, 2.5, 9)
    tau = 1 / (1 + betas**2)
    band = np.pi * (1 + betas**2) / 2
    fig, ax = plt.subplots(figsize=(7, 5), layout="constrained")
    ax.plot(band, tau, "o-", lw=1.5)
    ax.scatter([omega0], [tau0], color="C3", zorder=3, label=f"Вариант 2: $\\beta={beta}$")
    ax.set(
        title="ТАУ2 · ЛР3 · п. 1.2 · зависимость $\\tau_0(\\omega_0)$",
        xlabel="$\\omega_0$, рад/с",
        ylabel="$\\tau_0$, с",
    )
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.savefig(OUT / "lr3_p1_tau_omega.png", dpi=180)
    plt.close(fig)

    print(
        f"ЛР3 п.1.1: m_sim={signal.mean():.5f}, D_sim={signal.var():.5f}, "
        f"R0={r0:.5f}, S0={sx0:.5f}, tau0={tau0:.5f}, omega0={omega0:.5f}"
    )
    print("ЛР3 п.1.2: beta, tau0, omega0")
    for b in (0.5, 1.0, 1.5, 2.0, 2.5):
        print(f"  {b:.1f}, {1 / (1 + b**2):.5f}, {np.pi * (1 + b**2) / 2:.5f}")


def transfer(omega, b2, b1):
    p = 1j * omega
    return (p + 1) / (b2 * p**2 + b1 * p + 1)


def save_linear_figure():
    alpha, beta = 1.2, 2.0
    signal, omega, sx, coefficients, step = synthesize(alpha, beta, seed=84)
    h = transfer(omega, b2=1.7, b1=1.0)
    output = np.fft.irfft(coefficients * h, n=signal.size)
    sy = np.abs(h) ** 2 * sx

    sx0 = 2 * alpha / (1 + beta**2)
    rx0 = alpha
    ry0 = quad(lambda w: float(np.abs(transfer(w, 1.7, 1.0)) ** 2 * spectrum_ii(w, alpha, beta)),
               0, np.inf, limit=300)[0] / np.pi
    sy0 = sx0
    tau_x, omega_x = sx0 / (2 * rx0), np.pi * rx0 / sx0
    tau_y, omega_y = sy0 / (2 * ry0), np.pi * ry0 / sy0

    time = np.arange(signal.size) * step
    lags, acf_x = estimate_acf(signal, step, 5)
    _, acf_y = estimate_acf(output, step, 5)
    expected_x = alpha * np.exp(-lags) * np.cos(beta * lags)
    omega_pos = omega[1:-1]
    dw = omega[1] - omega[0]
    expected_y = np.array(
        [np.sum(sy[1:-1] * np.cos(omega_pos * lag)) * dw / np.pi for lag in lags]
    )
    f, pxx = welch(signal, fs=1 / step, nperseg=8192, noverlap=4096)
    _, pyy = welch(output, fs=1 / step, nperseg=8192, noverlap=4096)
    omega_welch = 2 * np.pi * f
    shown = omega_welch <= 15

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    fig.suptitle("ТАУ2 · ЛР3 · п. 2 · вариант 2 · линейное звено", fontsize=15)
    axes[0, 0].plot(time[:800], signal[:800], label="$x(t)$", lw=0.8)
    axes[0, 0].plot(time[:800], output[:800], label="$y(t)$", lw=0.8)
    axes[0, 0].set(title="Реализации на входе и выходе", xlabel="$t$, с")
    axes[0, 0].legend()
    axes[0, 1].plot(lags, acf_x, label="$R_x$: оценка")
    axes[0, 1].plot(lags, expected_x, "--", label="$R_x$: расчёт")
    axes[0, 1].plot(lags, acf_y, label="$R_y$: оценка")
    axes[0, 1].plot(lags, expected_y, "--", label="$R_y$: расчёт")
    axes[0, 1].set(title="Автокорреляционные функции", xlabel="$\\tau$, с")
    axes[0, 1].legend(fontsize=8)
    axes[1, 0].plot(omega_welch[shown], pxx[shown] / 2, label="$S_x$: оценка")
    axes[1, 0].plot(omega_welch[shown], pyy[shown] / 2, label="$S_y$: оценка")
    axes[1, 0].plot(omega[1:-1], sx[1:-1], "--", label="$S_x$: расчёт")
    axes[1, 0].plot(omega[1:-1], sy[1:-1], "--", label="$S_y$: расчёт")
    axes[1, 0].set(
        title="Спектральные плотности",
        xlabel="$\\omega$, рад/с",
        ylabel="$S(\\omega)$",
        xlim=(0, 15),
    )
    axes[1, 0].legend(fontsize=8)
    axes[1, 1].axis("off")
    axes[1, 1].text(
        0.03,
        0.95,
        "\n".join(
            (
                "$W(p)=(p+1)/(1.7p^2+p+1)$",
                "$S_x(\\omega)$ — тип II, $\\alpha=1.2$, $\\beta=2.0$",
                "",
                f"$D_x$: расчёт {rx0:.4f}; модель {signal.var():.4f}",
                f"$D_y$: расчёт {ry0:.4f}; модель {output.var():.4f}",
                f"$\\tau_x={tau_x:.4f}$ с; $\\omega_x={omega_x:.4f}$ рад/с",
                f"$\\tau_y={tau_y:.4f}$ с; $\\omega_y={omega_y:.4f}$ рад/с",
            )
        ),
        va="top",
        fontsize=11,
    )
    fig.savefig(OUT / "lr3_p2_statistics.png", dpi=180)
    plt.close(fig)

    print(
        f"ЛР3 п.2.1: mx_sim={signal.mean():.5f}, Dx_calc/sim={rx0:.5f}/{signal.var():.5f}, "
        f"my_sim={output.mean():.5f}, Dy_calc/sim={ry0:.5f}/{output.var():.5f}"
    )
    print(
        f"  Sx0={sx0:.5f}, Sy0={sy0:.5f}, tau_x={tau_x:.5f}, "
        f"omega_x={omega_x:.5f}, tau_y={tau_y:.5f}, omega_y={omega_y:.5f}"
    )
    return alpha, beta


def save_time_constant_figure(alpha, beta):
    sx0 = 2 * alpha / (1 + beta**2)
    values = []
    t_values = np.unique(np.r_[np.geomspace(0.25, 7, 31), [0.5, 1.0, 2.0, 4.0]])
    for t in t_values:
        def output_spectrum(w):
            return float(np.abs(transfer(w, t**2, 2 * t)) ** 2 * spectrum_ii(w, alpha, beta))

        ry0 = quad(output_spectrum, 0, np.inf, limit=300)[0] / np.pi
        values.append((t, sx0 / (2 * ry0), np.pi * ry0 / sx0))
    values = np.asarray(values)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    fig.suptitle("ТАУ2 · ЛР3 · п. 2.2 · влияние постоянной времени", fontsize=14)
    axes[0].plot(values[:, 0], values[:, 1], "o-", ms=3)
    axes[0].set(xlabel="$T$, с", ylabel="$\\tau_y$, с", title="Среднее время корреляции")
    axes[1].plot(values[:, 0], values[:, 2], "o-", ms=3)
    axes[1].set(xlabel="$T$, с", ylabel="$\\omega_y$, рад/с", title="Средняя полоса частот")
    for ax in axes:
        ax.grid(True, alpha=0.3)
    fig.savefig(OUT / "lr3_p2_T_sweep.png", dpi=180)
    plt.close(fig)

    print("ЛР3 п.2.2: T, tau_y, omega_y (b1=2T, b2=T^2)")
    for t in (0.25, 0.5, 1.0, 2.0, 4.0, 7.0):
        row = values[np.isclose(values[:, 0], t)][0]
        print(f"  {row[0]:.4f}, {row[1]:.5f}, {row[2]:.5f}")


def main():
    save_statistics_figure()
    alpha, beta = save_linear_figure()
    save_time_constant_figure(alpha, beta)


if __name__ == "__main__":
    main()
