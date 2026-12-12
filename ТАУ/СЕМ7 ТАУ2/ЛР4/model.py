"""ЛР4, вариант 2: реализация и распределения для звеньев D и BD."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import quad
from scipy.signal import lfilter
from scipy.stats import norm


OUT = Path(__file__).resolve().parent
A = B = 0.5
SIGMA = np.sqrt(0.75)
MEANS = (0, 1 / 3, 2 / 3, 1)
LEVELS = np.array([-A, 0, A])


def main():
    rng = np.random.default_rng(42)
    rho = 0.95
    step = 0.05
    count = 200_000
    centered, _ = lfilter(
        [SIGMA * np.sqrt(1 - rho**2)],
        [1, -rho],
        rng.standard_normal(count),
        zi=[rho * SIGMA * rng.standard_normal()],
    )
    time = np.arange(400) * step
    visible = centered[:time.size]
    time_limits = (min(-B, visible.min()) - 0.2, max(B, visible.max() + 1) + 0.2)
    grid = np.linspace(-3.5, 4.5, 501)
    edges = np.linspace(-3.5, 4.5, 81)
    figures = {}
    for kind in ("D", "BD"):
        figure, axes = plt.subplots(4, 3, figsize=(13, 10), layout="constrained")
        output_title = "Плотность выхода вне нуля" if kind == "D" else "Вероятности уровней выхода"
        figure.suptitle(f"ТАУ2 · ЛР4 · вариант 2 · звено {kind}", fontsize=16)
        for axis, title in zip(axes[0], ("Фрагмент реализаций", "Плотность входа", output_title)):
            axis.set_title(title, fontsize=11)
        figures[kind] = figure, axes

    print("m_x  p_-     p_0     p_+     m_D      V_D      m_BD     V_BD    max|p_sim-p|")
    for row, mean in enumerate(MEANS):
        x = mean + centered
        law = norm(loc=mean, scale=SIGMA)
        probabilities = np.array([law.cdf(-B), law.cdf(B) - law.cdf(-B), law.sf(B)])
        left, right = x < -B, x > B
        d = np.where(left, x + B, np.where(right, x - B, 0))
        bd = np.where(left, -A, np.where(right, A, 0))
        observed = np.array([left.mean(), (~(left | right)).mean(), right.mean()])

        def moment(power):
            return (
                quad(lambda value: (value + B)**power * law.pdf(value), -np.inf, -B)[0]
                + quad(lambda value: (value - B)**power * law.pdf(value), B, np.inf)[0]
            )

        mean_d = moment(1)
        var_d = moment(2) - mean_d**2
        mean_bd = probabilities @ LEVELS
        var_bd = probabilities @ (LEVELS - mean_bd)**2
        print(
            f"{mean:4.2f}  {probabilities[0]:.4f}  {probabilities[1]:.4f}  "
            f"{probabilities[2]:.4f}  {mean_d: .4f}  {var_d:.4f}  "
            f"{mean_bd: .4f}  {var_bd:.4f}  {max(abs(observed - probabilities)):.4f}"
        )
        print(
            f"      sim: {observed[0]:.4f}  {observed[1]:.4f}  {observed[2]:.4f}  "
            f"{d.mean(): .4f}  {d.var():.4f}  {bd.mean(): .4f}  {bd.var():.4f}"
        )

        for kind, output in (("D", d), ("BD", bd)):
            _, axes = figures[kind]
            trace, input_dist, output_dist = axes[row]
            trace.axhspan(-B, B, color="0.93")
            trace.plot(time, x[:time.size], color="0.45", lw=1, label="$x(t)$")
            trace.step(time, output[:time.size], where="post", color="C0", lw=1.2, label="$z(t)$")
            trace.set(xlabel="$t$, с", ylabel=f"$m_x$ = {mean:.2f}", ylim=time_limits)
            if row == 0:
                trace.legend(loc="upper right", ncol=2, fontsize=8)

            input_dist.axvspan(-B, B, color="0.93")
            input_dist.plot(grid, law.pdf(grid), color="0.35")
            input_dist.set(xlabel="$x$", ylabel="$f_X(x)$", xlim=(grid[0], grid[-1]), ylim=(0, 0.5))

            if kind == "D":
                nonzero = output[output != 0]
                output_dist.hist(
                    nonzero, bins=edges, weights=np.full(nonzero.size, 1 / (count * (edges[1] - edges[0]))),
                    color="C0", alpha=0.25, label="Моделирование",
                )
                negative = grid[grid < 0]
                positive = grid[grid > 0]
                output_dist.plot(negative, law.pdf(negative - B), color="C0", label="Расчёт")
                output_dist.plot(positive, law.pdf(positive + B), color="C0")
                output_dist.axvline(0, color="0.5", ls=":", lw=1)
                output_dist.text(
                    0.03, 0.95, f"$P(Z=0)$: {probabilities[1]:.3f} / {observed[1]:.3f}",
                    transform=output_dist.transAxes, ha="left", va="top", fontsize=9,
                )
                output_dist.set(
                    xlabel="$z$", ylabel="$f_Z(z)$", xlim=(grid[0], grid[-1]), ylim=(0, 0.65),
                )
            else:
                output_dist.bar(LEVELS - 0.055, probabilities, width=0.11, color="C0", label="Расчёт")
                output_dist.bar(LEVELS + 0.055, observed, width=0.11, color="C0", alpha=0.3,
                                label="Моделирование")
                output_dist.set(xlabel="$z$", ylabel="$P(Z=z)$", xticks=LEVELS, ylim=(0, 0.9))
            if row == 0:
                output_dist.legend(loc="upper right", fontsize=8)

    for kind, (figure, _) in figures.items():
        figure.savefig(OUT / f"variant2_{kind}.png", dpi=150)
        plt.close(figure)


if __name__ == "__main__":
    main()
