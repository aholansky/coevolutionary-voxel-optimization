"""Tworzy wykres z tabeli warstwy.csv. Uruchom po rozpakowaniu, obok folderu wyniki."""

import csv
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import FuncFormatter

here = Path(__file__).resolve().parent
ore = np.zeros(384, dtype=int)
hosts = np.zeros_like(ore)
with (here / "wyniki" / "warstwy.csv").open(encoding="utf-8") as file:
    for row in csv.DictReader(file):
        i = int(row["y"]) + 64
        ore[i] += int(row["coal"]) + int(row["deep"])
        hosts[i] += int(row["ore_and_hosts"])
y = np.arange(-4, 128)
counts = ore[y + 64]
proportion = counts * 100 / hosts[y + 64]
navy, gray, blue, teal = "#132D45", "#43586C", "#245DA7", "#04716B"
fig, axes = plt.subplots(2, 1, figsize=(10.7, 7.5))
fig.subplots_adjust(left=0.105, right=0.958, top=0.771, bottom=0.18, hspace=0.61)
fig.text(
    0.049,
    0.945,
    "MINECRAFT JAVA 1.21.5    /    8 ŚWIATÓW TRENINGOWYCH    /    8192 CHUNKI",
    size=10,
    weight="bold",
    color=teal,
)
fig.text(
    0.049, 0.882, "Ilość i zagęszczenie rudy węgla a wysokość", size=22, weight="bold", color=navy
)
fig.text(
    0.049,
    0.834,
    "Na Y = 43 jest najwięcej bloków rudy. Na Y = 96 jest mniej skały, ale większy udział węgla.",
    size=12,
    color=gray,
)
for index, (axis, data, color, title, ymax, ticks, notes) in enumerate(
    (
        (
            axes[0],
            counts,
            blue,
            "Liczba bloków rudy na danej wysokości",
            15500,
            [0, 4000, 8000, 12000],
            ["13 147", "2 640"],
        ),
        (
            axes[1],
            proportion,
            teal,
            "Udział rudy wśród bloków rudy i sześciu rodzajów skał",
            2.25,
            [0, 0.5, 1, 1.5, 2],
            ["0,82%", "1,80%"],
        ),
    )
):
    axis.set_title(title, loc="left", pad=10, weight="bold", fontsize=12, color=navy)
    axis.fill_between(y, 0, data, alpha=0.09, color=color)
    axis.plot(y, data, linewidth=2.2, color=color)
    for h, note in zip((43, 96), notes, strict=True):
        height = data[h + 4]
        axis.axvline(h, ls=(0, (3, 3)), color="#94A4B5", lw=1, zorder=0)
        axis.scatter(h, height, s=45, color=color, edgecolor="white", zorder=4)
        axis.annotate(
            f"Y = {h}   ·   {note}",
            (h, height),
            xytext=(8, 9),
            textcoords="offset points",
            color=color,
            fontsize=10,
            weight="bold",
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.92),
        )
    axis.set_xlim(-4, 127)
    axis.set_ylim(0, ymax)
    axis.set_xticks([0, 16, 32, 48, 64, 80, 96, 112, 127])
    axis.set_yticks(ticks)
    if index == 0:
        axis.yaxis.set_major_formatter(FuncFormatter(lambda n, _: f"{n:,.0f}".replace(",", " ")))
    else:
        axis.yaxis.set_major_formatter(FuncFormatter(lambda n, _: f"{n:g}%".replace(".", ",")))
        axis.set_xlabel("Wysokość Y w świecie", color=gray, fontsize=10, labelpad=7)
    axis.tick_params(axis="both", colors=gray, length=0, pad=7, labelsize=9.5)
    axis.spines[:].set_visible(False)
    axis.set_axisbelow(True)
    axis.grid(axis="y", color="#DEE6ED", linewidth=0.9)
fig.text(
    0.05,
    0.063,
    "Obie odmiany rudy łącznie. Uwzględniono kamień, granit, dioryt, andezyt, łupek i tuf.",
    color=gray,
    size=9.8,
)
fig.text(
    0.05,
    0.034,
    "Dla czytelności pokazano Y od −4 do 127. Wyżej na tych mapach było niewiele skały.",
    color=gray,
    size=9.8,
)
fig.savefig(here / "Wegiel_wysokosc.png", dpi=180)
