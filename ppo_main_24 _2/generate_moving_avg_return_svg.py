import os
from pathlib import Path

import numpy as np
import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(SCRIPT_DIR.parent / ".matplotlib-cache"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


PLOT_NAME_PREFIX = "24_2"
SUMMARY_EXCEL = SCRIPT_DIR / "ppo_main_24_2.xlsx"
EPISODE_LOG = SCRIPT_DIR / "24_2_episode_log.xlsx"
OUTPUT_SVG = SCRIPT_DIR / f"{PLOT_NAME_PREFIX}_moving_avg_return.svg"


def moving_average(a, window_size):
    cumulative_sum = np.cumsum(np.insert(a, 0, 0))
    middle = (cumulative_sum[window_size:] - cumulative_sum[:-window_size]) / window_size
    r = np.arange(1, window_size - 1, 2)
    begin = np.cumsum(a[:window_size - 1])[::2] / r
    end = (np.cumsum(a[:-window_size:-1])[::2] / r)[::-1]
    return np.concatenate((begin, middle, end))


def load_moving_average_return():
    if SUMMARY_EXCEL.exists():
        df = pd.read_excel(SUMMARY_EXCEL)
        if "moving_avg_return" in df.columns:
            moving_avg_return = df["moving_avg_return"].dropna().to_numpy(dtype=float)
            if len(moving_avg_return) > 0:
                return moving_avg_return, SUMMARY_EXCEL

    if not EPISODE_LOG.exists():
        raise FileNotFoundError(
            f"Neither {SUMMARY_EXCEL.name} nor {EPISODE_LOG.name} was found."
        )

    df = pd.read_excel(EPISODE_LOG)
    if "return" not in df.columns:
        raise ValueError(f"{EPISODE_LOG.name} does not contain a 'return' column.")

    return_list = df["return"].dropna().to_numpy(dtype=float)
    if len(return_list) == 0:
        raise ValueError(f"{EPISODE_LOG.name} contains no return values.")

    if len(return_list) >= 9:
        moving_avg_return = moving_average(return_list, 9)
    else:
        moving_avg_return = np.array(return_list, dtype=float)

    return moving_avg_return, EPISODE_LOG


def save_moving_average_svg(moving_avg_return):
    plt.figure(figsize=(8, 6))
    plt.plot(range(1, len(moving_avg_return) + 1), moving_avg_return)
    plt.xlabel("Episodes")
    plt.ylabel("Returns")
    plt.title("PPO on Delta - Moving Average Return")
    plt.tight_layout()
    plt.savefig(OUTPUT_SVG, format="svg", dpi=300, bbox_inches="tight")
    plt.close()


def main():
    moving_avg_return, source_path = load_moving_average_return()
    save_moving_average_svg(moving_avg_return)
    print("Source data:", source_path)
    print("SVG saved:", OUTPUT_SVG)
    print("Points:", len(moving_avg_return))


if __name__ == "__main__":
    main()
