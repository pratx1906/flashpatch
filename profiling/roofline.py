import argparse
import csv

import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("csv_path")
    parser.add_argument("--out", default="profiling/out/roofline.png")
    args = parser.parse_args()

    xs = []
    ys = []
    with open(args.csv_path, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row.get("Metric Name") == "gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed":
                xs.append(float(row["Metric Value"]))
            if row.get("Metric Name") == "sm__throughput.avg.pct_of_peak_sustained_elapsed":
                ys.append(float(row["Metric Value"]))

    plt.figure(figsize=(7, 5))
    plt.scatter(xs[: len(ys)], ys)
    plt.xlabel("Memory throughput (% peak)")
    plt.ylabel("SM throughput (% peak)")
    plt.title("FlashPatch roofline proxy")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(args.out)


if __name__ == "__main__":
    main()
