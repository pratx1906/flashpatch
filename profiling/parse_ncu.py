import argparse
import csv
from collections import defaultdict


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("csv_path")
    args = parser.parse_args()

    metrics = defaultdict(dict)
    with open(args.csv_path, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            kernel = row.get("Kernel Name", "")
            metric = row.get("Metric Name", "")
            value = row.get("Metric Value", "")
            if kernel and metric:
                metrics[kernel][metric] = value

    for kernel, values in metrics.items():
        print(kernel)
        for key in sorted(values):
            print(f"  {key}: {values[key]}")


if __name__ == "__main__":
    main()
