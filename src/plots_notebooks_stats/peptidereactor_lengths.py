import numpy as np

from data_loading.peptidereactor import load_peptidereactor_datasets

if __name__ == "__main__":
    datasets = load_peptidereactor_datasets()

    print("dataset_name", "min", "p5", "p25", "median", "p75", "p95", "max", sep="\t")

    for dataset_name, (seqs, labels) in datasets.items():
        lengths = np.array([len(s) for s in seqs])

        len_min = int(min(lengths))
        len_max = int(max(lengths))
        len_median = int(np.median(lengths))

        len_p5, len_p25, len_p75, len_p95 = np.percentile(lengths, [5, 25, 75, 95])
        len_p5 = int(len_p5)
        len_p25 = int(len_p25)
        len_p75 = int(len_p75)
        len_p95 = int(len_p95)

        print(
            dataset_name,
            len_min,
            len_p5,
            len_p25,
            len_median,
            len_p75,
            len_p95,
            len_max,
            sep="\t",
        )
