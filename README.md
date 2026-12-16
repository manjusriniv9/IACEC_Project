# Late-Learner Filtering benchmark

## Setup (PowerShell)
```powershell
python -m pip install -r requirements.txt
```

## Local datasets
Place your real CSV or ARFF files in `datasets/` and add one manifest row per file to `datasets/datasets.csv`:

```csv
dataset,file,target
my_dataset,my_dataset.csv,class
```
`target` must match the label column exactly. The included manifest is intentionally empty; no sample data was invented. Local data uses stratified CV because OpenML task splits are not available.

## Run
```powershell
python llf_benchmark.py --quick --local --n-jobs 2 --skip-ablations
python llf_benchmark.py --full --local --n-jobs 2
```
Omit `--local` to download CC18 from OpenML (requires network access). `--quick` uses up to 8 datasets and 3 folds; `--full` uses all listed local datasets and 5 folds. 

Full OpenML runs use official task splits unless a dataset is subsampled.

Outputs are written to `llf_results/`.
