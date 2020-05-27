# classical-ml-js

A small, **dependency-free** classical machine-learning toolkit in plain JavaScript (Node >= 18, ES modules).
Point it at **any CSV / TSV / JSON file (local path or URL)** and it runs the whole standard workflow:

```
load -> clean -> EDA -> split -> preprocess -> train -> evaluate -> cross-validate -> save -> predict
```

## Quick start

```bash
npm run sample-data            # creates data/sample/churn.csv + houses.csv (demo data)
npm run demo:classification    # logistic regression on churn data
npm run demo:regression        # linear regression on house prices
npm test                       # unit + end-to-end tests
```

### Use your own data (any path)

```bash
# 1. look at the data
node cli/eda.js --data "D:/datasets/my.csv" --target price

# 2. train + evaluate (task is auto-detected; model optional)
node cli/train.js --data "D:/datasets/my.csv" --target price --drop id,name --model tree

# 3. predict on new data with the saved model
node cli/predict.js --model outputs/my --data "D:/datasets/new.csv" --out preds.csv --proba
```

`--data` also accepts `https://...` URLs. Use `node cli/train.js --help` for all flags, or put the settings in a
JSON config (see [config/](config/)) and run `node cli/train.js --config config/classification.json`.

## Project structure

```
cli/                    command line tools: train.js, predict.js, eda.js
config/                 example experiment configs (JSON)
data/sample/            demo datasets (generated) - put your own data anywhere
scripts/                helper scripts (sample data generator)
src/
  data/                 loader.js (csv/tsv/json, path or URL), eda.js (summary, duplicates, correlations)
  preprocessing/        preprocessor.js (impute, scale, one-hot), labelEncoder.js
  model_selection/      split.js (train/test, k-fold, stratified), crossValidate.js
  models/               linearRegression, logisticRegression, knn, decisionTree, naiveBayes
                        + index.js  <- model registry
  metrics/              accuracy, precision/recall/F1, confusion matrix, R2, RMSE, MAE
  pipeline/             pipeline.js (preprocess + model), experiment.js (full workflow),
                        defaults.js (config), reporter.js (console output)
  utils/                seeded random, math helpers
tests/                  node:test suite
outputs/                saved runs: model.json + report.json (git-ignored)
```

## The ML steps and where they live

| Step | Code |
|------|------|
| 1. Load data from any path/URL | `loadData()` in `src/data/loader.js` |
| 2. Clean (missing target, duplicates) | `runExperiment()` + `dropDuplicates()` |
| 3. EDA (types, missing %, stats, correlations) | `describe()`, `correlationsWithTarget()` |
| 4. Train/test split (seeded, stratified) | `splitIndices()` - done **before** preprocessing, so no data leakage |
| 5. Preprocess (impute, scale, one-hot) | `Preprocessor` - fitted on train only |
| 6. Train | models in `src/models/` via `Pipeline` |
| 7. Evaluate (+ baseline, train-vs-test gap) | `src/metrics/`, `computeBaseline` |
| 8. Cross-validate | `crossValidate()` - fresh pipeline per fold |
| 9. Save / load / predict | `savePipeline()`, `loadPipeline()`, `cli/predict.js` |

## Models

| name | classification | regression |
|------|:-:|:-:|
| `linear` (ridge via normal equation, `l2`) | | x |
| `logistic` (softmax, gradient descent: `learningRate`, `epochs`, `l2`) | x | |
| `knn` (`k`, `weighted`) | x | x |
| `tree` (CART: `maxDepth`, `minSamplesSplit`, `minSamplesLeaf`) | x | x |
| `naivebayes` (Gaussian) | x | |

Pass hyper-parameters with `--params '{"k":7}'` or `"model": {"name":"knn","params":{"k":7}}` in the config.

## Use as a library

```js
import { loadData, Pipeline, splitIndices, pick, classificationReport } from './src/index.js';

const { rows } = await loadData('D:/datasets/my.csv');
const y = rows.map((r) => r.label);
const { train, test } = splitIndices(rows.length, { testSize: 0.2, seed: 1, stratifyLabels: y });

const pipe = new Pipeline({
  task: 'classification',
  features: ['age', 'income', 'city'],
  model: { name: 'tree', params: { maxDepth: 4 } },
}).fit(pick(rows, train), pick(y, train));

pipe.predict(pick(rows, test));      // original labels
pipe.predictProba(pick(rows, test)); // [{ no: 0.9, yes: 0.1 }, ...]
```

## Adding a new model

1. Create `src/models/myModel.js`: `class MyModel extends Model` with `fit(X, y)` and `predict(X)`
   (+ `predictProba` for classifiers). Keep state in plain fields so it serialises to JSON.
2. Register it in `MODEL_REGISTRY` in `src/models/index.js`.
3. It now works from the CLI, config files, cross-validation and save/load. Add a test in `tests/`.

## Notes / limits

- Pure JS, in memory: great for learning and small/medium tabular data (up to ~100k rows for fast models; `knn` and `tree` are slower).
- Logistic regression and KNN need scaled features - the default `scale: "standard"` handles that.
- Text columns with more than `maxCategories` (default 20) distinct values (ids, names) are dropped automatically and reported.
