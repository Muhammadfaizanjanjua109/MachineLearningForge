/** Default experiment configuration. Any key can be overridden by a config file or CLI flag. */
export const DEFAULT_CONFIG = {
  name: null, // run name; defaults to the data file name
  data: null, // path or URL to the dataset (.csv / .tsv / .json)
  delimiter: null, // auto-detected when null
  target: null, // name of the column to predict
  features: null, // list of columns to use; null = all columns except target & drop
  drop: [], // columns to ignore (ids, names, leaky columns ...)
  task: 'auto', // "classification" | "regression" | "auto"
  cleaning: {
    dropDuplicates: true,
  },
  preprocessing: {
    numericImpute: 'mean', // mean | median | zero
    scale: 'standard', // standard | minmax | none
    maxCategories: 20, // text columns with more categories are dropped
  },
  split: {
    testSize: 0.2,
    seed: 42,
    stratify: true, // classification only
  },
  model: {
    name: null, // linear | logistic | knn | tree | naivebayes (null = sensible default)
    params: {},
  },
  crossValidation: {
    folds: 5, // 0 disables
  },
  output: {
    dir: 'outputs', // model.json + report.json are saved to <dir>/<name>/
    save: true,
  },
};

export function mergeConfig(base, override) {
  const out = { ...base };
  for (const [k, v] of Object.entries(override ?? {})) {
    if (v === undefined) continue;
    if (v && typeof v === 'object' && !Array.isArray(v) && base[k] && typeof base[k] === 'object' && !Array.isArray(base[k])) {
      out[k] = mergeConfig(base[k], v);
    } else out[k] = v;
  }
  return out;
}
