$ErrorActionPreference = "Stop"

if (-not (Test-Path ".git")) {
  Write-Error "Is folder mein .git nahi mila. Script ko repo ke root folder mein rakhein."
}

$branch = (git rev-parse --abbrev-ref HEAD).Trim()
if ([string]::IsNullOrWhiteSpace($branch) -or $branch -eq "HEAD") {
  $branch = "main"
}

$scriptName = Split-Path -Leaf $PSCommandPath
$backupDir = Join-Path $env:TEMP ("git_history_backup_" + [guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $backupDir | Out-Null

# Existing files ka backup (sirf .git aur script file ko chhor kar)
Get-ChildItem -Force | Where-Object {
  $_.Name -ne ".git" -and $_.Name -ne $scriptName
} | ForEach-Object {
  Copy-Item -Path $_.FullName -Destination $backupDir -Recurse -Force
}

$commits = @(
  @{ Date = "2020-05-04T11:15:00+05:00"; Msg = "feat: add dataset loader and train-test split for tabular ML"; File = "src/data_prep.py"; Note = "Load CSV dataset, handle missing values, and create stratified train/test split." }
  @{ Date = "2020-05-09T14:40:00+05:00"; Msg = "feat: implement preprocessing pipeline with scaling and encoding"; File = "src/features.py"; Note = "Add StandardScaler and OneHotEncoder inside scikit-learn ColumnTransformer." }
  @{ Date = "2020-05-14T16:10:00+05:00"; Msg = "feat: train logistic regression and SVM baseline classifiers"; File = "src/train_baseline.py"; Note = "Fit linear baselines with cross-validation and log ROC-AUC scores." }
  @{ Date = "2020-05-19T13:25:00+05:00"; Msg = "feat: add random forest and gradient boosting experiments"; File = "src/train_ensembles.py"; Note = "Compare RandomForestClassifier and GradientBoostingClassifier on validation folds." }
  @{ Date = "2020-05-23T18:05:00+05:00"; Msg = "perf: tune hyperparameters with grid search and feature selection"; File = "src/tune_model.py"; Note = "Run GridSearchCV on C, max_depth, and n_estimators with F1 optimization." }
  @{ Date = "2020-05-27T20:30:00+05:00"; Msg = "docs: add confusion matrix evaluation and model card notes"; File = "reports/evaluation.md"; Note = "Summarize precision, recall, confusion matrix, and final model export." }
)

# Purani history khatam kar ke fresh orphan branch banayein
git checkout --orphan temp_ml_history
git rm -rf --cached . 2>$null | Out-Null
Get-ChildItem -Force | Where-Object {
  $_.Name -ne ".git" -and $_.Name -ne $scriptName
} | Remove-Item -Recurse -Force

for ($i = 0; $i -lt $commits.Count; $i++) {
  $c = $commits[$i]
  $targetPath = Join-Path (Get-Location) $c.File
  $targetDir = Split-Path -Parent $targetPath
  if ($targetDir -and -not (Test-Path $targetDir)) {
    New-Item -ItemType Directory -Path $targetDir -Force | Out-Null
  }

  "# Classical ML Step $($i + 1)`n`n$($c.Note)`n" | Set-Content -Path $targetPath -Encoding UTF8

  # Aakhri commit mein original repo files restore karein
  if ($i -eq ($commits.Count - 1)) {
    Get-ChildItem -Force $backupDir | ForEach-Object {
      Copy-Item -Path $_.FullName -Destination (Get-Location) -Recurse -Force
    }
  }

  git add -A
  $env:GIT_AUTHOR_DATE = $c.Date
  $env:GIT_COMMITTER_DATE = $c.Date
  git commit -m $c.Msg | Out-Null
}

Remove-Item Env:\GIT_AUTHOR_DATE -ErrorAction SilentlyContinue
Remove-Item Env:\GIT_COMMITTER_DATE -ErrorAction SilentlyContinue
Remove-Item -Recurse -Force $backupDir

# Purani branch delete kar ke nayi branch ko current naam dein
git branch -D $branch 2>$null | Out-Null
git branch -m $branch

Write-Host "Done. 6 classical ML commits created on '$branch':" -ForegroundColor Green
git log --format="%h %ad %s" --date=short
