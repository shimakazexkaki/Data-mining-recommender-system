<#
run_test_kgmatch_cfkg.ps1 - score the TEST split once with KG match and the four CF+KG LambdaRank versions
(README 3.5, step 4, and the KG match part of step 6), evaluate them, and print a summary.

No GPU. About 15-20 minutes on a laptop CPU. Run it from anywhere, in Windows PowerShell:

  powershell -ExecutionPolicy Bypass -File scripts\run_test_kgmatch_cfkg.ps1
  powershell -ExecutionPolicy Bypass -File scripts\run_test_kgmatch_cfkg.ps1 -SkipGit   # do not switch to / pull main
  powershell -ExecutionPolicy Bypass -File scripts\run_test_kgmatch_cfkg.ps1 -Force     # redo: overwrite earlier test files

What it does:
  1. git: switch to main and pull (stops if tracked files have uncommitted changes)
  2. checks the models and the earlier test predictions (B4, KG-only) are there
  3. pip install -r requirements.txt, and LightGBM 4.7.0 (the version the models were trained with)
  4. writes the test predictions: kg_match, cf_kg_ltr_{clean_kg_match, clean, full, clean_kg_match_no_undated}
  5. 06_evaluate.py for each, and the paired comparisons with eval_subset.py (fixed before the run, README 3.5 step 4)
  6. prints a summary and saves it to work\test_summary_<time>.txt (work\ is not in git)
The test is scored once: by default the script stops if any of these test prediction files already exist.
Nothing here reads the test answers except 06_evaluate.py and eval_subset.py, after the predictions are written.
#>
param([switch]$SkipGit, [switch]$Force)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$env:PYTHONIOENCODING = "utf-8"
$start = Get-Date

function Invoke-Step {
    param([string]$Title, [string]$Exe, [string[]]$Arguments)
    Write-Host ""
    Write-Host "==> $Title" -ForegroundColor Cyan
    Write-Host ("    " + $Exe + " " + ($Arguments -join " ")) -ForegroundColor DarkGray
    $t = Get-Date
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) { throw "FAILED (exit code $LASTEXITCODE): $Title" }
    Write-Host ("    done in {0:N0} s" -f ((Get-Date) - $t).TotalSeconds) -ForegroundColor DarkGray
}

$versions = @("clean_kg_match", "clean", "full", "clean_kg_match_no_undated")
$methods = @("kg_match") + ($versions | ForEach-Object { "cf_kg_ltr_" + $_ })
$pairs = @(
    @("kg_match", "kg_only"),
    @("cf_kg_ltr_clean_kg_match", "b4"),
    @("cf_kg_ltr_clean", "b4"),
    @("cf_kg_ltr_full", "b4"),
    @("cf_kg_ltr_clean_kg_match_no_undated", "b4"),
    @("cf_kg_ltr_clean_kg_match", "cf_kg_ltr_clean"),
    @("cf_kg_ltr_clean_kg_match", "cf_kg_ltr_clean_kg_match_no_undated")
)

# ---------------------------------------------------------------- 1. git
if (-not $SkipGit) {
    $dirty = git status --porcelain --untracked-files=no
    if ($LASTEXITCODE -ne 0) { throw "git status failed: is this the repo?" }
    if ($dirty) { throw "tracked files have uncommitted changes (git status). Commit or stash them first, or use -SkipGit." }
    Invoke-Step "git: switch to main" "git" @("checkout", "main")
    Invoke-Step "git: pull main" "git" @("pull", "--ff-only")
}
git merge-base --is-ancestor c5a6d67 HEAD
if ($LASTEXITCODE -ne 0) { throw "this checkout does not contain experiment 12/13 (commit c5a6d67): switch to main and pull" }

# ---------------------------------------------------------------- 2. files
$need = @("data/inputs/questions_test.jsonl", "reports/kg_match_tuning_val.json", "reports/kg_match_model_final.txt",
          "reports/cf_kg_ltr_tuning_val.json", "outputs/predictions/b4_test.jsonl", "outputs/predictions/kg_only_test.jsonl") +
        ($versions | ForEach-Object { "reports/cf_kg_ltr_" + $_ + "_model.txt" })
$missing = @($need | Where-Object { -not (Test-Path $_) })
if ($missing.Count -gt 0) { throw ("missing: " + ($missing -join ", ")) }
$exist = @($methods | ForEach-Object { "outputs/predictions/" + $_ + "_test.jsonl" } | Where-Object { Test-Path $_ })
if ($exist.Count -gt 0 -and -not $Force) {
    throw ("test predictions already exist: " + ($exist -join ", ") + ". The test is scored once; use -Force only to redo the same run.")
}

# ---------------------------------------------------------------- 3. python and packages
$py = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) { $py = "python" }
Write-Host "python: $py"
Invoke-Step "install requirements" $py @("-m", "pip", "install", "-r", "requirements.txt")
$lgb = & $py -c "import lightgbm; print(lightgbm.__version__)"
if ($LASTEXITCODE -ne 0) { throw "lightgbm cannot be imported" }
if ("$lgb".Trim() -ne "4.7.0") {
    Write-Host "LightGBM $lgb is installed; the models were trained with 4.7.0. Installing 4.7.0." -ForegroundColor Yellow
    Invoke-Step "install lightgbm 4.7.0" $py @("-m", "pip", "install", "lightgbm==4.7.0")
}

# ---------------------------------------------------------------- 4. test predictions
Invoke-Step "KG match: test predictions" $py @("scripts/kg_match.py", "--split", "test")
foreach ($v in $versions) {
    Invoke-Step "CF+KG $v : test predictions" $py @("scripts/cf_kg_ltr_rank.py", "--split", "test", "--features", $v)
}

# ---------------------------------------------------------------- 5. evaluation
foreach ($m in $methods) {
    Invoke-Step "evaluate $m" $py @("scripts/06_evaluate.py", ".", "test", ("outputs/predictions/" + $m + "_test.jsonl"), $m)
}
foreach ($p in $pairs) {
    $predA = "outputs/predictions/" + $p[0] + "_test.jsonl"
    $predB = "outputs/predictions/" + $p[1] + "_test.jsonl"
    Invoke-Step ("compare " + $p[0] + " vs " + $p[1]) $py @("scripts/eval_subset.py", ".", "test", $predA, $p[0], "--compare", $predB)
}

# ---------------------------------------------------------------- 6. summary
$out = @()
$out += "TEST split (2025H2). Run finished " + (Get-Date -Format "yyyy-MM-dd HH:mm") + "."
$out += ""
$out += "{0,-38} {1,7} {2,8} {3,9}" -f "method", "HR@10", "NDCG@10", "questions"
foreach ($m in @("random", "b5_mostpop", "kg_only", "kg_match", "b4") + ($versions | ForEach-Object { "cf_kg_ltr_" + $_ })) {
    $f = "reports/eval_" + $m + "_test.json"
    if (Test-Path $f) {
        $r = Get-Content $f -Raw | ConvertFrom-Json
        $out += "{0,-38} {1,7:N4} {2,8:N4} {3,9}" -f $m, $r.'HR@10', $r.'NDCG@10', $r.questions
    }
}
$out += ""
$out += "paired differences (this - other), 95% bootstrap interval over questions:"
foreach ($p in $pairs) {
    $f = "reports/eval_subset_" + $p[0] + "_test_vs_" + $p[1] + "_test.json"
    $c = (Get-Content $f -Raw | ConvertFrom-Json).compare
    $h, $n = $c.'HR@10_diff_ci95', $c.'NDCG@10_diff_ci95'
    $verdict = if ($h[0] -gt 0) { "HR@10 significantly better" } elseif ($h[1] -lt 0) { "HR@10 significantly worse" } else { "HR@10 not significant" }
    $out += "{0} vs {1}" -f $p[0], $p[1]
    $out += ("    HR@10 {0:+0.0000;-0.0000} [{1:N4}, {2:N4}]   NDCG@10 {3:+0.0000;-0.0000} [{4:N4}, {5:N4}]   gained/lost {6}/{7}   -> {8}" -f
             $c.'HR@10_diff', $h[0], $h[1], $c.'NDCG@10_diff', $n[0], $n[1], $c.this_hits_other_misses, $c.other_hits_this_misses, $verdict)
}
$main = (Get-Content "reports/eval_subset_cf_kg_ltr_clean_kg_match_test_vs_b4_test.json" -Raw | ConvertFrom-Json).compare
$won = if ($main.'HR@10_diff_ci95'[0] -gt 0) { "YES" } else { "NO" }
$out += ""
$out += "README 3.5 step 4 criterion - clean_kg_match beats B4 (HR@10 interval entirely above 0): $won"
$out += ("total time {0:N1} min" -f ((Get-Date) - $start).TotalMinutes)

Write-Host ""
Write-Host "==================== SUMMARY ====================" -ForegroundColor Green
$out | ForEach-Object { Write-Host $_ }
New-Item -ItemType Directory -Force -Path "work" | Out-Null
$summary = "work/test_summary_" + (Get-Date -Format "yyyyMMdd_HHmm") + ".txt"
$out | Set-Content -Path $summary -Encoding UTF8
Write-Host ""
Write-Host "summary saved to $summary. Commit the new outputs/predictions/*_test.jsonl and reports/eval*_test*.json files."
