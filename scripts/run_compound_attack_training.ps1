param(
    [int]$Episodes = 5000,
    [int]$Seed = 42,
    [string]$Output = "outputs/compound_attack_teacher_2hop_seed42"
)

$ErrorActionPreference = "Stop"
$projectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $projectRoot
$env:PYTHONPATH = "src"
$manifest = "data/processed/2025_q2/operational_scenarios_compound_test.json"

& python scripts/build_operational_scenarios.py --compound-test --output $manifest
& python scripts/run_formal_airline_training.py `
    --episodes $Episodes `
    --checkpoint-interval 500 `
    --requests 10 `
    --airport-limit 12 `
    --airport-slots-per-hour 30 `
    --validation-scenarios 24 `
    --test-scenarios 54 `
    --seed $Seed `
    --observation-radius 2 `
    --teacher-probability 0.10 `
    --warm-start-episodes 1000 `
    --manifest $manifest `
    --output $Output

& python scripts/plot_formal_airline_results.py --run $Output
