#!/usr/bin/env bash
# Run each input on the GPU and compare it with the separately stored RREF
# Usage: bash test.sh [dataset_dir] [repeats] [all|random|worst]
set -euo pipefail
export LC_ALL=C
export CUDA_MODULE_LOADING="${CUDA_MODULE_LOADING:-EAGER}"

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
dataset_dir="${1:-$script_dir/datasets}"
repeats="${2:-7}"
kind="${3:-all}"
binary="${ROW_REDUCE_BIN:-$script_dir/row_reduce}"

if [[ $# -gt 3 || ! "$repeats" =~ ^[0-9]{1,5}$ ]]; then
    echo "Usage: bash test.sh [dataset_dir] [repeats:1..10000] [all|random|worst]" >&2
    exit 2
fi
repeats=$((10#$repeats))
if (( repeats < 1 || repeats > 10000 )); then
    echo "Repeats must be in 1..10000." >&2
    exit 2
fi
case "$kind" in
    all|random|worst) ;;
    *) echo "Kind must be all, random, or worst." >&2; exit 2 ;;
esac
if [[ ! -x "$binary" ]]; then
    echo "GPU executable not found: $binary; build it with make first." >&2
    exit 2
fi
input_dir="$dataset_dir/inputs"
answer_dir="$dataset_dir/answers"
result_dir="$dataset_dir/results"
scan_dir="$input_dir"
if [[ "$kind" != all ]]; then scan_dir="$input_dir/$kind"; fi
if [[ ! -d "$scan_dir" || ! -d "$answer_dir" ]]; then
    echo "Missing input/answer directories under $dataset_dir. Run make datasets." >&2
    exit 2
fi

# Bash globbing handles nested directories and preserves spaces in filenames
shopt -s globstar nullglob
cases=("$scan_dir"/**/*.txt)
if (( ${#cases[@]} == 0 )); then
    echo "No .txt test cases found under $scan_dir." >&2
    exit 2
fi
mkdir -p -- "$result_dir"
summary="$result_dir/summary_${kind}.tsv"
printf 'case\tstatus\tm\tn\trank\trepeats\tmedian_ms\tmin_ms\tlog\n' > "$summary"
passed=0
failed=0

for input in "${cases[@]}"; do
    relative="${input#"$input_dir/"}"
    expected="$answer_dir/$relative"
    output="$result_dir/$relative"
    log="${output%.txt}.log"
    mkdir -p -- "$(dirname -- "$output")"
    rm -f -- "$output"
    echo "Running $relative"
    if [[ ! -f "$expected" ]]; then
        printf 'Missing answer: %s\n' "$expected" > "$log"
        status=FAIL
    elif "$binary" --case "$input" "$expected" "$output" "$repeats" > "$log" 2>&1; then
        if grep -Fq 'PASS: exact EXPECTED matrix and rank, on every timed run.' "$log"; then
            status=PASS
        else
            printf '\nMissing exact-comparison PASS marker.\n' >> "$log"
            status=FAIL
        fi
    else
        status=FAIL
    fi
    metrics=$(awk -F '\t' '$1 == "CASE_METRICS" && NF == 7 {
        print $2 "\t" $3 "\t" $4 "\t" $5 "\t" $6 "\t" $7; exit
    }' "$log")
    if [[ "$status" == PASS && ( -z "$metrics" || ! -f "$output" ) ]]; then
        printf '\nMissing timing record or output matrix.\n' >> "$log"
        status=FAIL
    fi
    if [[ "$status" == PASS ]]; then
        passed=$((passed + 1))
        printf 'PASS %s\n' "$relative"
    else
        failed=$((failed + 1))
        metrics=$'-\t-\t-\t-\t-\t-'
        printf 'FAIL %s (see %s)\n' "$relative" "$log" >&2
        tail -n 5 -- "$log" >&2
    fi
    printf '%s\t%s\t%s\t%s\n' "$relative" "$status" "$metrics" "$log" >> "$summary"
done

printf '\nCases=%d PASS=%d FAIL=%d\nSummary: %s\n' "${#cases[@]}" "$passed" "$failed" "$summary"
if (( failed > 0 )); then exit 1; fi
