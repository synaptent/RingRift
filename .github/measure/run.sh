#!/bin/bash
# run.sh SHARD SHARDS: runs each uncovered test file in its own process, 4 at a time
cd ai-service; mkdir -p ../out
find tests -name 'test_*.py' -not -path 'tests/archive/*' -not -path 'tests/benchmarks/*' -not -path 'tests/contracts/*' -not -path 'tests/test_*.py' | sort > ../out/all.txt
find tests/test_scripts_lib -name 'test_*.py' | sort >> ../out/all.txt
sort -u ../out/all.txt | while read -r f; do echo "$(echo "$f" | md5sum | cut -c1-8) $f"; done | sort | awk -v s="$1" -v n="$2" 'NR%n==s{print $2}' > ../out/mine.txt
wc -l ../out/all.txt ../out/mine.txt
one() {
  f=$1; k=$(echo "$f" | tr '/' '~'); t=$(date +%s.%N)
  timeout -k 5 240 python -m pytest "$f" -m "not slow and not integration and not gpu and not mcts" -q -p no:cacheprovider --tb=short --junitxml="../out/$k.xml" > "../out/$k.txt" 2>&1 < /dev/null
  rc=$?
  printf '%s\t%s\t%.1f\t%s\n' "$f" "$rc" "$(echo "$(date +%s.%N) - $t" | bc)" "$(grep -E '(passed|failed|error|skipped|deselected|no tests ran)' "../out/$k.txt" | tail -1 | tr '\t' ' ')" >> ../out/result.tsv
  [ "$rc" = 0 ] && rm -f "../out/$k.txt"; true
}
export -f one
xargs -a ../out/mine.txt -P 4 -I{} bash -c 'one {}'
cut -f2 ../out/result.tsv | sort | uniq -c
git -C .. status --short | grep -v '^?? out' > ../out/dirty.txt; head -40 ../out/dirty.txt; true
