#!/bin/bash
# Unified Selfplay Cycle Script
# Runs batches on Vast.ai (JSONL only) and AWS (lean DB), copies them to Lambda
#
# The games always stay on the computer that played them, also after a copy. An instance
# with less than MIN_FREE_GB of free space gets no new batch, so somebody has to look then.
#
# Needs bash 4 or newer.
# Usage: ./selfplay_cycle.sh [--cycles 100] [--vast-games 30] [--aws-games 200]

set -eo pipefail

# Configuration
VAST_GAMES_PER_BATCH=${VAST_GAMES_PER_BATCH:-30}   # Small batches for Vast (16GB disk)
AWS_GAMES_PER_BATCH=${AWS_GAMES_PER_BATCH:-200}    # Larger batches for AWS (~78GB disk)
MIN_FREE_GB=${MIN_FREE_GB:-2}
CYCLES=${CYCLES:-100}
LAMBDA_HOST="lambda-gpu"
LAMBDA_DATA_DIR=${LAMBDA_DATA_DIR:-/home/ubuntu/ringrift/ai-service/data/collected}

# Instance configurations
declare -A INSTANCES=(
    # Vast.ai instances (JSONL only, no DB)
    ["vast4x5090"]="ssh -o ConnectTimeout=15 -o StrictHostKeyChecking=accept-new -p 14133 root@ssh3.vast.ai"
    ["vast2x5090"]="ssh -o ConnectTimeout=15 -o StrictHostKeyChecking=accept-new -p 14861 root@ssh6.vast.ai"
    ["vast3090"]="ssh -o ConnectTimeout=15 -o StrictHostKeyChecking=accept-new -p 15093 root@ssh7.vast.ai"
    # AWS instances (lean DB recording)
    ["aws_staging"]="ssh ringrift-staging"
    ["aws_extra"]="ssh ringrift-selfplay-extra"
)

declare -A WORKERS=(
    ["vast4x5090"]=12
    ["vast2x5090"]=8
    ["vast3090"]=8
    ["aws_staging"]=1
    ["aws_extra"]=1
)

declare -A INSTANCE_TYPE=(
    ["vast4x5090"]="vast"
    ["vast2x5090"]="vast"
    ["vast3090"]="vast"
    ["aws_staging"]="aws"
    ["aws_extra"]="aws"
)

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --cycles) CYCLES="$2"; shift 2 ;;
        --vast-games) VAST_GAMES_PER_BATCH="$2"; shift 2 ;;
        --aws-games) AWS_GAMES_PER_BATCH="$2"; shift 2 ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

echo "=== Unified Selfplay Cycle ==="
echo "Vast.ai games per worker: $VAST_GAMES_PER_BATCH"
echo "AWS games per worker: $AWS_GAMES_PER_BATCH"
echo "Cycles: $CYCLES"
echo "Lambda host: $LAMBDA_HOST"
echo ""

# Ensure Lambda collection directory exists
ssh $LAMBDA_HOST "mkdir -p $LAMBDA_DATA_DIR/jsonl $LAMBDA_DATA_DIR/db"

log() {
    echo "[$(date '+%H:%M:%S')] $1"
}

# True if the instance answers and has enough free space for another batch
has_space() {
    local name=$1
    local free
    free=$(${INSTANCES[$name]} "df -Pk ~/ringrift/ai-service | awk 'NR == 2 { print int(\$4 / 1048576) }'") || free=""
    if ! [[ "$free" =~ ^[0-9]+$ ]]; then
        log "$name: can't read the free space, no new batch"
        return 1
    fi
    if [ "$free" -lt "$MIN_FREE_GB" ]; then
        log "$name: only $free GB free (needs $MIN_FREE_GB), no new batch. The games there are kept."
        return 1
    fi
}

run_vast_batch() {
    local name=$1
    local batch=$2
    local cycle=$3
    local ssh_cmd="${INSTANCES[$name]}"
    local workers="${WORKERS[$name]}"
    local base_seed=$((1000000 + cycle * 10000 + RANDOM % 1000))

    log "Starting Vast batch on $name ($workers workers, $VAST_GAMES_PER_BATCH games each)"

    $ssh_cmd "
        cd ~/ringrift/ai-service || exit 1
        source venv/bin/activate 2>/dev/null || true
        mkdir -p logs/selfplay

        # Start workers
        for i in \$(seq 1 $workers); do
            python3 scripts/run_self_play_soak.py \\
                --num-games $VAST_GAMES_PER_BATCH \\
                --board-type square8 \\
                --engine-mode descent-only \\
                --num-players 2 \\
                --max-moves 500 \\
                --seed \$((${base_seed} + i)) \\
                --log-jsonl logs/selfplay/${batch}_\${i}.jsonl \\
                --no-record-db \\
                --include-training-data \\
                >> logs/selfplay/batch.log 2>&1 &
        done

        wait
        echo 'done'
        wc -l logs/selfplay/${batch}_*.jsonl 2>/dev/null | tail -1 || echo '0 games'
    " 2>&1
}

run_aws_batch() {
    local name=$1
    local batch=$2
    local cycle=$3
    local ssh_cmd="${INSTANCES[$name]}"
    local base_seed=$((2000000 + cycle * 10000 + RANDOM % 1000))

    log "Starting AWS batch on $name ($AWS_GAMES_PER_BATCH games, lean DB)"

    $ssh_cmd "
        cd ~/ringrift/ai-service || exit 1
        source venv/bin/activate 2>/dev/null || true
        mkdir -p logs/selfplay data/games

        # Run selfplay with lean DB
        python3 scripts/run_self_play_soak.py \\
            --num-games $AWS_GAMES_PER_BATCH \\
            --board-type square8 \\
            --engine-mode descent-only \\
            --num-players 2 \\
            --max-moves 500 \\
            --seed ${base_seed} \\
            --log-jsonl logs/selfplay/${batch}_1.jsonl \\
            --record-db data/games/${batch}_1.db \\
            --lean-db \\
            >> logs/selfplay/batch.log 2>&1

        echo 'done'
        ls -lh data/games/${batch}_1.db 2>/dev/null || echo 'No DB'
        wc -l logs/selfplay/${batch}_1.jsonl 2>/dev/null || echo '0 games'
    " 2>&1
}

# Copy this batch's files from one folder of an instance to Lambda. The instance keeps them,
# and an existing file on Lambda is never replaced. An instance is a rented computer, so its
# archive is unpacked in a new folder of its own, and only complete plain files with the
# expected names leave that folder.
copy_to_lambda() {
    local name=$1
    local files=$2   # For example logs/selfplay/batch_x_*.jsonl
    local target=$3  # jsonl or db
    local ssh_cmd="${INSTANCES[$name]}"

    if ! $ssh_cmd "cd ~/ringrift/ai-service && ls $files >/dev/null 2>&1"; then
        log "No $target files of this batch found on $name"
        return 1
    fi
    if $ssh_cmd "cd ~/ringrift/ai-service && tar czf - $files" |
        ssh $LAMBDA_HOST "
            new=\$(mktemp -d $LAMBDA_DATA_DIR/.incoming.XXXXXX) || exit 1
            trap 'rm -rf \"\$new\"' EXIT
            tar xzf - -C \"\$new\" || exit 1
            expected() { find \"\$new\" -type f -name '${files##*/}'; }
            [ -n \"\$(expected)\" ] || exit 1
            find \"\$new\" -type f -name '${files##*/}' -exec mv -n {} $LAMBDA_DATA_DIR/$target/ \;
            [ -z \"\$(expected)\" ]
        "; then
        log "Copied $target files from $name to Lambda"
    else
        log "ERROR: copying $target files from $name failed. They are kept on $name."
        return 1
    fi
}

# Main loop
failures=0
for cycle in $(seq 1 $CYCLES); do
    echo ""
    echo "=========================================="
    echo "CYCLE $cycle / $CYCLES - $(date)"
    echo "=========================================="

    # Every file name is used only once, so no cycle or instance can replace another's games
    run_id="$(date '+%Y%m%d_%H%M%S')_$$_$cycle"

    # Run batches on all instances in parallel
    pids=()
    started=()
    for name in "${!INSTANCES[@]}"; do
        has_space "$name" || continue
        started+=("$name")
        if [ "${INSTANCE_TYPE[$name]}" = "vast" ]; then
            run_vast_batch "$name" "batch_${name}_${run_id}" $cycle &
        else
            run_aws_batch "$name" "batch_${name}_${run_id}" $cycle &
        fi
        pids+=($!)
    done

    if [ ${#started[@]} -eq 0 ]; then
        log "ERROR: no instance can take a batch, stopping"
        exit 1
    fi

    # Wait for all batches
    for pid in "${pids[@]}"; do
        wait $pid 2>/dev/null || true
    done

    log "All batches complete, copying data..."

    for name in "${started[@]}"; do
        batch="batch_${name}_${run_id}"
        copy_to_lambda "$name" "logs/selfplay/${batch}_*.jsonl" jsonl || failures=$((failures + 1))
        if [ "${INSTANCE_TYPE[$name]}" = "aws" ]; then
            copy_to_lambda "$name" "data/games/${batch}_*.db*" db || failures=$((failures + 1))
        fi
    done

    # Show Lambda stats
    echo ""
    ssh $LAMBDA_HOST "
        echo 'Lambda collected data:'
        echo -n 'JSONL files: ' && ls $LAMBDA_DATA_DIR/jsonl/*.jsonl 2>/dev/null | wc -l
        echo -n 'DB files: ' && ls $LAMBDA_DATA_DIR/db/*.db 2>/dev/null | wc -l
        echo -n 'Total JSONL size: ' && du -sh $LAMBDA_DATA_DIR/jsonl 2>/dev/null | cut -f1
        echo -n 'Total DB size: ' && du -sh $LAMBDA_DATA_DIR/db 2>/dev/null | cut -f1
    " || true

    log "Cycle $cycle complete"
done

echo ""
echo "=== All cycles complete ==="
echo "Data collected on Lambda at: $LAMBDA_DATA_DIR"
if [ "$failures" -gt 0 ]; then
    echo "ERROR: $failures copies failed or found no files, see above"
    exit 1
fi
