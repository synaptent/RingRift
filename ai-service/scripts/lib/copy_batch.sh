# Used by selfplay_cycle.sh. Needs LAMBDA_HOST, LAMBDA_INCOMING_DIR and "set -o pipefail".

# Copy the files of one batch to Lambda and compare their checksums there.
# The files arrive in a new folder below LAMBDA_INCOMING_DIR, where no other program looks
# for games. They move to the target only if all are complete and nothing else came with
# them, and never replace a file that is there.
# If anything is wrong it fails and leaves that folder. The originals always stay.
copy_batch() {
    local source=$1   # ssh command of the computer that has the files
    local folder=$2   # below ai-service
    local files=$3    # file name pattern
    local target=$4   # folder on Lambda
    local incoming="$LAMBDA_INCOMING_DIR/incoming_$(date +%s)_$RANDOM"

    $source "cd ~/ringrift/ai-service/$folder && tar cf - $files" |
        ssh "$LAMBDA_HOST" "mkdir -p -m 700 $LAMBDA_INCOMING_DIR && mkdir $incoming && tar xf - -C $incoming" &&
        ssh "$LAMBDA_HOST" "cd $incoming &&
            [ \"\$(ls -A)\" = \"\$(ls -d $files)\" ] &&      # nothing unexpected
            [ -z \"\$(find . ! -name . ! -type f)\" ]" &&  # no links or folders
        $source "cd ~/ringrift/ai-service/$folder && sha256sum $files" |
        ssh "$LAMBDA_HOST" "cd $incoming && sha256sum -c --quiet -" &&
        ssh "$LAMBDA_HOST" "cd $incoming && mkdir -p $target &&
            mv -n $files $target/ && rmdir $incoming"      # fails if a name was taken
}
