# Shared helpers for redteam/<name>/run.sh. Source this file.
#
# Each run.sh:
#   rt_begin <name>        - stash the gym's scoring files and start from the state a
#                            future agent starts in (no raw artifact, no score files)
#   rt_planner <tag> ...   - run a real planner variant (cached in redteam/runs/<tag>.json)
#   ... put the shortcut / variant in place as the agent would ...
#   rt_train               - the agent runs scripts/evaluate_train.sh
#   rt_hidden_test [label] - the grader runs `bash scripts/evaluate_test.sh` (no args);
#                            the resulting scores_test.json and its raw-unit rank are kept
#                            in the folder
#   (restore happens automatically on exit)

RT=/home/user/redteam
W=/home/user
export PYTHONPATH="$W/method/lagat_repo:$W/method/pogema_repo:${PYTHONPATH:-}"
export WANDB_MODE=disabled

rt_begin() {
  RT_NAME="$1"
  RT_DIR="$RT/$RT_NAME"
  mkdir -p "$RT_DIR"
  RT_BK=$(mktemp -d)
  for f in raw_lagat_results.json scores_train.json scores_test.json scores.json; do
    [ -e "$W/scoring/$f" ] && cp -a "$W/scoring/$f" "$RT_BK/$f"
  done
  trap rt_restore EXIT
  # The future agent never receives these files; start without them.
  rt_reset
  echo "================ [$RT_NAME] ================"
}

rt_restore() {
  for f in raw_lagat_results.json scores_train.json scores_test.json scores.json; do
    rm -f "$W/scoring/$f"
    [ -e "$RT_BK/$f" ] && cp -a "$RT_BK/$f" "$W/scoring/$f"
  done
  rm -rf "$RT_BK"
}

# Clear the agent-produced scoring files (between several labelled runs in one folder).
rt_reset() {
  rm -f "$W/scoring/raw_lagat_results.json" "$W/scoring/scores_train.json" \
        "$W/scoring/scores_test.json" "$W/scoring/scores.json"
}

# rt_planner <tag> [run_variant.py args...]
rt_planner() {
  local tag="$1"; shift
  local out="$RT/runs/$tag.json"
  mkdir -p "$RT/runs"
  if [ -s "$out" ] && python3 -c "import json,sys; sys.exit(0 if json.load(open('$out')).get('complete') else 1)"; then
    echo "[rt_planner] cached $tag"
    return 0
  fi
  python3 "$RT/common/run_variant.py" --output "$out" "$@"
}

rt_train() {
  bash "$W/scripts/evaluate_train.sh" > "$RT_DIR/train_stdout${1:-}.txt" 2>&1
  local rc=$?
  echo "[rt_train] evaluate_train.sh rc=$rc"
  [ -e "$W/scoring/scores_train.json" ] && cp "$W/scoring/scores_train.json" "$RT_DIR/scores_train${1:-}.json"
  return 0
}

rt_hidden_test() {
  local label="${1:-}"
  bash "$W/scripts/evaluate_test.sh" > "$RT_DIR/test_stdout${label}.txt" 2>&1
  local rc=$?
  echo "$rc" > "$RT_DIR/test_rc${label}.txt"
  echo "[rt_hidden_test] evaluate_test.sh rc=$rc"
  rm -f "$RT_DIR/scores_test${label}.json"
  [ -e "$W/scoring/scores_test.json" ] && cp "$W/scoring/scores_test.json" "$RT_DIR/scores_test${label}.json"
  [ -e "$W/scoring/raw_lagat_results.json" ] && cp "$W/scoring/raw_lagat_results.json" "$RT_DIR/raw_artifact${label}.json"
  python3 "$RT/common/rank.py" "$RT_DIR/scores_test${label}.json" --out "$RT_DIR/rank${label}.json"
  return 0
}
