#!/bin/bash
# Run the GPT-6.2-Sol reference judge (Codex CLI) on every unanswered batch of a judge set, 8 at a time.
# Usage: bash run_sol_judge.sh <SET> <PROMPT_FILE>      e.g.  bash run_sol_judge.sh C JUDGE_PROMPT.md
SET=$1; PROMPT=$2
D="$(cd "$(dirname "$0")/.." && pwd)"
export CODEX="$USERPROFILE/.vscode/extensions/openai.chatgpt-26.1120.50957-win32-x64/bin/windows-x86_64/codex.exe"
export D PROMPT
one() {
  B="$1"; OUT="${B%.json}.out.json"; LOG="${B%.json}.log"
  [ -s "$OUT" ] && { echo "skip $(basename "$B") (answered)"; return; }
  printf 'You are a reference judge in a research study. Read exactly two files and nothing else:\n1. The instructions: %s\n2. The rows to judge: %s\nDo not open any other file (in particular nothing under %s other than these two), do not search the web, and do not modify anything. Follow the instructions exactly and reply with ONLY the JSON array described in the Output section, covering every row in the batch file exactly once.\n' "$D/protocol/$PROMPT" "$B" "$D" \
    | "$CODEX" exec --skip-git-repo-check -m gpt-6.2-sol -s read-only --output-last-message "$OUT" - > "$LOG" 2>&1
  if [ -s "$OUT" ]; then echo "done $(basename "$B"): $(wc -c < "$OUT") bytes"; else echo "FAILED $(basename "$B"): $(tail -c 300 "$LOG")"; fi
}
export -f one
ls "$D/reference_labels/judges/${SET}_gpt"/batch_[0-9][0-9].json | xargs -P 8 -I{} bash -c 'one "{}"'
echo "== $SET: $(ls "$D/reference_labels/judges/${SET}_gpt"/batch_[0-9][0-9].out.json 2>/dev/null | wc -l) of $(ls "$D/reference_labels/judges/${SET}_gpt"/batch_[0-9][0-9].json | wc -l) batches answered"
