#!/usr/bin/env bash
# Regenerate every result the report uses (all three devs' experiments).
#   eval/run_all.sh                         # offline mock (pipeline check only)
#   NLU=groq:llama-3.1-8b-instant AGENT=groq:llama-3.3-70b-versatile eval/run_all.sh
#   ALT_NLU=ollama:qwen2.5:7b ALT_AGENT=ollama:qwen2.5:7b ...   # second LLM for Task 5a
set -euo pipefail
PY=${PYTHON:-$(command -v python3 || command -v python)}
cd "$(dirname "$0")/.."
NLU=${NLU:-mock}; AGENT=${AGENT:-mock}
M=(--nlu-model "$NLU" --agent-model "$AGENT")
"$PY" -m unittest discover -s tests -t . -q
# suite + prompting variants (Dev A), NLU eval + lifecycle (Dev B)
"$PY" -m eval.run_suite "${M[@]}" --tag suite --quiet
"$PY" -m eval.run_suite "${M[@]}" --tag suite-v1 --prompt-version v1 --quiet
"$PY" -m eval.run_suite "${M[@]}" --tag suite-zeroshot --nlu-mode zero_shot --quiet
"$PY" -m eval.run_suite "${M[@]}" --tag suite-nocache --no-cache --no-fast-path --quiet
"$PY" -m eval.eval_nlu --models "$NLU" ${ALT_NLU:+"$ALT_NLU"}
"$PY" -m eval.lifecycle_trace "${M[@]}" > /dev/null
# agent vs baseline, changing rules (Dev A); failure injection (Dev C)
"$PY" -m eval.eval_agent "${M[@]}"
"$PY" -m eval.eval_failures "${M[@]}"
"$PY" -m eval.rules_challenge "${M[@]}"
# memory, budget, briefing (Dev C)
"$PY" -m eval.eval_memory "${M[@]}"
"$PY" -m eval.eval_budget "${M[@]}"
"$PY" -m eval.eval_quality "${M[@]}"
# second LLM (Task 5a)
if [[ -n "${ALT_AGENT:-}" ]]; then
  "$PY" -m eval.run_suite --nlu-model "${ALT_NLU:-$NLU}" --agent-model "$ALT_AGENT" --tag suite-alt --quiet
fi
SUITE=$(ls -t results | grep -E '^suite_suite-[0-9a-f]{6}\.json$' | head -1 | sed 's/^suite_//; s/\.json$//')
NOCACHE=$(ls -t results/suite_suite-nocache-*.json | head -1 | sed 's/.*suite_//; s/\.json//')
"$PY" -m eval.reply_rating sample --transcript "results/transcript_${SUITE}.jsonl"   # Dev B, Task 7a
if [[ -n "${JUDGE:-}" ]]; then "$PY" -m eval.reply_rating judge --model "$JUDGE"; fi
"$PY" -m eval.reply_rating score || true
"$PY" -m eval.cost_model --run "$SUITE" --compare "$NOCACHE"
"$PY" -m eval.report_tables
