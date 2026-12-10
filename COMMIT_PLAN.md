# Commit plan: Dev B: understanding, LLM clients, prompting, cost, reply quality

Report tasks: 1(d), 2(a-d), 5(a-c), 7(a)

Start after Dev A's pull request is merged into main: clone then, so your files sit on top of it.

Unzip this bundle into the root of your clone (paths already match), then for each step:

```bash
git add <files of the step> && git commit -m "<message>"
```

1. **Settings and LLM clients (providers + offline mock)**
   ```bash
   git add servicemate/config.py servicemate/llm/__init__.py servicemate/llm/base.py servicemate/llm/providers.py servicemate/llm/mock.py
   git commit -m "Settings and LLM clients (providers + offline mock)"
   ```
2. **JSON extraction, schema checks and rule-based parser**
   ```bash
   git add servicemate/validation.py servicemate/nlu_rules.py
   git commit -m "JSON extraction, schema checks and rule-based parser"
   ```
3. **NLU with zero-/few-shot prompts and recovery**
   ```bash
   git add servicemate/nlu.py prompts/nlu_zero_shot.md prompts/nlu_few_shot.md tests/test_nlu.py
   git commit -m "NLU with zero-/few-shot prompts and recovery"
   ```
4. **Reply rendering and respond prompt**
   ```bash
   git add servicemate/render.py prompts/respond.md
   git commit -m "Reply rendering and respond prompt"
   ```
5. **NLU gold set and NLU evaluation**
   ```bash
   git add data/nlu_gold.json eval/eval_nlu.py
   git commit -m "NLU gold set and NLU evaluation"
   ```
6. **Lifecycle trace and cost model**
   ```bash
   git add eval/lifecycle_trace.py eval/cost_model.py
   git commit -m "Lifecycle trace and cost model"
   ```
7. **Reply rating (human + LLM judge)**
   ```bash
   git add eval/reply_rating.py prompts/judge.md
   git commit -m "Reply rating (human + LLM judge)"
   ```

Then `git push -u origin dev-b` and open a pull request to `main`.
