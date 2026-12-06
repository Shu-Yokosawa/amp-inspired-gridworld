# Issue #4: LLM recovery in the same episode

Python 3.10+, standard library only. No Apple AMP1 implementation or assets are used.
This is a 2D test of asking a model again after an observed execution failure,
not a reproduction of AMP1, a real-robot test, or an advantage claim over BFS.

## No-key checks

```sh
python3 -B -m unittest discover -s tests -v
python3 -B demo_issue4.py --baseline-only --board both
```

Both boards start with the same straight pick-and-deliver plan. After preview,
a new obstacle at (3,2) stops execution at (2,2) while holding the box.
Board A requires crossing the wall at y=1; board B requires y=3. With no replan,
the box stays held at the stop; BFS should deliver on both boards. Tests use
scripted model replies to verify the loop, not to claim live model recovery.

## Explicit live run

Set `OPENAI_API_KEY` in your local environment without putting it in a command
argument, the repository or a shared chat. Choose an available Chat Completions
model ID ([OpenAI API reference](https://developers.openai.com/api/reference/python/resources/chat/subresources/completions/methods/create)).
The run makes chargeable requests to OpenAI; baseline mode does not.

```sh
python3 -B demo_issue4.py --model YOUR_MODEL_ID --board A --timeout 20 > issue4-live.jsonl
```

Use `--board both` for the opposing route check. Each board can make at most
three model calls, with no transport retries and a per-call wall timeout.
Each call requests at most 512 completion tokens. A request that times out
locally may have already reached the provider. Keep the API key in the host
adapter and its HTTPS worker; the gridworld processes only parsed actions.
The commands are interpreted by the existing restricted harness, never
executed as Python. Before executing, the same preview system checks legality
and requires a full delivery plan with the only drop at the goal. Rejected
plans cannot move the simulator; model failures do not fall back to BFS.

The JSONL includes the initial preview and stop, per-attempt observations,
parsed commands, preview/execution, final box state and call times (including
network and worker overhead). The CLI exits 1 if a live run produced zero
recoveries. The denominator is actual initial obstacle stops, not API calls.
Successful recovery requires that the same world deliver the box at the goal
after the stop. The smoke milestone is one *live* LLM recovery; the mock suite
does not satisfy it. No credentials or raw provider errors are logged.
