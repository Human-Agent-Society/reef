OUTPUT exactly one fenced json block and nothing else, with these keys:
```json
{
  "instruction": "<the text the agent reads>",
  "environment": {"Dockerfile": "<the image>", "<other file>": "<text>"},
  "tests": {"test.sh": "<the verifier, a POSIX shell script>", "<other file>": "<text>"},
  "solution": {"solve.sh": "<the reference solution, a POSIX shell script>"},
  "hint": "<one to three sentences for the agent: the key strategy, without the answer itself>"
}
```
