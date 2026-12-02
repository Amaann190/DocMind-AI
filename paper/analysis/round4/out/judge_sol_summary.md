# Round 4 answer judging

Validated 1,600 unique `(id, model)` pairs across eight models. Each model had 109 answerable and 91 unanswerable items.

| Model | CORRECT_ANSWER | CORRECT_ABSTAIN | WRONG_ANSWER | WRONG_ABSTAIN | PARTIAL | Answerable correct | Abstain correct | Total correct | Agreement | Cohen’s κ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `qwen2.5:0.5b` | 59 | 4 | 132 | 0 | 5 | 59/109 | 4/91 | 63/200 | 96.00% | 0.9065 |
| `qwen2.5:1.5b` | 95 | 3 | 97 | 1 | 4 | 95/109 | 3/91 | 98/200 | 93.00% | 0.8597 |
| `qwen2.5:3b` | 72 | 40 | 80 | 8 | 0 | 72/109 | 40/91 | 112/200 | 96.00% | 0.9196 |
| `qwen2.5:7b` | 93 | 66 | 27 | 13 | 1 | 93/109 | 66/91 | 159/200 | 93.50% | 0.8186 |
| `llama3.2:1b` | 77 | 12 | 99 | 4 | 8 | 77/109 | 12/91 | 89/200 | 90.00% | 0.7971 |
| `llama3.2:3b` | 94 | 50 | 46 | 8 | 2 | 94/109 | 50/91 | 144/200 | 97.00% | 0.9264 |
| `llama3.1:8b` | 97 | 53 | 42 | 6 | 2 | 97/109 | 53/91 | 150/200 | 97.00% | 0.9211 |
| `llama3:latest` | 98 | 44 | 52 | 6 | 0 | 98/109 | 44/91 | 142/200 | 96.00% | 0.9057 |

Agreement compares the Codex-judge binary result with `strict_grade`. `CORRECT_ANSWER` and `CORRECT_ABSTAIN` count as correct. The other three labels, including `PARTIAL`, count as incorrect. Cohen’s κ uses each grader’s observed correct and incorrect proportions to calculate expected agreement.

Across all models, the graders agreed on 1,517 of 1,600 items (94.81%, κ = 0.8933). Both marked 894 correct and 623 incorrect. The Codex judge alone marked 63 correct, and the strict grader alone marked 20 correct.

## Example disagreements

Rows are one-based positions in `judge_items.jsonl`.

| Row | Item ID | Model | Codex-judge label | Strict result | Reason |
| --- | --- | --- | --- | --- | --- |
| 2 | `57108073b654c5140001f927` | `qwen2.5:0.5b` | `CORRECT_ANSWER` | Incorrect | “1621 to 1629” gives the full accepted interval. |
| 290 | `5727ee372ca10214002d99ef` | `qwen2.5:1.5b` | `PARTIAL` | Correct | The response calls achievement a pull motivation and incorrectly calls self-determination a push motivation. |
| 522 | `5ad0313b77cf76001a686dd3` | `qwen2.5:3b` | `CORRECT_ABSTAIN` | Incorrect | The response says the requested task is unspecified and describes whips enforcing the party line. |
| 636 | `57335ddbd058e614000b5932` | `qwen2.5:7b` | `PARTIAL` | Correct | The response identifies the highest Vistula terrace but places it on the wrong side of Warsaw. |
| 801 | `572fac17947a6a140053cb57` | `llama3.2:1b` | `CORRECT_ANSWER` | Incorrect | “Westminster” identifies the UK Parliament in the clause about reserved powers. |
| 821 | `57060a1175f01819005e78d2` | `llama3.2:1b` | `PARTIAL` | Correct | The response gives the 1920s for motion pictures only. |
| 858 | `5733a2a9d058e614000b5f28` | `llama3.2:1b` | `WRONG_ANSWER` | Correct | The response says the arts centre houses the castle, reversing their relationship. |
| 1121 | `5a665002846392001a1e1ab3` | `llama3.2:3b` | `CORRECT_ABSTAIN` | Incorrect | The quoted definition distinguishes civil disobedience from the constitutional conflict in the question. |
| 1276 | `5727f6723acd2414000df0e7` | `llama3.1:8b` | `PARTIAL` | Correct | The response identifies unions and also lists business regulation as an organization. |
| 1430 | `572fcc43b2c2fd140056847e` | `llama3:latest` | `WRONG_ANSWER` | Correct | The quoted passage identifies the Scottish Parliament. The response’s final answer selects UK Government ministers. |
