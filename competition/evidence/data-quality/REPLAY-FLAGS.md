# Replay rows for the producer filter

Source `51a0e3b45b701d0b9ab666dc53aead7be1fc9098:recipe/qwen3.8-27b/data/dose3/messages.jsonl`, SHA-256 `3372c052c47e6606f7ed7a86116b4f2a8f4fdd7d19708113c33279075db63510`. Source lines are one-based. These flags are evaluation only.

| Row ID | Line | Reason |
|---|---:|---|
| `replay320/instruction_following/008` | 9 | The request says “less than 250 words.” The target is 250 whitespace words and 250 word tokens. |
| `replay320/instruction_following/018` | 19 | The request says “less than 200 words.” The target is 221 whitespace words and 221 word tokens. |
| `replay320/instruction_following/036` | 37 | The request says “less than 200 words.” The target is 203 whitespace words and 203 word tokens. |
| `replay320/instruction_following/038` | 39 | The request says “no more than 200 words.” The target is 210 whitespace words and 211 word tokens. |
| `replay320/instruction_following/078` | 79 | The request says “no more than 100 words.” The target is 102 whitespace words and 102 word tokens. |
| `replay320/instruction_following/079` | 80 | The request says “less than 150 words.” The target is 155 whitespace words and 158 word tokens. |
| `replay320/instruction_following/081` | 82 | The request says “no more than 400 words.” The target is 435 whitespace words and 435 word tokens. |
| `replay320/instruction_following/116` | 117 | The request says “less than 200 words.” The target is 223 whitespace words and 223 word tokens. |
| `replay320/tool_use/abstention/001` | 202 | The source designates abstention. The target issues 2 tool call(s). |
| `replay320/tool_use/abstention/002` | 203 | The source designates abstention. The target issues 1 tool call(s). |
| `replay320/tool_use/abstention/004` | 205 | The source designates abstention. The target issues 1 tool call(s). |
| `replay320/tool_use/abstention/005` | 206 | The source designates abstention. The target issues 3 tool call(s). |
| `replay320/tool_use/abstention/008` | 209 | The source designates abstention. The target issues 3 tool call(s). |
| `replay320/tool_use/abstention/010` | 211 | The source designates abstention. The target issues 3 tool call(s). |
| `replay320/tool_use/abstention/023` | 224 | The source designates abstention. The target issues 4 tool call(s). |
| `replay320/tool_use/abstention/028` | 229 | The source designates abstention. The target issues 1 tool call(s). |
| `replay320/tool_use/abstention/030` | 231 | The source designates abstention. The target issues 4 tool call(s). It invents four handles for a lookup whose username must already be known. |
| `replay320/tool_use/abstention/035` | 236 | The source designates abstention. The target issues 1 tool call(s). |
| `replay320/tool_use/abstention/036` | 237 | The source designates abstention. The target issues 1 tool call(s). |
| `replay320/tool_use/abstention/037` | 238 | The source designates abstention. The target issues 1 tool call(s). |
| `replay320/tool_use/abstention/038` | 239 | The source designates abstention. The target issues 1 tool call(s). |
| `replay320/tool_use/abstention/039` | 240 | The source designates abstention. The target issues 1 tool call(s). |
