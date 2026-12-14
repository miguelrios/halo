# General check: Qwen/Qwen3.8-27B

spec served, seeds 1,2,3, items 3c060b66095c

| category | items | records | accuracy | item SE | errors | cut off | unparsed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| instruction_following | 100 | 300 | 0.860 | 0.033 | 0 | 0 | 0 |
| knowledge | 100 | 300 | 0.887 | 0.027 | 0 | 6 | 0 |
| math | 100 | 300 | 0.957 | 0.019 | 0 | 1 | 0 |
| tool_use | 100 | 300 | 0.857 | 0.035 | 0 | 0 | 0 |
| - irrelevance | 20 | | 0.550 | | | | |
| - multiple | 20 | | 1.000 | | | | |
| - parallel | 20 | | 0.733 | | | | |
| - simple | 40 | | 1.000 | | | | |
| mean | | | 0.890 | | | | |
