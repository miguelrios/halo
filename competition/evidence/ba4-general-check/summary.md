# General check: Qwen/Qwen3.8-27B

spec served, seeds 1,2,3, items 3c060b66095c

| category | items | records | accuracy | item SE | errors | cut off | unparsed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| instruction_following | 100 | 300 | 0.880 | 0.030 | 0 | 1 | 0 |
| knowledge | 100 | 300 | 0.887 | 0.029 | 0 | 4 | 0 |
| math | 100 | 300 | 0.973 | 0.015 | 0 | 0 | 0 |
| tool_use | 100 | 300 | 0.897 | 0.029 | 0 | 0 | 0 |
| - irrelevance | 20 | | 0.617 | | | | |
| - multiple | 20 | | 1.000 | | | | |
| - parallel | 20 | | 0.883 | | | | |
| - simple | 40 | | 0.992 | | | | |
| mean | | | 0.909 | | | | |
