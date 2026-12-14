# General check: Qwen/Qwen3.8-27B

spec served, seeds 1,2,3, items 3c060b66095c

| category | items | records | accuracy | item SE | errors | cut off | unparsed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| instruction_following | 100 | 300 | 0.867 | 0.030 | 0 | 0 | 0 |
| knowledge | 100 | 300 | 0.893 | 0.028 | 0 | 7 | 0 |
| math | 100 | 300 | 0.963 | 0.018 | 0 | 1 | 0 |
| tool_use | 100 | 300 | 0.863 | 0.033 | 0 | 0 | 0 |
| - irrelevance | 20 | | 0.567 | | | | |
| - multiple | 20 | | 1.000 | | | | |
| - parallel | 20 | | 0.750 | | | | |
| - simple | 40 | | 1.000 | | | | |
| mean | | | 0.897 | | | | |
