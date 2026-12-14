We rebuilt SOUP-2 from stock Qwen3.8-27B with the submitted command at commit 0bc5e0d26.
The recipe trained one shared first stage, fit five adapters with seeds 42 through 46 and averaged the five folded models equally.
Before the rebuilt soup was available, we froze the shipped Part B, probe and general-check thresholds and the paired r4 rule.
The r4 rule allowed up to 11 fewer passes than shipped SOUP-2 across 1,152 runs in the same job.
The rebuild passed all four gates, with 1,001 r4 passes against 1,004 for shipped SOUP-2.
