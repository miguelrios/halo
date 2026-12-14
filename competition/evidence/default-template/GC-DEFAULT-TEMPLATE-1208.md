# BA4 with the default Hugging Face template

**COMPLETE.** COMPLETE, 1,200 requests, 0 endpoint errors, mean Δ -0.25 pp. Same checkpoint, 400 public items, three per-item sampling seeds, the original four scorers, original 4,096-token limit and vLLM 0.32.0. The HF run removed the chat-template and thinking overrides on the server and client.

| Public suite | Standard BA4 | HF default | Paired difference (pp) | Improved / worsened | Cut off, standard → HF | Endpoint errors, standard → HF |
|---|---:|---:|---:|---:|---:|---:|
| IFEval | 88.00% | 91.00% | +3.00 | 29 / 20 | 1 → 16 | 0 → 0 |
| MMLU | 88.67% | 86.67% | -2.00 | 8 / 14 | 4 → 20 | 0 → 0 |
| GSM8K | 97.33% | 96.00% | -1.33 | 0 / 4 | 0 → 4 | 0 → 0 |
| BFCL | 89.67% | 89.00% | -0.67 | 11 / 13 | 0 → 1 | 0 → 0 |
| Four-suite mean | 90.92% | 90.67% | -0.25 | — | — | — |

The checkpoint's default template SHA-256 was af16f654968d47d09a6c604e00370b12dbc21f76456f59c9e98b82e84d9f6375. In two synthetic rendering checks the default matched explicit thinking-on in 2/2 and thinking-off in 0/2. Sampling temperature was 0.6 and top-p 0.95. The grade treats a response that hits the token cap as a failure. Each category contained 100 items and 300 responses. This comparison measures public-suite sensitivity to the joint template and thinking-mode change. The private grader's template is unknown.

The initial app stopped during registration, before model loading, and recorded zero requests. The retry restored the Python symlink and Modal 1.5.0 runtime used in the historical serving launcher. ADD1 65714635 reserved 20 H100-s for the first attempt and shutdown margin, leaving a retry cap of 3,580 H100-s.

PREREG 7d497920fadc82588b8cd4d9f3ad343b269d556362d43ebec20be575d008f218. The retry used 835.34 H100-s (0.2320 H100-h) and stopped with zero tasks. Output SHA-256 80a1b597091ee9cd5052cdb1db620226b5c35517a82d5f3145ef6d02682c4e07.
