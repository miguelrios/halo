# Official v2 training-file verification

| File | Verdict | Evidence |
|---|---|---|
| DOSE3 v2 | OK on the replay and script checks | All 201 retained replay records match the v1 census. All 76 gated scripts match previously verified v1 scripts. |
| Brier v2 | CONCERN on decisions | All 277 retention records equal DOSE3 v2, in the same order. The 594 decision rows, including 196 intended unclear, have the same digest as the independently reviewed corpus. |

At producer commit `54c7dceab308acee202330105e02d5eaad426d59`, the v2 SFT digest is `acef93dfdb79106b63522f54235bc737df90ab01212b0c6bf65bf82380eb93a0` and the Brier digest is `4cceb4a07082ef81aa0b0822cc60c3961cf5d2a49a9ff7be2af749a162c19622`. Zero of the 57 v1 exclusion IDs occur in either file. The unchanged decision digest is `3d337ce9e84d75f25e8a6c1320d386794d5f6d65224a2077d01376bf5cd50569`, covering 2,415 rotations. The existing independent sample agreed on 274/300 overall and 102/120 intended unclear. Those observations apply directly to the identical decision bytes.

The broader 1,191-row source label table has its own sample and verdict. Review results are evaluation only. [Verification receipt](REPLAY-V2-APPLICATION.json)
