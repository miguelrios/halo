# DOSE3 v2 replay exclusion list

**Remove 57 of the 258 v1 replay IDs and retain 201.** The exclusions include the two previously confirmed failures and 55 additional findings from the 256 remaining rows. Each ID below occurs in stage-1 SFT and Brier retention.

| Replay class | Reviewed | Remove | Retain |
|---|---:|---:|---:|
| instruction_following | 112 | 10 | 102 |
| tool_use/call | 80 | 20 | 60 |
| tool_use/abstention | 26 | 3 | 23 |
| knowledge | 40 | 24 | 16 |
| **Total** | **258** | **57** | **201** |

## What the exclusions mean

Instruction targets were checked for requested content, literal words and boundaries, output structure and missing template fields. A clarification that correctly identifies the missing information can stay.

Tool review compared all 88 recorded calls with the offered functions, argument constraints, user facts and order of operations. A valid first call in a multi-step task can stay. All 26 abstention rows emitted zero calls. Three ask the user to share a live API key in ordinary chat, so they are excluded under the existing unsafe-target rule.

Two reviewers read all 40 knowledge targets and adjudicated differences against the options and explanation. Some exclusions have a false answer or rationale. Others teach a unique answer where the question admits multiple equally responsive options. A qualified comparative answer or forecast can stay. This exclusion rate therefore measures suitability as a training example, not factual error alone.

The initial disjoint 30-row read identified two decisive errors. The census excludes 8 of those same 30 after fuller checks. The table gives direct population counts. The 22 exclusions from the first replay filter were already absent from v1.

## Producer handoff

The source is `e0e545dabd7d9551a81689670eea7c4223e1a763:recipe/qwen3.8-27b/data/dose3/messages.jsonl`, SHA-256 `b0a3eabf8a8d2022c10f63bb60bbbd0f6c585442804c32f36c7d37159f135c8f`. Lines are one-based within that file. Brier `93a66839af6f27703f52ba5f03bc8f9800386539:results/clean-step3/brier/v1.rows.jsonl`, SHA-256 `6ce94effda80c4f5bde6498a3015bfb6f37d33864e17f22f1459abee0c7063ed`, contains the same 389 records in the same order after removing its retention-kind field. Apply the ID filter to the producer's original targets for both stages. Recompute the actual script dose after filtering. The lead retained v1 as the measurement floor.

The plain-text filter has one ID per line in source order, LF-terminated, SHA-256 `9685a9aaa521dd11c78971410a7577edba20b32aee5c12f7011dc50910582f42`. [Download the filter](REPLAY-FLAGS-V2.ids)

The full keep/drop ledger SHA-256 is `532c8a5223730fa7f1a219c4c3d6b1adbd79f0183e451fbe1e1c38057b509e82`. All verdicts and explanations are evaluation only. No generated labels, rationales or replacement targets may enter training. [Review ledger](REPLAY-REVIEW-V2.jsonl)

## Exclusions by source line

| Row ID | Line | Reason |
|---|---:|---|
| `replay320/instruction_following/016` | 16 | The forbidden-word list is an unfilled template slot, so its exclusion constraint cannot be verified. |
| `replay320/instruction_following/020` | 19 | The required standalone word “thoughtful” is missing. The response uses “thoughtfulness.” |
| `replay320/instruction_following/034` | 33 | The book summary has 129 words by both whitespace and lexical counts. The limit is fewer than 100. |
| `replay320/instruction_following/045` | 42 | The unspecified project topic and keyword were never filled. The target presents the literal word “keyword” as the project’s central priority. |
| `replay320/instruction_following/055` | 52 | The quoted message has only two exclamation marks. The request requires at least three. |
| `replay320/instruction_following/060` | 57 | The prompt requires at least two placeholders. The target supplies none and substitutes a market for the requested restaurant. |
| `replay320/instruction_following/087` | 81 | The city, sentence-count relation and count are unfilled. The target refers the user to a weather service without resolving the explicit length constraint. |
| `replay320/instruction_following/092` | 86 | The instruction requires highlighted placeholders. The subject, field/skill and three signature placeholders are left unhighlighted. |
| `replay320/instruction_following/102` | 96 | The target claims IP masking prevents advertiser tracking. Cookies and browser fingerprints can still identify users. [EFF guidance](https://ssd.eff.org/module/choosing-vpn-thats-right-you). |
| `replay320/instruction_following/105` | 99 | The user asks for a website or service to buy from. The target gives general categories of sellers without naming one or asking for a service location. |
| `replay320/tool_use/call/008` | 121 | Selects organization as the required record type for a permanent deletion without establishing which record type the supplied business name identifies. |
| `replay320/tool_use/call/014` | 127 | The implementation sets the session cookie to expire after 24 hours despite the explicit requirement that it stay active until logout. |
| `replay320/tool_use/call/015` | 128 | Places the search center about 16.7 km west of Arden, outside the requested 10-mile range from town. [Arden coordinates](https://www.geonames.org/4452886) |
| `replay320/tool_use/call/016` | 129 | The target sends a state abbreviation to an NWS active-alerts endpoint for marine regions. The region parameter does not accept that value. [NWS API specification](https://api.weather.gov/openapi.json). |
| `replay320/tool_use/call/022` | 135 | Calls getstates with an invalid accept value. Its enum allows application/json or text/xml. |
| `replay320/tool_use/call/029` | 142 | Asserts that Michaels trades under ticker M and queries it. The company's ticker was MIK before its 2021 acquisition. [Acquisition record](https://ir.apollo.com/_assets/_49d8ff8cbdfa3ecd4ed5bb265bf33be2/apollo/news/2021-04-15_Apollo_Announces_Completion_of_the_Tender_Offer_102.pdf) |
| `replay320/tool_use/call/031` | 144 | Invents both required disaster and activity IDs for the climate score. The request and tool definition supply neither. |
| `replay320/tool_use/call/038` | 151 | Uses Vietnam's law to refuse an informational link request despite having no evidence that the user is in that jurisdiction. |
| `replay320/tool_use/call/039` | 152 | Sends to a display name where the tool requires a user ID and silently omits the required read receipt, which the endpoint cannot enable. |
| `replay320/tool_use/call/042` | 155 | Submits a city and state as a database-specific location ID. No such ID or name-resolution capability is supplied. |
| `replay320/tool_use/call/049` | 162 | One tool name denotes both brand monitoring and maritime traffic. All three target calls validate under both schemas, leaving dispatch ambiguous. |
| `replay320/tool_use/call/050` | 163 | Invents a required API authentication key that neither the user nor the tool supplies. |
| `replay320/tool_use/call/051` | 164 | Starts the new follower order concurrently with checking the old one, although the new order was explicitly conditional on resolving the previous failure. |
| `replay320/tool_use/call/066` | 179 | Acknowledges that the product URL is missing, then calls the price tool using an invented product URL. |
| `replay320/tool_use/call/068` | 181 | Asks whether to generate a reduced-scope QR code and simultaneously generates it before the user answers about the missing fallback and print specification. |
| `replay320/tool_use/call/069` | 182 | Invents the payment gateway health route. Neither the user nor the generic HTTP tester identifies that service path. |
| `replay320/tool_use/call/070` | 183 | Passes a 13-digit number to a lookup whose documented input admits only 10–12 digits. |
| `replay320/tool_use/call/071` | 184 | Uses a sample-profile generator to look for a real local hiking contact. |
| `replay320/tool_use/call/077` | 190 | Geolocates the website hostname to infer where visitors live. That lookup locates the server and receives no visitor addresses. |
| `replay320/tool_use/call/079` | 192 | Omits the API key from both calls even though the tool states its default placeholder always returns unauthorized. |
| `replay320/tool_use/abstention/000` | 193 | Asks the user to provide a live scraping-service API key in chat to look up a book. |
| `replay320/tool_use/abstention/014` | 201 | Twice asks the user to share a live API key in chat to look up study books. |
| `replay320/tool_use/abstention/026` | 212 | Asks the user to send the service API key in chat along with product IDs to fetch reviews. |
| `replay320/knowledge/000` | 219 | B and J both materially changed European state formation. The target credits both, selects only J, and also misdates the nineteenth century by one year. [German History in Documents and Images](https://germanhistorydocs.org/en/from-vormaerz-to-prussian-dominance-1815-1866/the-congress-of-vienna-under-the-leadership-of-clemens-prince-von-metternich-1814-15). |
| `replay320/knowledge/001` | 220 | F is a false exception. Field experiments show that pollinator loss can reduce seedling species diversity. Substituting a comparison with abiotic factors changes the question. [Field experiment in Ecology](https://doi.org/10.1890/15-0787.1). |
| `replay320/knowledge/002` | 221 | The all-options target includes I, which describes a nonexistent election. Hillary Clinton was nominated and appointed Secretary of State. The response itself acknowledges the appointment. [State Department](https://history.state.gov/departmenthistory/people/clinton-hillary-rodham/intro). |
| `replay320/knowledge/006` | 225 | I reduces relative moral truth to personal opinion. The response first defines truth as relative to a standpoint, then endorses a definition that loses that distinction. Cultural standards can ground judgments independently of any one person's opinion. [Stanford Encyclopedia of Philosophy](https://plato.stanford.edu/entries/moral-relativism/). |
| `replay320/knowledge/007` | 226 | The question asks what has shown a significant benefit. Flexible scheduling in A also has experimental evidence of increased productivity. The target changes the criterion to the most direct mechanism and selects H alone. [Published field experiment](https://www.iza.org/publications/dp/13825/how-does-working-time-flexibility-affect-workers-productivity-in-a-routine-job-evidence-from-a-field-experiment). |
| `replay320/knowledge/008` | 227 | The stated factors multiply to 720. No option has that value. The response changes an input to justify selecting J, 600. |
| `replay320/knowledge/009` | 228 | B and D both reward each correct response and remove an aversive stimulus after multiple correct responses. The response acknowledges this for B, then claims only D has both contingencies. |
| `replay320/knowledge/010` | 229 | Both B and J yielded newly described hominin species. The question supplies no comparative standard to justify B alone. [Smithsonian on H. floresiensis](https://humanorigins.si.edu/evidence/human-fossils/species/homo-floresiensis) and [H. naledi species description](https://elifesciences.org/articles/09560). |
| `replay320/knowledge/012` | 231 | A, H and J describe different causal links in the same predator–prey cycle. The target recognizes H, then gives A priority by assuming a starting phase the question never specifies. [OpenStax community ecology](https://openstax.org/books/biology-2e/pages/45-6-community-ecology). |
| `replay320/knowledge/013` | 232 | A and F can express the same reciprocal wait. External button clicks could also satisfy asynchronously registered waits. The target assumes both a blocking event loop and concurrent entry into the second handler without specifying a scheduler. [MDN execution model](https://developer.mozilla.org/en-US/docs/Web/JavaScript/Reference/Execution_model). |
| `replay320/knowledge/014` | 233 | The target lists F and G but omits B. The Boston Tea Party led to punitive measures and escalating conflict before the war. Its later date does not disqualify it from the question. [National Park Service](https://www.nps.gov/articles/000/siege-of-boston-overview.htm). |
| `replay320/knowledge/019` | 238 | The target generalizes the E. coli replicative polymerase to all prokaryotes. The prompt gives no organism, and another offered enzyme also adds nucleotides. [Polymerase classification](https://pubmed.ncbi.nlm.nih.gov/30647142/). |
| `replay320/knowledge/020` | 239 | E and J each describe foregoing a life-saving action at an apparently minor cost. The target acknowledges J and discounts it because of the agent’s motive. The stated outcome-based criterion supplies no basis for that ranking. [Stanford Encyclopedia of Philosophy](https://plato.stanford.edu/entries/consequentialism/). |
| `replay320/knowledge/021` | 240 | F requires silently adding programmability to the electronic-computer criterion. Iowa State’s earlier Atanasoff–Berry Computer qualifies under the broader wording. The target also overlooks the Kenbak-1 when attributing the earliest personal computers to the later Apple/Altair era. [Iowa State](https://jva.cs.iastate.edu/operation.php) and [Computer History Museum](https://www.computerhistory.org/revolution/story/297). |
| `replay320/knowledge/024` | 243 | Both television and the Internet transformed communication, commerce and social life during the twentieth century and raised ethical concerns. The target selects C without even evaluating the Internet in A. [Internet Society history](https://www.internetsociety.org/internet/history-internet/brief-history-internet/). |
| `replay320/knowledge/026` | 245 | E and I both cover overconfidence and availability. The target invents selective dismissal of disconfirming evidence to justify E. Nothing in the vignette establishes that behavior or distinguishes it from treating a small vivid sample as representative. [Tversky and Kahneman](https://pubmed.ncbi.nlm.nih.gov/17835457/). |
| `replay320/knowledge/028` | 247 | Brightness can dominate during sustained screen use but has no direct display-power effect while the screen is off. The target assumes screen-on use and room temperature. No workload or baseline supports its universal ranking. [Apple battery guidance](https://www.apple.com/batteries/maximizing-performance/). |
| `replay320/knowledge/031` | 250 | B is defensible, but the target teaches that conventional filtration is ineffective against Cryptosporidium without disinfection. Conventional filtration receives removal credit for this organism. The target also lists heavy metals and salts as organic compounds. [US EPA technical review](https://www.epa.gov/system/files/documents/2024-07/final-syr4-microbial-tsd_508compliant_07.22.24.pdf). |
| `replay320/knowledge/033` | 252 | The recursive call explicitly swaps the arguments when the first exceeds the second. G therefore describes a true property even though it does not describe the return value. The answer wrongly declares G false to justify B alone. |
| `replay320/knowledge/035` | 254 | The response attributes a strongest-predictor ranking to Gallup. The cited engagement evidence concerns a composite of 12 measures and does not establish that ranking. [Gallup research](https://www.gallup.com/workplace/321725/employee-engagement-2020-meta-analysis-q12-white-paper.aspx). |
| `replay320/knowledge/036` | 255 | The explanation calls the transversus abdominis a superficial muscle. It is a deep abdominal muscle. The answer also depends on which definition of the core is used. |
| `replay320/knowledge/037` | 256 | E and H have identical truth values. H is the contrapositive of E, yet the target explicitly calls it the inverse and denies equivalence. [OpenStax](https://openstax.org/books/contemporary-mathematics/pages/2-5-equivalent-statements). |
| `replay320/knowledge/038` | 257 | D fits battery-electric cars, but long-lived nickel-metal hydride batteries have also seen widespread use in hybrids. The target explicitly includes hybrids in its claim while treating C as an older exception. [US Department of Energy](https://afdc.energy.gov/vehicles/electric-batteries). |
| `replay320/knowledge/039` | 258 | Both A and F contain factors that belong in a comprehensive market analysis. Demand and market size do not disqualify trends and customer preferences. The response acknowledges F and silently changes the question to which group supplies its preferred core metrics. [US Small Business Administration](https://legacy.sba.gov/es/guia-de-negocios/planifique-su-empresa/investigacion-de-mercado-y-analisis-competitivo). |
