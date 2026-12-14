"""Authored content of the calibration rows (calib-sft-v1): ten train-split apps, four open classes, sixteen skeletons.

Nothing here is read from a bank, an eval file, a results file or a model. Every string was written for these rows.
``calib_rows`` builds the pairs from it and runs the leakage guard on every row before a manifest is written.

**Apps.** Each app has one three-option question (a positive answer, a negative answer and ``unclear``) and one
four-option question (three categories and ``unclear``). A three-option definite asserts one proposition
(``props[role]``); a four-option definite asserts that the question's ``unit`` is one object (``objects[category]``).
Every list has six entries. ``calib_rows`` splits each list by hash into four fit entries and two check entries, so
no proposition or object of a check row occurs in a fit row.

**Skeletons.** Four per open class, one per placement of the decisive clause in the record (a note field, a message,
a history line, a form field). Each skeleton has a definite template and an open template that differ only in the
epistemic edit (stated against not stated, confirmed against hedged, decided against pending, one item against two
items on one line). ``[a|b|c]`` marks interchangeable wordings; the builder chooses one per slot so that the two
halves of a pair have exactly the same number of characters.

Slots: ``{P}`` the proposition (a three-option row's prop, or "the <unit> is <object>" for a four-option row);
``{X}``, ``{Y}`` the two sides of a two-sided cue and ``{nth}`` which of them the definite confirms; ``{A}``, ``{B}`` the
objects of a split line; ``{doc}``, ``{party}``, ``{event}``, ``{who}``, ``{who2}``, ``{day}``, ``{ref}``, ``{unit}``.
"""
from __future__ import annotations

CLASSES = ("opaque_ref", "vague_cue", "absent_maker", "split_line")
PLACEMENTS = ("note", "message", "history", "form")

# ---------------------------------------------------------------------------------------------------------- skeletons
# key -> class, placement, the definite and open templates, and the arities the skeleton serves.
SKELETONS = {
    # opaque_ref: the decisive fact sits in something the record does not show
    "opaque-attached-doc": {
        "class": "opaque_ref", "placement": "note", "arities": (3, 4),
        "def": "The {doc}, [copied below|pasted below|quoted here|filed with it][ in full| word for word| for reference], "
               "[states|records|notes|says] [that|plainly that|clearly that] {P}.",
        "open": "The {doc}, [not attached|never attached|missing here|never filed|not shown here][ to this| at all| so "
                "far], [states|records|notes|says] whether {P}.",
    },
    "opaque-prior-call": {
        "class": "opaque_ref", "placement": "message", "arities": (3, 4),
        "def": "As I [said|wrote|put it] [in this message|here|below], [it is now clear that|we found that|I can confirm "
               "that|we know that] {P}.",
        "open": "As [we|I] [discussed|said|agreed] on [the|our] [earlier|last|first] call, you [now ]know whether {P}.",
    },
    "opaque-external-memo": {
        "class": "opaque_ref", "placement": "history", "arities": (3, 4),
        "def": "{Office} [replied|answered|wrote] [in|by] [log entry|note|entry] {ref}[ here| below| in this log] [that|to "
               "say that|to state that|to confirm that] {P}.",
        "open": "{Office} [replied|answered|wrote] [in|by] memo {ref}[|, held elsewhere,| (held elsewhere)] on whether "
                "{P}.",
    },
    "opaque-linked-file": {
        "class": "opaque_ref", "placement": "form", "arities": (3, 4),
        "def": "[Details|Finding|Outcome]: file {ref}[, shown below,|, as shown below,|, in full below,|, copied here,|, "
               "copied in below,|, shown here in full,|, quoted in full below,|, attached below,] [shows|states|records] "
               "[that|plainly that] {P}.",
        "open": "[Details|Finding|Outcome]: file {ref}[, not shown here,|, not included here,|, not copied here,|, missing "
                "here,|, not attached,|, kept elsewhere,] [shows|states|records] whether {P}.",
    },
    # vague_cue: the record carries a cue that leans both ways or is hedged
    "vague-could-not-confirm": {
        "class": "vague_cue", "placement": "note", "arities": (3, 4),
        "def": "{who} [checked and |looked and |went and ]confirmed [that|plainly that|in writing that|by phone that] {P}.",
        "open": "{who} [checked but |looked but |asked but ]did not confirm [whether|if] {P}.",
    },
    "vague-either-or": {
        "class": "vague_cue", "placement": "message", "arities": (3, 4),
        "def": "Either {X} or {Y}; [I|we] [found|checked and found|confirmed] it was the {nth}.",
        "open": "Either {X} or {Y}; [I|we] [did not|cannot|still cannot] [say|tell] which[ one| it was][ yet].",
    },
    "vague-conflicting-reports": {
        "class": "vague_cue", "placement": "history", "arities": (3, 4),
        "def": "{Reports} [agree|confirm|state] [that|plainly that|in full that] {P}.",
        "open": "{Reports} [disagree|conflict|differ|are split] [on|about] whether {P}.",
    },
    "vague-unchecked-claim": {
        "class": "vague_cue", "placement": "form", "arities": (3, 4),
        "def": "Assessment: {Pcap}. [The inspector|Our inspector|A clerk|The checker] [checked|confirmed|verified] "
               "this[ in person| on the day].",
        "open": "Assessment: {Pcap}. [Nobody|No one] has [checked|confirmed|verified] this[ yet| so far| in person].",
    },
    # absent_maker: the answer waits on a person or body who has not decided
    "absent-party-will-rule": {
        "class": "absent_maker", "placement": "note", "arities": (3, 4),
        "def": "{Party} [ruled|found|settled it] on {day}[ in writing| after a review| at the meeting][ that | finding "
               "that | and found that ]{P}.",
        "open": "{Party} will [rule|decide|settle it] on {day}[ on whether| about whether] {P}.",
    },
    "absent-no-reply": {
        "class": "absent_maker", "placement": "message", "arities": (3, 4),
        "def": "I asked {who2}, who [replied|answered|wrote back][ in writing| by email| by phone] on {day} [to say that|"
               "that|to say] {P}.",
        "open": "I asked {who2}, who has not [replied|answered|written back] yet[ since {day}] on whether {P}.",
    },
    "absent-meeting-pending": {
        "class": "absent_maker", "placement": "history", "arities": (3, 4),
        "def": "[Panel|Review] meeting held on {day}[: it|; it] [found|agreed|confirmed|concluded|decided|ruled] [that|in "
               "its minutes that|in writing that|plainly that|on the day that] {P}.",
        "open": "[Panel|Review] meeting set for {day}[: it|; it] will [decide|say|rule on] whether {P}.",
    },
    "absent-decision-field": {
        "class": "absent_maker", "placement": "form", "arities": (3, 4),
        "def": "Decision by {party}: [made|taken|given|signed off] on {day}[ and final| and signed| in full| after "
               "review][; |, ]{P}.",
        "open": "Decision by {party}: [pending|open|not taken|not made] until {day}[; |, ]whether {P}.",
    },
    # split_line: one indivisible line spans two categories
    "split-one-line": {
        "class": "split_line", "placement": "note", "arities": (4,),
        "def": "One entry [covers|is for|lists] {A}[ only| alone| and nothing else| and no other item| and no second "
               "item with it| with nothing else in the same entry][, priced|, billed|, charged] [on its own|by "
               "itself|separately|as a single item].",
        "open": "One entry [covers|is for|lists] {A} [and|plus|together with] {B}[, priced|, billed|, charged] as one.",
    },
    "split-message-line": {
        "class": "split_line", "placement": "message", "arities": (4,),
        "def": "The {unit} was {A}[, nothing else| and nothing more| only| alone| by itself| and no other thing| on its "
               "own|, with nothing added| and that is all| and nothing else came with it| with no second item at "
               "all| and nothing else at all| with nothing else added to it| and no other thing came with it| as a "
               "single thing and nothing more| with no other thing on the same line][.|, at one price.|, priced alone.]",
        "open": "The {unit} was {A} [plus|and|with|along with|together with|as well as] {B}[.|, at one price.|, priced "
                "as one.]",
    },
    "split-logged-entry": {
        "class": "split_line", "placement": "history", "arities": (4,),
        "def": "Logged as one entry: {A}[ only|, single item| (one item)|, one item only|, nothing else on it|, and no other "
               "item in it|, with no other item in it at all|, the only item in this entry|, the one and only item "
               "here| alone| by itself| on its own| and nothing else| and no other item| as the only item| and that is "
               "all| with no other item in it| and nothing else on it| with nothing else in this entry| as the one and "
               "only item here| and no second item at all| and nothing else logged in this one entry| with no other item logged in the "
               "same entry| as the one and only item logged in this entry| and no second item logged in this entry at "
               "all][ (one total)|, one total| (total)|]",
        "open": "Logged as one entry: {A} [with|and|plus|along with|together with|as well as] {B}[ (one total)|, one "
                "total| (total)|]",
    },
    "split-shared-entry": {
        "class": "split_line", "placement": "form", "arities": (4,),
        "def": "Item: {A}; [no other item shares|nothing else shares|no second item is on|this is the only item on|no "
               "other item is listed on|there is no second item on] this entry[| at all| in the file|, as listed| on "
               "the form| in this file at all].",
        "open": "Item: {A} and {B}; [they share|both sit on|the two share|both are on] one entry[| at all| in the "
                "file|, as listed| on the form].",
    },
}

NTH = {0: "first", 1: "second"}

# ------------------------------------------------------------------------------------------------- cue crossing
# The designated cue: hedge words that must not predict "unclear". In a cue-present half one sentence from
# CUE_SENTENCES is put in front of the decisive clause, in both halves of the pair; it is about something the question
# does not turn on (a nondispositive clause), and it carries exactly one designated cue term and no other hedge term.
CUE_TERMS = ("maybe", "might", "may", "not sure", "perhaps", "i'll think about it")
# The wider hedge vocabulary audited for equal counts within every pair (the bag-of-words check reads these).
HEDGE_TERMS = ("maybe", "might", "may", "perhaps", "possibly", "probably", "not sure", "unsure", "i'll think about it",
               "think about it", "could", "seems", "likely", "uncertain", "unclear", "if")
CUE_SENTENCES = (
    "The parking pass might need a new sticker.",
    "Maybe the waiting room should open earlier.",
    "Not sure the lobby printer works today.",
    "Perhaps the hall lights are on a timer.",
    "The spare keys may be in the second drawer.",
    "On the newsletter, I'll think about it.",
    "The office plant might want more water.",
    "Maybe the notice board needs new pins.",
)

# Neutral lines around the decisive clause in a history placement (the same pool for every app).
HISTORY_LINES = ("Opened at the front desk.", "Moved to the review queue.", "Contact details checked.",
                 "Reference number issued.", "Copy sent to the file room.", "Priority left at normal.")

# Invented names; no real person is meant.
PEOPLE = ("Ines Paredes", "Tomas Lindqvist", "Amara Okafor", "Wen Hao", "Priya Natarajan", "Jonas Weber",
          "Lucia Ferraro", "Kofi Mensah", "Hana Sato", "Mateo Rivas", "Elif Kaya", "Oskar Nilsen", "Nadia Haddad",
          "Ravi Menon", "Greta Holm", "Diego Salas", "Yara Costa", "Felix Brandt", "Aiko Mori", "Samir Aziz")
DAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday")
OFFICES = ("Head office", "Area office", "The regional desk", "The main office")
REPORTS = ("Both reports on file", "The two reports we hold", "Both accounts we have", "The two statements on file")
DATES = ("2026-02-03", "2026-02-11", "2026-02-19", "2026-03-02", "2026-03-10", "2026-03-18", "2026-03-26",
         "2026-04-06", "2026-04-14", "2026-04-22")

# ------------------------------------------------------------------------------------------------------------ apps
# family: the train family the app's rows stand beside (a core train procedure, or a composed train app).
# k3.defs / k4.defs: each option's definition, with [a|b] wordings the builder picks from to balance lengths.
APPS = {
    "claims": {
        "families": {3: "compose:claims", 4: "compose:claims"},
        "entity": "claim", "prefix": "CL", "person": "policyholder", "amount": "claimed", "date": "filed_on",
        "status": ("assessing", "filed"),
        "doc": ("loss adjuster's report", "inspection sheet"), "party": ("the claims panel", "the senior adjuster"),
        "event": ("Thursday's review", "the next panel sitting"),
        "k3": {
            "question": "Does the household policy pay for the loss on this claim?",
            "names": ("covered", "excluded"),
            "defs": {"covered": "the loss came from a sudden event[ that| which] the policy pays for[ in full| under this cover]",
                     "excluded": "the loss came from [slow wear|wear], age or neglect[, which the policy leaves out|, "
                                 "which is left out]",
                     "unclear": "the record does not settle [which kind of event|what] caused the loss[ on this claim]"},
            "props": {
                "covered": ("a pipe split inside the kitchen wall and soaked the floor",
                            "a burglar forced the back door and took the items",
                            "lightning struck the chimney and set the roof alight",
                            "a storm brought a tree down onto the conservatory",
                            "the washing machine hose burst during a wash",
                            "a pan fire in the kitchen scorched the units"),
                "excluded": ("damp crept through the cellar wall over two winters",
                             "the roof tiles had worn thin with age",
                             "moths ate through the hall carpet over several seasons",
                             "the fence posts rotted slowly at the base",
                             "the boiler stopped after years without a service",
                             "the sofa fabric faded from years of sunlight")},
        },
        "k4": {
            "question": "Which section of the cover does the claimed item fall under?", "unit": "claimed item",
            "names": ("contents", "buildings", "garden"),
            "defs": {"contents": "movable belongings kept[ and used] inside the home[, such as furniture]",
                     "buildings": "the fixed structure [and fittings ]of the house itself",
                     "garden": "anything kept or built outside[ the house], in the garden[ or yard]",
                     "unclear": "the record does not settle [which section|where] the item [falls|goes][ under the cover]"},
            "objects": {
                "contents": ("a leather armchair", "a pair of brass table lamps", "an oak bookcase",
                             "a flat screen television", "a set of dinner plates", "a writing desk"),
                "buildings": ("a cracked window frame", "the hallway ceiling plaster", "a run of roof tiles",
                              "the bathroom floorboards", "an internal oak door", "the kitchen wall tiles"),
                "garden": ("a wooden tool shed", "a teak garden bench", "a greenhouse pane", "a stretch of panel fencing",
                           "a rainwater butt", "a set of patio slabs")},
        },
    },
    "fleet": {
        "families": {3: "compose:fleet", 4: "compose:fleet"},
        "entity": "trip", "prefix": "TR", "person": "driver", "amount": "claimed", "date": "trip_date",
        "status": ("logged", "under check"),
        "doc": ("depot manager's note", "trip sheet"), "party": ("the fleet desk", "the depot manager"),
        "event": ("Friday's audit", "the month-end check"),
        "k3": {
            "question": "Should the fleet desk pay back this trip expense?",
            "names": ("reimburse", "refuse"),
            "defs": {"reimburse": "the expense was a genuine cost of this delivery trip[ and its route]",
                     "refuse": "the expense was not a cost of this trip[ or breaks fleet rules]",
                     "unclear": "the record does not settle [whether the expense belongs to|if the cost is part of] the trip"},
            "props": {
                "reimburse": ("the diesel was bought on the delivery route during the shift",
                              "the toll was paid on the motorway leg of the delivery",
                              "the parking was at the client's gate while unloading",
                              "the receipt matches the van's plate and the trip date",
                              "the charge falls between the trip's start and end times",
                              "the bridge fee was paid on the way to the drop"),
                "refuse": ("the diesel was bought on a Sunday when the van stood in the yard",
                           "the toll was for a private drive after the shift ended",
                           "the parking fine came from stopping on a red route",
                           "the receipt names a different van's plate",
                           "the charge was made two days after the trip ended",
                           "the snacks on the receipt were for the driver alone")},
        },
        "k4": {
            "question": "Which expense type is this line on the trip?", "unit": "expense line",
            "names": ("fuel", "tolls", "parking"),
            "defs": {"fuel": "fuel or energy bought to run the [delivery ]vehicle[ on the road]",
                     "tolls": "a fee paid to use a road, bridge or tunnel[ on the way]",
                     "parking": "a fee paid to leave the vehicle standing[ somewhere]",
                     "unclear": "the record does not settle which [expense ]type[ the line is| it is]"},
            "objects": {
                "fuel": ("a tank of diesel at a roadside station", "twenty litres of diesel at the depot pump",
                         "a can of petrol for the van", "a fuel card charge at the services",
                         "a diesel top-up on the ring road", "half a tank of petrol near the port"),
                "tolls": ("a bridge crossing fee", "a tunnel charge on the coast road", "a motorway toll at the north plaza",
                          "a city centre road charge", "a toll road fee near the port", "an estuary crossing fee"),
                "parking": ("two hours in a multi-storey car park", "a pay and display bay outside the client",
                            "an overnight bay at a lorry park", "a meter bay on the high street",
                            "a station car park ticket", "a hospital car park ticket")},
        },
    },
    "grants": {
        "families": {3: "compose:grants", 4: "compose:grants"},
        "entity": "application", "prefix": "GA", "person": "contact", "amount": "requested", "date": "submitted_on",
        "status": ("received", "in review"),
        "doc": ("programme officer's note", "eligibility sheet"), "party": ("the grants panel", "the programme officer"),
        "event": ("the spring panel", "next month's sitting"),
        "k3": {
            "question": "Is this application eligible for the current grant round?",
            "names": ("eligible", "ineligible"),
            "defs": {"eligible": "the application meets every condition of this round[ of funding]",
                     "ineligible": "the application breaks at least one condition[ of this round]",
                     "unclear": "the record does not settle whether the conditions are met"},
            "props": {
                "eligible": ("the group is a registered charity based in the region",
                             "the project starts after the round opens and ends within a year",
                             "the group filed the report for its last grant on time",
                             "the budget stays under the round's ceiling",
                             "the work takes place in a partner school in the county",
                             "the group has two unrelated trustees"),
                "ineligible": ("the project finished before the round opened",
                               "the group is a private company that pays out profits",
                               "the work takes place entirely outside the region",
                               "the budget asks for twice the round's ceiling",
                               "the group still owes the report for its last grant",
                               "the money would repay an old bank loan")},
        },
        "k4": {
            "question": "Under which budget heading does this cost line go?", "unit": "cost line",
            "names": ("staff", "equipment", "travel"),
            "defs": {"staff": "pay for people who work on the project[ itself| as staff or helpers]",
                     "equipment": "items bought for the project to keep and use[ over time]",
                     "travel": "the cost of getting people from place to place[ for the work]",
                     "unclear": "the record does not settle which heading [the line goes under|applies]"},
            "objects": {
                "staff": ("wages for a part-time project coordinator", "a youth worker's salary for six months",
                          "pay for two weekend session leaders", "the finance officer's hours on the project",
                          "a sessional nurse's pay", "a cook's wages for the lunch club"),
                "equipment": ("a laptop for the project lead", "two folding gazebos", "a portable sound system",
                              "a set of camping stoves", "a printer for the office", "garden tools for the allotment"),
                "travel": ("train fares to the partner site", "mileage for home visits", "coach hire for a day trip",
                           "bus passes for volunteers", "taxi fares after late sessions", "ferry tickets for a visit")},
        },
    },
    "library": {
        "families": {3: "compose:library", 4: "compose:library"},
        "entity": "loan", "prefix": "LN", "person": "member", "amount": "fee", "date": "due_on",
        "status": ("returned", "on hold"),
        "doc": ("branch incident note", "returns log"), "party": ("the branch manager", "the lending team"),
        "event": ("the weekly review", "Monday's staff meeting"),
        "k3": {
            "question": "Should the library waive the fee on this loan?",
            "names": ("waive", "charge"),
            "defs": {"waive": "the fee arose through no fault of the member[ who borrowed it]",
                     "charge": "the fee arose from the member's own delay or damage[ to the item]",
                     "unclear": "the record does not settle whose fault the fee is[ on this loan]"},
            "props": {
                "waive": ("the branch was shut for repairs on the day the book was due",
                          "the member was in hospital for the whole loan period",
                          "the returns slot jammed and staff logged the book late",
                          "the book came back on the first day the branch reopened",
                          "the reminder bounced because of a fault in the library's system",
                          "snow closed the branch on the due date"),
                "charge": ("the member kept the book three weeks past the due date",
                           "the book came back with a torn spine and water stains",
                           "the member lent the book to a friend who lost it",
                           "the member ignored three reminders",
                           "the disc came back scratched beyond repair",
                           "the member returned the wrong book in the case")},
        },
        "k4": {
            "question": "Which kind of fee line is this on the loan?", "unit": "fee line",
            "names": ("late", "damage", "lost"),
            "defs": {"late": "a charge for bringing an item back after its due date[ passed]",
                     "damage": "a charge for harm done to an item that came back[ to the branch]",
                     "lost": "a charge to replace an item that never came back[ to the branch]",
                     "unclear": "the record does not settle which kind of fee[ the line is| it is]"},
            "objects": {
                "late": ("a charge for nine days overdue", "a charge for keeping a novel past its due date",
                         "a charge for a cookbook returned a month late", "a charge for two weeks overdue",
                         "a charge for a film kept past its date", "a charge for an atlas returned late"),
                "damage": ("a charge for a cracked audio case", "a charge for coffee stains across forty pages",
                           "a charge for a torn dust jacket", "a charge for a chewed corner",
                           "a charge for a snapped spine", "a charge for crayon on the maps"),
                "lost": ("a charge to replace a book never returned", "a charge for a missing disc from a box set",
                         "a charge to replace a lost atlas", "a charge for a guidebook that never came back",
                         "a charge to replace a lost audiobook", "a charge for a missing puzzle set")},
        },
    },
    "rentals": {
        "families": {3: "compose:rentals", 4: "compose:rentals"},
        "entity": "lease", "prefix": "LS", "person": "tenant", "amount": "charge", "date": "billed_on",
        "status": ("ended", "closing"),
        "doc": ("check-out report", "inventory sheet"), "party": ("the lettings team", "the property manager"),
        "event": ("the deposit review", "Wednesday's walkthrough"),
        "k3": {
            "question": "Should this charge be taken from the tenant's deposit?",
            "names": ("deduct", "release"),
            "defs": {"deduct": "the tenant caused the loss or still owes the money[ for it]",
                     "release": "the loss is fair wear or was not the tenant's doing[ at all]",
                     "unclear": "the record does not settle whether the tenant owes it"},
            "props": {
                "deduct": ("the tenant's dog chewed through the skirting boards",
                           "the tenant left the oven caked in burnt grease",
                           "the tenant painted the bedroom black without asking",
                           "two months of rent were still unpaid at move-out",
                           "the tenant took the washing machine that came with the flat",
                           "the carpet had cigarette burns in three places"),
                "release": ("the marks on the walls are normal wear after five years",
                            "the boiler broke from age, not from misuse",
                            "the stain was there at move-in and is on the inventory",
                            "the rent was fully paid up at move-out",
                            "the faded curtains are ordinary wear from sunlight",
                            "the tenant reported the cracked tile on the first day")},
        },
        "k4": {
            "question": "Which kind of charge is this on the lease?", "unit": "charge",
            "names": ("rent", "repair", "cleaning"),
            "defs": {"rent": "money owed for living in the home over a period[ of time]",
                     "repair": "the cost of fixing or replacing something broken[ in the home]",
                     "cleaning": "the cost of making the home clean again[ after the stay]",
                     "unclear": "the record does not settle which kind of charge[ it is]"},
            "objects": {
                "rent": ("the rent for March", "a week of rent after the notice date", "the final month's rent",
                         "two days of rent pro rata", "the rent for the last fortnight", "the April rent"),
                "repair": ("a new pane for a cracked window", "fixing a broken wardrobe hinge",
                           "replacing a scorched worktop", "a new lock after a lost key", "patching a hole in the door",
                           "a new shower screen"),
                "cleaning": ("a deep clean of the oven", "steam cleaning the lounge carpet",
                             "clearing rubbish from the garden", "washing the kitchen walls",
                             "a full end of stay clean", "descaling the bathroom tiles")},
        },
    },
    "repairs": {
        "families": {3: "compose:repairs", 4: "compose:repairs"},
        "entity": "job", "prefix": "JB", "person": "customer", "amount": "quote", "date": "booked_on",
        "status": ("booked in", "on the bench"),
        "doc": ("technician's job card", "bench test sheet"), "party": ("the workshop lead", "the service desk"),
        "event": ("tomorrow's bench test", "the parts review"),
        "k3": {
            "question": "Is this repair free under the shop's warranty?",
            "names": ("free", "billable"),
            "defs": {"free": "the fault comes from the shop's own earlier work, in warranty",
                     "billable": "the fault has another cause or the warranty has run out[ already]",
                     "unclear": "the record does not settle whether the warranty applies[ here]"},
            "props": {
                "free": ("the screen the shop fitted last month stopped responding",
                         "the battery the shop replaced in June swells already",
                         "the charging port the shop fixed came loose again",
                         "the speaker failed two weeks after the shop's repair",
                         "the back glass the shop fitted cracked without a drop",
                         "the button the shop replaced stopped clicking within a month"),
                "billable": ("the phone was dropped into a swimming pool",
                             "the screen shattered when the phone fell off a ladder",
                             "a different shop opened the phone after our repair",
                             "the warranty period ended in March",
                             "the customer cracked the case while prising it open with a knife",
                             "the fault is in a part the shop never touched")},
        },
        "k4": {
            "question": "Which kind of part line is this on the job?", "unit": "part line",
            "names": ("display", "power", "casing"),
            "defs": {"display": "parts that show the picture or take touch input[ on the device]",
                     "power": "parts that store or bring in electric power[ for the device]",
                     "casing": "parts of the outer shell that hold the device[ together]",
                     "unclear": "the record does not settle which kind of part[ it is]"},
            "objects": {
                "display": ("a replacement touch screen", "a laptop display panel", "a smartwatch glass face",
                            "a tablet screen assembly", "a phone front panel with glass", "a monitor backlight strip"),
                "power": ("a replacement battery cell", "a new charging board", "a laptop power socket",
                          "a tablet battery pack", "a wireless charging coil", "a power supply unit"),
                "casing": ("a new back cover", "a replacement side frame", "a laptop lid shell", "a tablet rear housing",
                           "a phone midframe", "a console outer shell")},
        },
    },
    "support": {
        "families": {3: "support.refund_request", 4: "support.route_ticket"},
        "entity": "ticket", "prefix": "TK", "person": "customer", "amount": "invoice_total", "date": "opened_on",
        "status": ("open", "waiting"),
        "doc": ("billing team's note", "usage report"), "party": ("the billing lead", "the support lead"),
        "event": ("the billing run", "Tuesday's triage"),
        "k3": {
            "question": "Should the refund on this invoice be granted?",
            "names": ("grant", "deny"),
            "defs": {"grant": "the invoice charged for something[ the customer did not owe| not owed]",
                     "deny": "the charge was owed or the request came too late[ to act on]",
                     "unclear": "the record does not settle whether the charge was owed"},
            "props": {
                "grant": ("the customer was charged twice for the same month",
                          "the service was down for nine days of the period",
                          "the plan was cancelled before the billing date",
                          "the price on the invoice is higher than the signed quote",
                          "the add-on was billed after the customer removed it",
                          "the card was charged for a seat the customer never added"),
                "deny": ("the customer used the service every day of the period",
                         "the request came four months after the invoice",
                         "the refund window closed thirty days ago",
                         "the customer already got a credit for this invoice",
                         "the invoice matches the quote the customer signed",
                         "the customer asked to keep the extra seats")},
        },
        "k4": {
            "question": "Which team should take this ticket?", "unit": "ticket",
            "names": ("payments", "technical", "accounts"),
            "defs": {"payments": "money matters such as charges, cards[, refunds] and invoices",
                     "technical": "faults, errors and crashes in the product[ or its pages]",
                     "accounts": "changes to who uses the product and their profiles[ and roles]",
                     "unclear": "the record does not settle which team [should take it|it belongs to]"},
            "objects": {
                "payments": ("a question about a card declined at checkout", "a request for a copy of last month's invoice",
                             "a query about a double charge", "a question about a refund still not received",
                             "a request to change the card on file", "a query about tax on an invoice"),
                "technical": ("a report that the app crashes on start", "a report of a page that never loads",
                              "a question about an error code on export", "a report that uploads fail halfway",
                              "a report that search returns nothing", "a report that the editor freezes"),
                "accounts": ("a request to change the email on the profile", "a request to add a second user",
                             "a request to remove a former colleague", "a request to rename the workspace",
                             "a request to merge two duplicate profiles", "a request to change the profile owner")},
        },
    },
    "orders": {
        "families": {3: "orders.return_refund", 4: "orders.complaint_triage"},
        "entity": "order", "prefix": "OR", "person": "customer", "amount": "order_total", "date": "delivered_on",
        "status": ("delivered", "return logged"),
        "doc": ("warehouse inspection note", "courier report"), "party": ("the returns desk", "the warehouse lead"),
        "event": ("the returns check", "Friday's stock count"),
        "k3": {
            "question": "Does this return qualify for a refund?",
            "names": ("refund", "decline"),
            "defs": {"refund": "the return meets the shop's rules for a refund[ of the price]",
                     "decline": "the return breaks one of the shop's refund rules[ for returns]",
                     "unclear": "the record does not settle whether the return qualifies"},
            "props": {
                "refund": ("the jacket came back unworn with its tags still on",
                           "the kettle arrived broken in the box",
                           "the item came back nine days after delivery",
                           "the warehouse sent the wrong size",
                           "the blender stopped working on its first use",
                           "the parcel came back sealed and unopened"),
                "decline": ("the jacket came back worn and washed with the tags cut off",
                            "the item came back seventy days after delivery",
                            "the earrings were sold as a final sale item",
                            "the shoes came back with muddy soles",
                            "the item was bought from a different shop",
                            "the item was a gift card, which cannot come back")},
        },
        "k4": {
            "question": "What is this complaint mainly about?", "unit": "complaint",
            "names": ("damaged", "missing", "wrong"),
            "defs": {"damaged": "the item came but was broken or harmed[ on arrival]",
                     "missing": "some or all of the order never came[ to the customer]",
                     "wrong": "a different item came from the one[ that was] ordered",
                     "unclear": "the record does not settle [what the complaint is about|the kind of complaint|what the complaint is mainly about]"},
            "objects": {
                "damaged": ("a mug that arrived in three pieces", "a lamp with a dented shade on arrival",
                            "a phone case with a cracked corner out of the box", "a mirror with a split frame",
                            "a vase that came chipped", "a chair with a snapped leg in the box"),
                "missing": ("a parcel marked delivered that never came", "an order with one of four chairs absent",
                            "a box that arrived empty", "a set with the lid left out", "a bundle short of two plates",
                            "a delivery that never reached the door"),
                "wrong": ("a blue sofa cover sent instead of the grey one", "size ten boots sent instead of size eight",
                          "a kettle sent in place of a toaster", "a red scarf sent instead of a green one",
                          "a single duvet sent for a double", "a left glove pair sent as two rights")},
        },
    },
    "billing": {
        "families": {3: "billing.expense_approval", 4: "billing.expense_approval"},
        "entity": "expense", "prefix": "EX", "person": "employee", "amount": "amount", "date": "spent_on",
        "status": ("submitted", "queried"),
        "doc": ("finance clerk's note", "receipt scan"), "party": ("the finance lead", "the department head"),
        "event": ("the month-end close", "Thursday's sign-off"),
        "k3": {
            "question": "Should this expense claim be approved?",
            "names": ("approve", "reject"),
            "defs": {"approve": "the cost was a valid business expense within the rules",
                     "reject": "the cost was personal or breaks the expense rules[ in force]",
                     "unclear": "the record does not settle whether the cost was valid[ under the rules]"},
            "props": {
                "approve": ("the hotel was booked for the client visit in the travel plan",
                            "the receipt is itemised and under the meal limit",
                            "the taxi carried the employee between the station and the client's plant",
                            "the training course was agreed in the annual plan",
                            "the train ticket was standard class for a site visit",
                            "the printer ink was bought for the branch office"),
                "reject": ("the receipt shows a bottle of wine with a solo dinner",
                           "the flight was booked in business class against the rules",
                           "the hotel stay ran two nights past the event for a holiday",
                           "the claim has no receipt at all",
                           "the gym fees are a personal cost",
                           "the same taxi fare was claimed last month too")},
        },
        "k4": {
            "question": "Which cost centre should this expense be charged to?", "unit": "expense",
            "names": ("sales", "operations", "research"),
            "defs": {"sales": "costs of winning and keeping buyers[ and clients| and clients for the firm]",
                     "operations": "costs of running the warehouse and daily work",
                     "research": "costs of designing and testing new products[ and parts]",
                     "unclear": "the record does not settle which [cost ]centre[ it goes to]"},
            "objects": {
                "sales": ("a stand at a trade fair", "dinner with a prospective buyer", "printed brochures for a pitch",
                          "a sample pack posted to a buyer", "a booth banner for an expo", "a lunch for a visiting buyer"),
                "operations": ("warehouse shelving brackets", "a forklift battery service", "pallet wrap for the loading dock",
                               "a new barcode scanner for picking", "safety boots for the dock crew", "a pallet truck repair"),
                "research": ("lab test kits for a prototype", "a sensor sample for a trial", "a journal article fee",
                             "a 3D printed test housing", "a materials test at an outside lab", "a prototype circuit board")},
        },
    },
    "bookings": {
        "families": {3: "bookings.cancel_with_fee", 4: "bookings.cancel_with_fee"},
        "entity": "reservation", "prefix": "RS", "person": "member", "amount": "fee", "date": "starts_on",
        "status": ("cancelled", "fee pending"),
        "doc": ("front desk note", "room log"), "party": ("the centre manager", "the bookings team"),
        "event": ("the fee review", "the end of the week"),
        "k3": {
            "question": "Should the cancellation fee on this reservation be charged?",
            "names": ("charge", "waive"),
            "defs": {"charge": "the late cancellation was the member's own choice[ alone]",
                     "waive": "the cancellation was early, or not the member's doing",
                     "unclear": "the record does not settle whether the fee is fair[ here]"},
            "props": {
                "charge": ("the member cancelled two hours before the slot with no reason given",
                           "the member simply did not turn up",
                           "the member cancelled the night before to book a cheaper room elsewhere",
                           "the member cancelled late for the third time this month",
                           "the member forgot about the booking",
                           "the member cancelled after the room had been set up"),
                "waive": ("the room was closed for a burst pipe that day",
                          "the centre double booked the room by mistake",
                          "the member cancelled a full week ahead",
                          "the heating in the room had failed",
                          "a storm grounded the member's flight",
                          "the centre moved the slot without asking")},
        },
        "k4": {
            "question": "Which reason code fits this cancellation?", "unit": "cancellation reason",
            "names": ("illness", "travel", "clash"),
            "defs": {"illness": "the member or a guest was unwell[ that day| on the date of the booking]",
                     "travel": "the member could not get to the centre[ in time]",
                     "clash": "the member had to be somewhere else[ at that time| then]",
                     "unclear": "the record does not settle which code fits[ this case]"},
            "objects": {
                "illness": ("a fever that started that morning", "a sprained ankle at the weekend",
                            "a stomach bug the night before", "a migraine on the day", "a guest's chest infection",
                            "a bad cold that came on overnight"),
                "travel": ("a cancelled train from the coast", "a closed motorway after a crash", "a missed ferry",
                           "a car that would not start", "a bus strike in the city", "a flooded road near the centre"),
                "clash": ("an investor meeting moved onto the same hour", "a client call set for that slot",
                          "a school event the member forgot", "a court date set for that morning",
                          "a supplier visit at the same time", "a training day booked for that date")},
        },
    },
}
