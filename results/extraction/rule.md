# Extraction results: rule

Golden set: 40 sentences.

_Gemini has not been run yet._

| Metric | Regex |
|---|---|
| Sentences scored | 40/40 |
| JSON valid on the first answer | by construction |
| Accepted by the validators | not applied |
| ... of which after a repair | - |
| Whole answer exactly right | 31/40 (78%) |
| Field: category | 30/40 (75%) |
| Field: condition | 30/40 (75%) |
| Field: threshold | 30/40 (75%) |
| Field: currency | 30/40 (75%) |
| Field: approver | 30/40 (75%) |
| Invented fields | 0/137 (0%) |

**Category field only** (sentences about a single category)

| Model | Correct |
|---|---|
| Regex | 32/34 (94%) |
| TF-IDF + LogReg (leave-one-out) | 13/34 (38%) |

**Exactly right, by type of sentence**

| Type | Regex |
|---|---|
| basic | 8/8 (100%) |
| boundary | 3/4 (75%) |
| no_approval | 3/4 (75%) |
| always | 3/3 (100%) |
| missing_info | 4/4 (100%) |
| number_format | 4/4 (100%) |
| several | 2/4 (50%) |
| paraphrase | 0/3 (0%) |
| french | 0/2 (0%) |
| not_a_rule | 3/3 (100%) |
| unknown_category | 1/1 (100%) |
