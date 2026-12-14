# Schema Enrichment for SGC Inference

## Purpose

The REL adapter is trained on **GPT-enriched relation definitions + TEKGEN sentence examples**. To maintain consistency between training and inference, we generate similarly-styled rich definitions for each dataset's target schema.

## Usage

```bash
set OPENAI_KEY=sk-...

python schemas_rich/enrich_schemas.py
```

## What it does

For each schema CSV (`schemas/{dataset}_schema.csv`), GPT-3.5 expands the original concise definition into a richer, more descriptive version:

| Schema | Relations | API Cost |
|--------|-----------|----------|
| REBEL | 196 | ~$0.04 |
| WebNLG | 159 | ~$0.03 |
| Wiki-NRE | 45 | ~$0.01 |

**Example enrichment:**

```
Original:  "The subject entity is located in the country specified by the object entity."
Enriched:  "Indicates the country where a person, organization, or geographic
           feature is situated. This relation commonly appears in biographical and
           geographic contexts to specify national affiliation or location."
```

## Output

```
schemas_rich/
├── enrich_schemas.py
├── rebel_schema_rich.json      ← Enriched REBEL schema (196 relations)
├── webnlg_schema_rich.json     ← Enriched WebNLG schema (159 relations)
├── wiki-nre_schema_rich.json   ← Enriched Wiki-NRE schema (45 relations)
└── README.md
```

## Integration with EDC

The enriched schemas are loaded into `SchemaGuidedCompletion` at inference time instead of the original CSV definitions:

```python
import json

with open("schemas_rich/rebel_schema_rich.json", "r", encoding="utf-8") as f:
    schema_dict = json.load(f)

sgc = SchemaGuidedCompletion(
    schema_dict=schema_dict,
    adapter_path="output/e5_mistral_adapters_best.bin",
    ...
)
```

This ensures the REL adapter sees passage definitions stylistically similar to what it was trained on.
