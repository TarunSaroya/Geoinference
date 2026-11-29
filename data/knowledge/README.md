
# Geographic Knowledge Datasets

Geoinference uses local geographic datasets to enrich
GPS candidates with sourced geographic knowledge.

## Natural Earth

- Dataset: 1:10m Admin 0 Countries
- Source: https://www.naturalearthdata.com/
- License: Public domain
- Local path: boundaries/countries.zip
- Acquisition date: 2026-11-29
- Loaded boundaries: 245
- Download:
  https://naturalearth.s3.amazonaws.com/10m_cultural/ne_10m_admin_0_countries.zip

SHA256:

ce1ac7036499a0edd641fbc093cd209a98f96a49d2eca8480aaacad35138a7f6

Used for country-level spatial resolution.

The dataset contains generalized boundaries and does
not represent precise legal or surveyed boundaries.

The exact upstream release remains to be recorded.

## Country Knowledge

- Dataset: mledoze/countries
- Source: https://github.com/mledoze/countries
- Local path: sources/countries.json
- Records: 250
- Acquisition date: 2026-11-29
- Download:
  https://raw.githubusercontent.com/mledoze/countries/master/countries.json

SHA256:

c48c0d479fc71799c8f5b1b1a6eee4a4a6a86f626c29b9db62b542bf1b8d8741

The dataset is used for country-level geographic
attributes. Its listed languages are not exhaustive
language distributions.

Upstream licensing and redistribution requirements
must be verified before redistributing the dataset.

## Generated Profiles

Generate the internal country knowledge repository:

    python -m scripts.import_country_knowledge

Generated profiles are stored in countries/.

Raw datasets and generated profiles are excluded
from Git.

## Validation

- Geographic resolution smoke tests: 8/8 passed.
- Country profiles imported: 250.
- Candidate enrichment smoke test: 100 candidates.
- Resolved candidates: 100/100.
- Candidates with knowledge: 100/100.
- Enrichment execution time: 8.50 ms.
- Original candidate preservation: passed.

These results represent a single integration test
and do not establish global resolution accuracy.

## Limitations

- Country and territory coverage may differ between sources.
- Missing knowledge must not be treated as negative evidence.
- Empty attribute collections are currently omitted.
- Country-level knowledge cannot describe all regional variation.
- Driving-side information is not currently included.
- Upstream download URLs are not immutable version pins.
