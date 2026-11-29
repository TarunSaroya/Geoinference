
# Geographic Knowledge Infrastructure

Geoinference maintains an offline geographic knowledge layer
for enriching geographic predictions and retrieving potential
geographic evidence from visual observations.

The knowledge layer does not independently determine the
location of an image or modify the original GeoCLIP scores.

## Architecture

The geographic knowledge infrastructure includes:

- Country boundary resolution
- Administrative region resolution
- Country knowledge profiles
- Offline geographic gazetteer
- Multilingual geographic name matching
- OCR geographic text analysis
- Geographic candidate enrichment
- Application-level knowledge service

## Directory Structure

    data/knowledge/
    ├── README.md
    ├── boundaries/
    │   ├── countries.zip
    │   └── admin1.zip
    ├── sources/
    │   ├── countries.json
    │   └── geonames/
    │       ├── cities500.zip
    │       └── admin1CodesASCII.txt
    ├── countries/
    │   └── Generated country profiles
    └── gazetteer/
        └── places.sqlite3

Raw datasets and generated knowledge files are excluded
from version control.

## Dataset Sources

### Natural Earth: Country Boundaries

Source: Natural Earth

Website:
https://www.naturalearthdata.com/

Dataset: 1:10m Admin 0 Countries

Download:
https://naturalearth.s3.amazonaws.com/10m_cultural/ne_10m_admin_0_countries.zip

Local path:
data/knowledge/boundaries/countries.zip

Acquisition date: 2026-11-29

SHA-256:
ce1ac7036499a0edd641fbc093cd209a98f96a49d2eca8480aaacad35138a7f6

Loaded boundaries: 245

Natural Earth data is distributed as public domain data.

The exact upstream release version has not been recorded.

### Natural Earth: Administrative Boundaries

Source: Natural Earth

Dataset: 1:10m Admin 1 States and Provinces

Download:
https://naturalearth.s3.amazonaws.com/10m_cultural/ne_10m_admin_1_states_provinces.zip

Local path:
data/knowledge/boundaries/admin1.zip

Acquisition date: 2026-11-29

SHA-256:
efc59726337323058f9446210adc96673179cd344e053666ee3d28cb58ba2b05

Source records: 4,596

Loaded boundaries: 4,577

Excluded records: 19

Individual exclusion reasons have not yet been audited.

Administrative boundaries are generalized and may not
represent precise legal or disputed boundaries.

### Country Knowledge

Source: mledoze/countries

Repository:
https://github.com/mledoze/countries

Download:
https://raw.githubusercontent.com/mledoze/countries/master/countries.json

Local path:
data/knowledge/sources/countries.json

Acquisition date: 2026-11-29

SHA-256:
c48c0d479fc71799c8f5b1b1a6eee4a4a6a86f626c29b9db62b542bf1b8d8741

Generated country profiles: 250

Supported attributes:

- Languages
- Currencies
- Calling codes
- Internet domains
- Country names and aliases
- Capital cities
- Geographic regions
- Geographic subregions
- Bordering countries
- Landlocked status
- ISO alpha-3 country codes

Attribute coverage varies between countries.

Missing attributes must not be interpreted as negative
geographic evidence.

Country language information is not necessarily exhaustive.

Upstream licensing and redistribution requirements must
be reviewed before public dataset distribution.

### GeoNames: Populated Places

Source: GeoNames

Website:
https://www.geonames.org/

Download:
https://download.geonames.org/export/dump/cities500.zip

Local path:
data/knowledge/sources/geonames/cities500.zip

Acquisition date: 2026-11-29

SHA-256:
5549eb75e0ffe4c8501fd4a8baba4244604c2630948cd754793ca8aaa927d7ac

Imported populated places: 237,522

Indexed normalized name associations: 1,146,642

The dataset contains populated places and associated
geographic metadata. It is not a complete inventory of
all geographic features.

GeoNames data is generally distributed under a Creative
Commons Attribution license. The applicable license
version and redistribution obligations must be verified
before public distribution.

Attribution: GeoNames, https://www.geonames.org/

### GeoNames: Administrative Codes

Download:
https://download.geonames.org/export/dump/admin1CodesASCII.txt

Local path:
data/knowledge/sources/geonames/admin1CodesASCII.txt

Acquisition date: 2026-11-29

SHA-256:
2e4867f5397acb056ea26377601b57af37cb4c81399770225018e9e439e91ad3

Imported administrative records: 3,865

Administrative identifiers support relationships between
populated places and first-level administrative regions.

Natural Earth and GeoNames administrative identifiers
are not assumed to be universally equivalent.

## Dataset Restoration

Run the following commands from the repository root
using Windows Command Prompt.

Create the required directories:

    mkdir data\knowledge\boundaries
    mkdir data\knowledge\sources
    mkdir data\knowledge\sources\geonames

Download country boundaries:

    curl.exe -L --fail "https://naturalearth.s3.amazonaws.com/10m_cultural/ne_10m_admin_0_countries.zip" -o data\knowledge\boundaries\countries.zip

Download administrative boundaries:

    curl.exe -L --fail "https://naturalearth.s3.amazonaws.com/10m_cultural/ne_10m_admin_1_states_provinces.zip" -o data\knowledge\boundaries\admin1.zip

Download country knowledge:

    curl.exe -L --fail "https://raw.githubusercontent.com/mledoze/countries/master/countries.json" -o data\knowledge\sources\countries.json

Download populated places:

    curl.exe -L --fail --retry 4 --retry-delay 5 --connect-timeout 60 "https://download.geonames.org/export/dump/cities500.zip" -o data\knowledge\sources\geonames\cities500.zip

Download administrative codes:

    curl.exe -L --fail "https://download.geonames.org/export/dump/admin1CodesASCII.txt" -o data\knowledge\sources\geonames\admin1CodesASCII.txt

Verify downloaded files using:

    certutil -hashfile PATH_TO_FILE SHA256

Compare the resulting fingerprints with the recorded
SHA-256 values.

These URLs reference mutable upstream datasets.
Downloading them again may produce different versions.

Exact restoration requires access to the original
dataset snapshots. Fingerprints identify snapshots but
do not guarantee their continued availability.

## Generate Local Knowledge

Generate country profiles:

    python -m scripts.import_country_knowledge

Build the offline gazetteer:

    python -m scripts.build_gazetteer

The generated SQLite database is opened in read-only
mode during geographic knowledge analysis.

## Validation

Run unit tests:

    python -m pytest -q

Validate country boundaries:

    python -m scripts.test_geographic_resolver

Validate administrative boundaries:

    python -m scripts.test_administrative_resolver

Validate the gazetteer:

    python -m scripts.test_gazetteer

Validate candidate enrichment:

    python -m scripts.test_candidate_enrichment sample.jpg --top-k 100

Validate integrated knowledge analysis:

    python -m scripts.test_knowledge_pipeline sample.jpg --top-k 100

## Validation Results

Recorded on 2026-11-29.

### Unit Tests

- Passing tests: 208
- Failed tests: 0

### Geographic Resolution

- Country validation: 8/8
- Administrative validation: 10/10
- Sample candidate country resolution: 100/100
- Sample candidate regional resolution: 100/100

### Gazetteer

- Populated places: 237,522
- Indexed name associations: 1,146,642
- Administrative records: 3,865
- Database size: 103.71 MiB
- Construction time: 23.19 seconds
- Database validation: passed
- Geographic search validation: 5/5

### Integrated Application

- Successful extractors: 6
- Failed extractors: 0
- Visual evidence items: 51
- Geographic metas: 134
- GPS candidates: 100
- Countries resolved: 100
- Regions resolved: 100
- Text observations: 7
- Matched observations: 6
- Geographic text matches: 6
- Original candidate preservation: passed

### Performance

Measurements from a single integrated sample run:

- Knowledge initialization: 4518.25 ms
- Candidate enrichment: 10.14 ms
- Geographic text analysis: 1.16 ms
- Total pipeline execution: 20514.70 ms

These measurements are functional validation results,
not comprehensive performance benchmarks.

## Known Limitations

- Geographic boundaries are generalized.
- Some geographic coordinates remain unresolved.
- Country attributes have incomplete coverage.
- Geographic aliases may be ambiguous.
- Ordinary words may also be valid geographic names.
- Exact text matching does not establish geographic relevance.
- Short geographic names may be excluded.
- OCR errors can prevent valid matches.
- Longest-phrase matching may suppress alternative interpretations.
- Search result limits can truncate ambiguous matches.
- OCR confidence is not geographic confidence.
- Geographic name matches do not establish image location.
- The current service is designed for sequential execution.
- Dataset fingerprints are recorded but not automatically enforced.
- Licensing and redistribution review remains pending.
- Exact historical dataset restoration is not yet guaranteed.
- Geolocation accuracy improvement has not yet been established.

## Next Development Stage

The geographic knowledge infrastructure provides inputs
for evidence compatibility and candidate reranking.

The reasoning engine will evaluate candidate compatibility
with independently extracted geographic evidence while
preserving the original model predictions and exposing
individual evidence contributions.

Accuracy improvements must be measured against the
existing GeoCLIP baseline using controlled evaluation.
