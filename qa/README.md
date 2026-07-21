# Public release QA

Run:

```text
python qa/release_qa.py
```

The script checks Python syntax, SQL presence/basic structure, expected aggregate results, patient-identifier columns in public data files, sensitive strings, forbidden file types, Windows absolute paths, and SHA-256 hashes.

`public_file_manifest.csv` hashes every public file except the manifest itself and its detached checksum, avoiding a recursive self-hash. `public_file_manifest.sha256` contains the SHA-256 of the manifest.
