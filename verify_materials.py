"""Verify release files with the standard library; starts no experiments."""
from pathlib import Path
import hashlib
import json

root = Path(__file__).resolve().parent
manifest = json.loads((root / 'MANIFEST_SHA256.json').read_text())
errors = []
for name, expected in manifest.items():
    path = root / name
    if not path.is_file():
        errors.append(f'Missing: {name}')
    elif hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        errors.append(f'Changed: {name}')
if errors:
    raise SystemExit('\n'.join(errors))
print(f'Verified {len(manifest)} files; no experiment was run.')
