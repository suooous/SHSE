"""Refresh the release integrity manifest after intentional release edits."""
from pathlib import Path
import hashlib
import json
import subprocess

root = Path(__file__).resolve().parents[1]
# git ls-files includes staged new files and excludes ignored build/runtime data.
result = subprocess.run(['git', 'ls-files', '-z', '--cached', '--others', '--exclude-standard'],
                        cwd=root, capture_output=True, check=True)
manifest = {}
for raw in result.stdout.split(b'\0'):
    if not raw:
        continue
    name = raw.decode()
    path = root / name
    if name == 'MANIFEST_SHA256.json' or not path.is_file():
        continue
    manifest[name] = hashlib.sha256(path.read_bytes()).hexdigest()
(root / 'MANIFEST_SHA256.json').write_text(json.dumps(dict(sorted(manifest.items())), indent=2) + '\n')
print(f'Manifest covers {len(manifest)} release files.')
