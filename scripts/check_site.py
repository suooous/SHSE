"""Check all local website links and media using the standard library."""
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlsplit, unquote

root = Path(__file__).resolve().parents[1] / 'website'
errors = []
class Links(HTMLParser):
    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        for name in ('href', 'src', 'poster'):
            value = attrs.get(name, '')
            parsed = urlsplit(value)
            if not value or parsed.scheme or parsed.netloc or value.startswith('#'):
                continue
            target = root / unquote(parsed.path)
            if not target.is_file():
                errors.append(f'Missing website asset: {value}')
Links().feed((root / 'index.html').read_text())
if errors:
    raise SystemExit('\n'.join(errors))
print('All local website links and media exist.')
