"""Check local website assets, srcset candidates and fragment links."""
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

root = Path(__file__).resolve().parents[1] / 'website'
errors, fragments, ids = [], [], set()


def check(value):
    parsed = urlsplit(value)
    if not value or parsed.scheme or parsed.netloc:
        return
    if not parsed.path:
        if parsed.fragment:
            fragments.append(unquote(parsed.fragment))
        return
    target = root / unquote(parsed.path)
    if not target.is_file():
        errors.append(f'Missing website asset: {value}')


class Links(HTMLParser):
    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if 'id' in attrs:
            if attrs['id'] in ids:
                errors.append(f'Duplicate element id: {attrs["id"]}')
            ids.add(attrs['id'])
        for name in ('href', 'src', 'poster'):
            check(attrs.get(name, ''))
        for candidate in attrs.get('srcset', '').split(','):
            parts = candidate.split()
            if parts:
                check(parts[0])


Links().feed((root / 'index.html').read_text())
for fragment in fragments:
    if fragment not in ids:
        errors.append(f'Missing in-page target: #{fragment}')
if errors:
    raise SystemExit('\n'.join(errors))
print('All local website links, responsive images and fragment targets exist.')
