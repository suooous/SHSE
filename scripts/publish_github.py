"""Publish a reviewed, committed release using an existing GitHub identity.

Tokens are read from the process environment or gh, never printed or saved.
"""
import argparse
import base64
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = 'suooous/SHSE'


def token():
    value = os.getenv('GH_TOKEN') or os.getenv('GITHUB_TOKEN')
    if not value and shutil.which('gh'):
        result = subprocess.run(['gh', 'auth', 'token'], capture_output=True, text=True)
        if result.returncode == 0:
            value = result.stdout.strip()
    if not value:
        raise RuntimeError('No authenticated GitHub identity. Authenticate gh locally, or provide GH_TOKEN through the process environment; never paste it into chat.')
    return value


def api(secret, path, method='GET', body=None):
    headers = {'Authorization': 'Bearer ' + secret, 'User-Agent': 'SHSE-release',
               'Accept': 'application/vnd.github+json', 'X-GitHub-Api-Version': '2022-11-28'}
    payload = None if body is None else json.dumps(body).encode()
    if payload:
        headers['Content-Type'] = 'application/json'
    req = urllib.request.Request('https://api.github.com/' + path, data=payload, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=30) as response:
        content = response.read()
        return json.loads(content) if content else {}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check', action='store_true')
    mode.add_argument('--publish', action='store_true')
    args = parser.parse_args()
    secret = token()
    owner = api(secret, 'user')['login']
    repository = api(secret, 'repos/' + REPOSITORY)
    if not repository.get('permissions', {}).get('push'):
        raise RuntimeError('The authenticated identity cannot push to ' + REPOSITORY)
    print(f'Authenticated as {owner}; repository push permission confirmed.')
    if args.check:
        return
    status = subprocess.run(['git', 'status', '--porcelain'], cwd=ROOT, capture_output=True, text=True, check=True)
    if status.stdout:
        raise RuntimeError('Commit the complete release before publishing.')
    # The header exists only in this subprocess environment and is not persisted.
    environment = {k: v for k, v in os.environ.items() if not k.startswith('GIT_TRACE')}
    environment.update(GIT_TERMINAL_PROMPT='0', GIT_CONFIG_COUNT='1',
                       GIT_CONFIG_KEY_0='http.https://github.com/.extraheader',
                       GIT_CONFIG_VALUE_0='Authorization: Basic ' + base64.b64encode(('x-access-token:' + secret).encode()).decode())
    tag = subprocess.run(['git', 'rev-parse', '--verify', 'refs/tags/v1.0.0'], cwd=ROOT, capture_output=True)
    if tag.returncode:
        subprocess.run(['git', 'tag', 'v1.0.0'], cwd=ROOT, check=True)
    subprocess.run(['git', 'push', 'origin', 'HEAD:main', 'refs/tags/archive/v41-evidence', 'refs/tags/v1.0.0'],
                   cwd=ROOT, env=environment, check=True)
    try:
        api(secret, 'repos/' + REPOSITORY + '/pages', 'POST', {'build_type': 'workflow'})
    except urllib.error.HTTPError as error:
        if error.code != 409:
            raise
        api(secret, 'repos/' + REPOSITORY + '/pages', 'PUT', {'build_type': 'workflow'})
    api(secret, 'repos/' + REPOSITORY, 'PATCH', {
        'homepage': 'https://suooous.github.io/SHSE/',
        'description': 'SHSE: short-horizon subgoal execution with long-horizon guidance in frozen hierarchical world models. Code, evaluation and simulation videos.'})
    api(secret, 'repos/' + REPOSITORY + '/topics', 'PUT', {
        'names': ['world-models', 'hierarchical-planning', 'model-based-control',
                  'jepa', 'robotics', 'reproducible-research']})
    api(secret, 'repos/' + REPOSITORY + '/actions/workflows/pages.yml/dispatches', 'POST', {'ref': 'main'})
    try:
        api(secret, 'repos/' + REPOSITORY + '/releases', 'POST', {
            'tag_name': 'v1.0.0', 'name': 'SHSE 1.0 — standalone evaluation and project page',
            'body': 'Standalone v41 SHSE implementation, named configs, portable assets, historical behavior checks, saved-state videos and project page. See validation/ACCEPTANCE_zh.md for executed validation and limits.',
            'draft': False, 'prerelease': False})
    except urllib.error.HTTPError as error:
        if error.code != 422:
            raise
    print('Push completed; version release created and Pages deployment requested. Verify the Actions run and live page before declaring deployment complete.')


if __name__ == '__main__':
    try:
        main()
    except (RuntimeError, subprocess.CalledProcessError, urllib.error.URLError) as error:
        print('Publish: ' + str(error), file=sys.stderr)
        raise SystemExit(1)
