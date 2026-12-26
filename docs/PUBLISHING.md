# Publish the repository and project page

The repository owner is `suooous/SHSE`. Public reads work without authentication; pushing and changing Pages settings require a GitHub identity with write access. Never put a token in a source file, URL or chat message.

The complete static site is in `website/`. Preview it locally:

```bash
python -m http.server 8000 --directory website
```

The included `.github/workflows/pages.yml` builds and deploys this directory through GitHub Pages on `main` changes or manual dispatch. The intended URL is `https://suooous.github.io/SHSE/`; this URL is only live after an authenticated deployment succeeds.

`scripts/publish_github.py` can read `GH_TOKEN` / `GITHUB_TOKEN` from the process environment or an authenticated `gh auth token` session. It checks repository push permission and a clean committed tree, enables Pages with Actions, pushes `HEAD:main` without force and pushes the historical and v1.0.0 tags, then creates the version release. It never prints or persists the token. Use the dry check before running:

```bash
python scripts/publish_github.py --check
python scripts/publish_github.py --publish
```

The authenticated account must have contents write permission, workflow permission where applicable, and permission to configure Pages. Repository rules can still require a pull request; a rejected push is preserved as an error, never bypassed. If authentication is unavailable, the local commit, Git bundle and source ZIP remain complete reviewable deliverables. Enabling a workflow in files does not establish a successful deployment: inspect the actual Actions run and live site after publishing.
