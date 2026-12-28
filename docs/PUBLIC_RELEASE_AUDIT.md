# Public release audit

Reviewed: 2026-10-17. Scope: selected application files, tests, demo configuration,
Git index, commit history, and stored Git objects, including unreachable objects.

## Repository contents

This portfolio snapshot includes application sources, schemas, dependency locks,
tests, and documentation. Demo prompts and configuration are synthetic. The
regression suite uses nine synthetic library-catalog records; a fresh runtime
starts with zero memories and an empty identity configuration.

Real user data, conversation exports, recordings, credentials, databases,
provider captures, local environment files, model weights, and operational logs
are excluded. Example infrastructure addresses use reserved documentation ranges.
The repository has independently initialized history.
Images in `docs/screenshots` show synthetic memories and scripted replies.

## Review and checks

- Reviewed source strings, fixtures, names, addresses, paths, and credential-like
  literals for unintended data disclosure.
- Ran artifact and secret checks against selected Git content with no findings.
  Checked committed history and stored objects as well as the proposed file set.
- Regression-tested case-insensitive artifact paths, dotenv credential variants,
  database sidecars, binary files, exact-commit scanning, and deleted historical files.
- Verified dedicated configuration/state, browser preference keys, service names,
  and backend/development ports (8180/5174).
- Verified explicit model-download authentication and no automatic legacy import.
- Functional and fresh-clone verification is summarized in [REVIEW.md](../REVIEW.md).

The scanner rejects defined artifact and secret patterns, including local
configuration, raw data/media, private keys, known token shapes, personal
filesystem paths, real tailnet hostnames, binary files, and unexpected Git entry
types. Pattern matching cannot recognize every sensitive narrative or credential;
manual content review remains necessary.

## Rechecking a proposed release

Run these commands from the repository root:

```powershell
uv run python scripts/audit_public_tree.py
uv run python scripts/audit_public_tree.py --revision HEAD
uv run python scripts/audit_public_tree.py --history
```

The default scan checks the Git index, so unstaged edits are not covered by that
command. Review and stage the intended file set before the final index scan.
Revision and history scans cover committed content. Recheck any later changes to
prompts, fixtures, configuration, dependencies, or generated artifacts before
publication. This snapshot was approved for publication on 2026-10-17.
