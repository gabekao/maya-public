# Verification and limits

Reviewed and approved for publication: 2026-10-17.
Status: portfolio snapshot; active development is paused.

## Verification

Test environment: Windows, Python 3.12.11, and Node.js 24.8.0.

- Backend: all 409 tests passed against a fresh clone of the published repository.
- Optional voice sidecar: 139 tests passed with simulated providers and transports.
- Frontend: 51 tests passed; production build passed.
- Frontend dependency audit: no known vulnerabilities reported by `npm audit`
  on the review date, after compatible lockfile updates.
- Fresh-clone checks: locked Python dependency installation, CLI startup, mock
  conversation smoke check, and frontend dependency installation/build passed.
- Browser checks: demo label, editable demo prompt, empty initial memory store,
  mock reply, and conversation persistence after reload.
- Mock attribution: both selectable routes report the mock provider in streamed
  events and stored turns; the UI labels the simulation and disables hosted-search claims.
- Isolation checks: dedicated configuration and state, empty identity seed, and
  no automatic legacy import.
- Offline-runtime check: fresh startup, status endpoints, mock conversation, and
  shutdown completed with network connections prohibited and zero connection attempts.
- Artifact and secret review covered selected files and Git content. See the
  [release audit](docs/PUBLIC_RELEASE_AUDIT.md) for scope and scanner limits.

Verification used mock providers and temporary state. No paid-provider requests
were made. These checks establish functional behavior under the tested conditions;
they are not model-quality, throughput, or cross-platform compatibility benchmarks.

## Runtime and support limits

The default text demo runs without hosted inference. Hosted-model availability,
audio hardware, GPU execution, and remote speech deployment were not verified by
this release review. Optional speech components and provisioning helpers remain
experimental. Provisioning may install OS packages in the selected environment.

The application is intended for one local user and has no application
authentication. Keep the backend on loopback. The test suite emits a dependency
deprecation warning involving Starlette/httpx; the checks pass. This snapshot
carries no ongoing maintenance commitment.

The repository includes an MIT license. Dependencies and downloadable models
retain their own licenses.
