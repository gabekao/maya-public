# Optional experimental voice sidecar

This directory preserves the speech pipeline implementation and its unit tests.
It is not required for the offline text demo, and it is not started automatically.
The placeholder SSH destination `demo@192.0.2.10` is documentation-only; configure
your own infrastructure before using any deployment helpers.

The backend uses `MAYA_PUBLIC_*` settings. The separately launched sidecar uses
isolated `MAYA_PUBLIC_VOICE_*` and `MAYA_PUBLIC_*_TUNNEL_*` environment variables; inspect `config.py`
and each script's help before setup. Credentials, recordings, model weights, and
runtime logs are not included.

Hardware-dependent installation and end-to-end audio behavior are not certified
by this portfolio release. Downloadable models have their own terms and licenses.

The demo configuration uses the stock Ryan preset. Hardware playback remains
unverified.

Public voice services use loopback ports 8191/8192/8193/8195, tunnel ports
18193/18195, and `maya-public-*` state directories and service names. These
defaults separate the demo's services and state. Explicit overrides can change
that boundary; configure only infrastructure dedicated to this demo.

Public model downloads explicitly disable ambient Hugging Face authentication.
The gated Gemma download accepts only `MAYA_PUBLIC_HF_TOKEN`; set it explicitly
for an account with the required model access. Cached account tokens and generic
`HF_TOKEN` are not used by these download calls.

This is application-level isolation, not an operating-system sandbox. Optional
WSL provisioning installs system packages in the selected distribution. Use a
dedicated distribution and remote host when testing deployment helpers.
