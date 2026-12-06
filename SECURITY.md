# Security

Report a problem privately to the author named in `pyproject.toml`, not in a public issue.

* **Model folders** are JSON plus safetensors. Loading does not run code from the folder.
* **Training checkpoints** (`trainer_state.pt`) are read with `weights_only=True`.
* **The server** has an API key, size limits and a bounded queue. It has no TLS and no per-user limits: put a
  reverse proxy in front (`deploy/nginx.conf`). One shared key means no per-user accounts or audit trail.
* **Distributed training** assumes a private, trusted network between the machines.
* This code has not had an independent security review or a penetration test.
