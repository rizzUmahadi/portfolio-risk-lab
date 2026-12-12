"""Manage API keys from the server's command line.

    python -m api.admin create-key alice     # prints a new key once
    python -m api.admin revoke alice         # revokes all of alice's keys
"""

from __future__ import annotations

import sys

from . import store


def main(argv: list[str]) -> int:
    if len(argv) == 2 and argv[0] == "create-key":
        key = store.create_api_key(argv[1])
        store.audit("key.create", "ok", argv[1])
        print(key)
        print("Store this key now: it can't be shown again.", file=sys.stderr)
        return 0
    if len(argv) == 2 and argv[0] == "revoke":
        n = store.revoke_api_keys(argv[1])
        store.audit("key.revoke", "ok", argv[1], detail=f"{n} keys")
        print(f"Revoked {n} key(s) for {argv[1]}.")
        return 0
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
