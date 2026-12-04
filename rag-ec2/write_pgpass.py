#!/usr/bin/env python3
"""Write a dedicated libpq password file after a hidden prompt."""

import argparse
import getpass
import os
from pathlib import Path
import tempfile

from db import DATABASE


def escape(value):
    if "\n" in value or "\r" in value or "\x00" in value:
        raise ValueError("password file entries must be single-line strings")
    return value.replace("\\", "\\\\").replace(":", "\\:")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", required=True, type=Path)
    parser.add_argument("--host", required=True, help="the same DNS hostname used for PGHOST")
    parser.add_argument("--port", type=int, default=5432)
    parser.add_argument("--user", choices=("rag_ingest", "rag_reader"), required=True)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535 or not args.host or "*" in args.host:
        parser.error("provide an explicit hostname and a valid port")
    try:
        password = getpass.getpass(f"PostgreSQL password for {args.user}: ")
        if not password or password == "*":
            raise ValueError("provide the password previously assigned to this role")
        if password != getpass.getpass("Repeat the password: "):
            raise ValueError("passwords differ")
        entry = ":".join(map(escape, (args.host, str(args.port), DATABASE, args.user, password)))
        target = args.file.expanduser().absolute()
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=target.parent, prefix=".pgpass-", delete=False
        ) as file:
            temporary_path = Path(file.name)
            try:
                file.write(entry + "\n")
                file.flush()
                os.chmod(temporary_path, 0o600)
                os.replace(temporary_path, target)
            finally:
                temporary_path.unlink(missing_ok=True)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Could not write password file: {error}\n")
    print(f"Password file written to {target} with mode 0600")


if __name__ == "__main__":
    main()
