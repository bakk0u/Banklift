"""Use an isolated temporary database. Invoke with the optional monitoring environment."""

import os
import secrets
import subprocess
import sys
import tempfile
from pathlib import Path

bin_dir = Path(sys.prefix) / "lib/python3.12/site-packages/pgserver/pginstall/bin"
with tempfile.TemporaryDirectory(dir=".") as tmp:
    pw = secrets.token_hex(16)
    f = Path(tmp) / "pw"
    f.write_text(pw)
    db = Path(tmp) / "db"
    subprocess.run(
        [
            bin_dir / "initdb",
            "-D",
            db,
            "-A",
            "scram-sha-256",
            "-U",
            "postgres",
            "--pwfile",
            f,
        ],
        check=True,
    )
    ctl = [bin_dir / "pg_ctl", "-D", db, "-w"]
    subprocess.run(
        ctl + ["-o", "-k '' -h 127.0.0.1 -p 54819", "-l", Path(tmp) / "log", "start"],
        check=True,
    )
    try:
        subprocess.run(
            [
                "python",
                "-c",
                """from service import audit
import psycopg2,os
audit('score',1)
with psycopg2.connect(os.environ['BANKLIFT_DB']) as conn, conn.cursor() as c:
    c.execute('SELECT action,batch FROM operations')
    assert c.fetchall()==[('score',1)]
print('Postgres verified')
""",
            ],
            env={
                **os.environ,
                "BANKLIFT_DB": f"postgresql://postgres:{pw}@127.0.0.1:54819/postgres",
            },
            check=True,
        )
    finally:
        subprocess.run(ctl + ["stop"], check=True)
