"""Create a consistent SQLite backup without modifying the source."""
import argparse
import sqlite3
from pathlib import Path
from contextlib import closing


def backup(source,destination):
    src,dst=Path(source).resolve(),Path(destination).resolve()
    if not src.is_file() or src==dst or dst.exists():
        raise ValueError('Existing source and a new destination required')
    # Exclusive creation; never overwrite another backup.
    dst.touch(exist_ok=False,mode=0o600)
    try:
        with closing(sqlite3.connect(src.as_uri()+'?mode=ro',uri=True)) as a, closing(sqlite3.connect(dst)) as b:
            a.backup(b)
            if b.execute('PRAGMA integrity_check').fetchone()[0]!='ok':
                raise ValueError('Backup integrity check failed')
    except BaseException:
        dst.unlink()
        raise
    return str(dst)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source')
    p.add_argument('destination')
    a=p.parse_args()
    print(backup(a.source,a.destination))


if __name__=='__main__':
    main()
