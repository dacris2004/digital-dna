"""Read only the camera index from environment or local .env; never execute it."""
import os
from pathlib import Path


def camera_index(path='.env',env=None):
    env=os.environ if env is None else env
    value=env.get('DIGITAL_DNA_CAMERA')
    if value is None:
        p=Path(path)
        if p.is_file():
            with p.open(encoding='utf-8') as f:
                for line in f:
                    key,sep,raw=line.partition('=')
                    if sep and key.strip()=='DIGITAL_DNA_CAMERA':
                        value=raw.split('#',1)[0].strip()
    if value is None:
        return 0
    if not isinstance(value,str) or not value.isascii() or not value.isdecimal() or len(value)>3:
        raise ValueError('DIGITAL_DNA_CAMERA must be an integer 0..999')
    return int(value)
