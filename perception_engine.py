"""v0.8: bounded, local audio and grayscale feature extraction.

Synthetic fixtures or non-personal signals only. No identity or emotion inference.
"""
import argparse
import json
import math
import struct
import wave
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean

MAX_BYTES = 2_000_000
MAX_PIXELS = 65_536


@dataclass(frozen=True)
class Visual:
    brightness: float
    contrast: float


@dataclass(frozen=True)
class Audio:
    rms: float
    zero_crossings: float


def visual_features(path):
    """Read ASCII PGM (P2), including comments, with bounded input."""
    with open(path,'rb') as f:
        raw = f.read(MAX_BYTES+1)
    if len(raw) > MAX_BYTES:
        raise ValueError('Image too large')
    tokens = b' '.join(line.split(b'#',1)[0] for line in raw.splitlines()).split()
    if len(tokens)<4 or tokens[0]!=b'P2':
        raise ValueError('Expected ASCII PGM (P2)')
    w,h,maximum = map(int,tokens[1:4])
    if not (w>0 and h>0 and w*h<=MAX_PIXELS and 1<=maximum<=65535 and len(tokens)==4+w*h):
        raise ValueError('Invalid PGM dimensions or maximum')
    pixels = list(map(int,tokens[4:]))
    if any(p<0 or p>maximum for p in pixels):
        raise ValueError('Pixel out of range')
    normalized = [p/maximum for p in pixels]
    avg = mean(normalized)
    return Visual(avg,math.sqrt(mean((p-avg)**2 for p in normalized)))


def audio_features(path):
    """Read mono signed 16-bit PCM WAV, at most ten seconds."""
    with open(path,'rb') as source:
        if source.seek(0,2)>MAX_BYTES:
            raise ValueError('Audio file too large')
        source.seek(0)
        with wave.open(source,'rb') as f:
            n,rate = f.getnframes(),f.getframerate()
            if f.getnchannels()!=1 or f.getsampwidth()!=2 or not (1<=rate<=48000 and 1<=n<=rate*10):
                raise ValueError('Expected mono 16-bit PCM WAV, at most ten seconds')
            raw = f.readframes(n)
    if len(raw)!=2*n:
        raise ValueError('Truncated PCM data')
    samples = [v[0]/32768 for v in struct.iter_unpack('<h',raw)]
    rms = math.sqrt(mean(v*v for v in samples))
    crossings = sum((a<0)!=(b<0) for a,b in zip(samples,samples[1:]))
    return Audio(rms,crossings/max(1,n-1))


def stimulus(visual,audio):
    """Map two physical signal features to abstract A-D bins, not human traits."""
    if not isinstance(visual,Visual) or not isinstance(audio,Audio):
        raise ValueError('Both modalities required')
    features = (visual.brightness,visual.contrast,audio.rms,audio.zero_crossings)
    if not all(math.isfinite(x) and 0<=x<=1 for x in features):
        raise ValueError('Invalid normalized features')
    return 'ABCD'[2*int(visual.brightness>=.5)+int(audio.rms>=.25)]


def perceive(image,wav):
    v,a = visual_features(image),audio_features(wav)
    return {'visual':asdict(v),'audio':asdict(a),'stimulus':stimulus(v,a)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--image',type=Path,required=True)
    p.add_argument('--audio',type=Path,required=True)
    args = p.parse_args()
    try:
        print(json.dumps(perceive(args.image,args.audio),indent=2,allow_nan=False))
    except (OSError,ValueError,wave.Error,EOFError) as e:
        p.error(str(e))


if __name__ == '__main__':
    main()
