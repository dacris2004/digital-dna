"""Optional local WAV transcription using a trusted installed whisper.cpp CLI."""
import argparse
import subprocess
import tempfile
import wave
from pathlib import Path


def transcribe(audio,model,executable='whisper-cli',runner=subprocess.run):
    audio,model=Path(audio).resolve(),Path(model).resolve()
    if not audio.is_file() or audio.stat().st_size>4_000_000 or not model.is_file():
        raise ValueError('Existing short WAV and local model files required')
    with wave.open(str(audio),'rb') as f:
        if f.getnchannels()!=1 or f.getsampwidth()!=2 or f.getframerate()!=16000 or not 1<=f.getnframes()<=480000:
            raise ValueError('Expected 16 kHz mono PCM16 WAV, at most 30 seconds')
    with tempfile.TemporaryDirectory(prefix='dna-speech-') as tmp:
        output=Path(tmp)/'transcript'
        runner([executable,'-m',str(model),'-f',str(audio),'-l','ro','-otxt','-of',str(output)],
               check=True,timeout=120,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        with output.with_suffix('.txt').open('rb') as f:
            raw=f.read(4097)
        if len(raw)>4096:
            raise ValueError('Transcript too large')
        return raw.decode('utf-8').strip()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('audio')
    p.add_argument('--model',required=True)
    p.add_argument('--executable',default='whisper-cli')
    a=p.parse_args()
    try:
        print(transcribe(a.audio,a.model,a.executable))
    except (OSError,ValueError,wave.Error,EOFError,subprocess.SubprocessError) as exc:
        p.error(f'Transcription unavailable: {type(exc).__name__}')


if __name__=='__main__':
    main()
