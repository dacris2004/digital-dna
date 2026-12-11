"""Local, opt-in transcription of a short user-recorded PCM WAV."""
import io
import wave
import tempfile
from pathlib import Path
from speech_input import transcribe

MAX_SECONDS=12
SAMPLE_RATE=16000
MAX_WAV_BYTES=44+MAX_SECONDS*SAMPLE_RATE*2


def validate_wav(raw):
    if not isinstance(raw,bytes) or not 44<len(raw)<=MAX_WAV_BYTES:
        raise ValueError('WAV size outside permitted bounds')
    try:
        with wave.open(io.BytesIO(raw),'rb') as f:
            n=f.getnframes()
            if (f.getnchannels(),f.getsampwidth(),f.getframerate(),f.getcomptype())!=(1,2,SAMPLE_RATE,'NONE'):
                raise ValueError('Expected mono PCM16 16000 Hz WAV')
            if not 4000<=n<=MAX_SECONDS*SAMPLE_RATE:
                raise ValueError('Recording must be 0.25 to 12 seconds')
            samples=f.readframes(n)
            if len(samples)!=2*n:
                raise ValueError('Truncated WAV')
    except (wave.Error,EOFError) as exc:
        raise ValueError('Invalid WAV') from exc
    # Reject exact digital silence, not a speech/identity classifier.
    if not any(samples):
        raise ValueError('No audio signal')
    return n/SAMPLE_RATE


def transcribe_turn(raw,model,executable='whisper-cli',provider=transcribe):
    duration=validate_wav(raw)
    with tempfile.TemporaryDirectory(prefix='dna-voice-') as tmp:
        path=Path(tmp)/'question.wav'
        with path.open('xb') as f:
            f.write(raw)
        transcript=provider(path,model,executable)
    if not isinstance(transcript,str) or not transcript.strip():
        raise ValueError('No transcript returned')
    transcript=transcript.strip()
    if len(transcript)>500:
        raise ValueError('Transcript exceeds 500 characters; record a shorter question')
    if any(ord(c)<32 and c not in '\n\t' for c in transcript):
        raise ValueError('Invalid transcript')
    return {'transcript':transcript,'duration':duration,'language':'ro',
            'submitted_to_chat':False}
