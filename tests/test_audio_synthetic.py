import sys, shutil, wave
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src/audio'))
from audio_quality import inspect_audio

@pytest.mark.parametrize('silent',[True,False])
def test_audio(tmp_path,silent):
    if not shutil.which('ffmpeg'): pytest.skip('FFmpeg not installed')
    p=tmp_path/'fixture.wav'
    samples=np.zeros(32000) if silent else 12000*np.sin(2*np.pi*440*np.arange(32000)/16000)
    with wave.open(str(p),'wb') as w:
        w.setparams((1,2,16000,0,'NONE','not compressed'))
        w.writeframes(samples.astype('<i2').tobytes())
    report=inspect_audio(p)
    assert report['effectively_silent']==silent
