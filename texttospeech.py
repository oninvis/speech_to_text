import pyttsx3
_engine = None

def init_tts(rate: int = 150, volume: float = 1.0):
    global _engine
    if _engine is None:
        # 1) initialize
        _engine = pyttsx3.init()
        # 2) pick your voice
        voices = _engine.getProperty('voices')            
        #if 0 <= voice_idx < len(voices):
        #    _engine.setProperty('voice', voices[voice_idx].id)
        # 3) set rate & volume
        _engine.setProperty('rate', rate)
        _engine.setProperty('volume', volume)

def speak(text: str):
    """Speak the given text (non-blocking)."""
    if _engine is None:
        init_tts()
    _engine.say(text)
    _engine.runAndWait()

