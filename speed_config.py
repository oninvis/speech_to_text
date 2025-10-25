"""
Speed optimization configuration for voice assistant.

This file contains different speed presets and optimization settings.
"""

# Speed Presets
SPEED_PRESETS = {
    "ultra_fast": {
        "model_name": "microsoft/DialoGPT-small",
        "max_tokens": 50,
        "silence_duration": 1.5,
        "tts_rate": 200,
        "use_quantization": True,
        "use_streaming": True,
        "description": "Maximum speed, minimal accuracy"
    },
    
    "fast": {
        "model_name": "microsoft/DialoGPT-medium", 
        "max_tokens": 100,
        "silence_duration": 2.0,
        "tts_rate": 180,
        "use_quantization": True,
        "use_streaming": True,
        "description": "Fast speed, good accuracy"
    },
    
    "balanced": {
        "model_name": "microsoft/DialoGPT-large",
        "max_tokens": 150,
        "silence_duration": 2.5,
        "tts_rate": 160,
        "use_quantization": False,
        "use_streaming": False,
        "description": "Balanced speed and accuracy"
    },
    
    "accurate": {
        "model_name": "Qwen/Qwen2-0.5B",
        "max_tokens": 200,
        "silence_duration": 3.0,
        "tts_rate": 150,
        "use_quantization": False,
        "use_streaming": False,
        "description": "High accuracy, slower speed"
    }
}

# Model-specific optimizations
MODEL_OPTIMIZATIONS = {
    "microsoft/DialoGPT-small": {
        "torch_dtype": "float16",
        "low_cpu_mem_usage": True,
        "use_cache": True,
        "do_sample": False,
        "temperature": 0.1
    },
    
    "microsoft/DialoGPT-medium": {
        "torch_dtype": "float16", 
        "low_cpu_mem_usage": True,
        "use_cache": True,
        "do_sample": True,
        "temperature": 0.7
    },
    
    "microsoft/DialoGPT-large": {
        "torch_dtype": "auto",
        "low_cpu_mem_usage": True,
        "use_cache": True,
        "do_sample": True,
        "temperature": 0.8
    },
    
    "Qwen/Qwen2-0.5B": {
        "torch_dtype": "auto",
        "low_cpu_mem_usage": True,
        "use_cache": True,
        "do_sample": True,
        "temperature": 0.9
    }
}

# Audio processing optimizations
AUDIO_OPTIMIZATIONS = {
    "ultra_fast": {
        "chunk_size": 2000,
        "silence_threshold": 300,
        "silence_duration": 1.0,
        "frame_rate": 16000
    },
    
    "fast": {
        "chunk_size": 3000,
        "silence_threshold": 400,
        "silence_duration": 1.5,
        "frame_rate": 16000
    },
    
    "balanced": {
        "chunk_size": 4000,
        "silence_threshold": 500,
        "silence_duration": 2.0,
        "frame_rate": 16000
    }
}

def get_preset(preset_name: str = "fast"):
    """Get optimization preset by name"""
    return SPEED_PRESETS.get(preset_name, SPEED_PRESETS["fast"])

def get_model_optimizations(model_name: str):
    """Get model-specific optimizations"""
    return MODEL_OPTIMIZATIONS.get(model_name, MODEL_OPTIMIZATIONS["microsoft/DialoGPT-small"])

def get_audio_optimizations(preset_name: str = "fast"):
    """Get audio processing optimizations"""
    return AUDIO_OPTIMIZATIONS.get(preset_name, AUDIO_OPTIMIZATIONS["fast"])
