"""Qwen3-VL is the shared backbone for the retained VLA recipes."""


def get_vlm_model(config):
    from .QWen3 import _QWen3_VL_Interface

    return _QWen3_VL_Interface(config)
