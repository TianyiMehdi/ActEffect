"""The real-robot Cosmos baseline uses a video backbone."""


def get_world_model(config):
    from .CosmoPredict2 import _CosmoPredict2_Interface

    return _CosmoPredict2_Interface(config)
