from .am_dconv_bilstm import AMDConvBiLSTM
from .attention import AttentionBiLSTM
from .bilstm import BiLSTMClassifier
from .cnn_bilstm import CNNBiLSTMClassifier
from .dconv_bilstm import DConvBiLSTMClassifier
from .lstm import LSTMClassifier


MODEL_REGISTRY = {
    "lstm": LSTMClassifier,
    "bilstm": BiLSTMClassifier,
    "cnn_bilstm": CNNBiLSTMClassifier,
    "dconv_bilstm": DConvBiLSTMClassifier,
    "attention": AttentionBiLSTM,
    "am_dconv_bilstm": AMDConvBiLSTM,
}


def build_model(name: str, input_size: int = 6, num_classes: int = 4, **kwargs):
    if name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model '{name}'. Choices: {sorted(MODEL_REGISTRY)}")
    return MODEL_REGISTRY[name](input_size=input_size, num_classes=num_classes, **kwargs)
