"""
Pacote principal do Sistema de Deteção de Intrusões
baseado na Teoria do Perigo e no Algoritmo da Célula Dendrítica.
"""

from .core import (
    DCA,
    SAMPLING_RANDOM_K,
    SUPPORTED_SAMPLING_STRATEGIES,
    DendriticCell,
    SignalWeights,
)
from .pipeline import (
    DCA_STATE_ATTACK,
    DCA_STATE_INCONCLUSIVE,
    DCA_STATE_NORMAL,
    classify_mcav,
    run_dca_pipeline,
    state_to_binary_prediction,
)
from .signals import (
    extract_signals_row,
)

__all__ = [
    "DCA",
    "DendriticCell",
    "SignalWeights",
    "SAMPLING_RANDOM_K",
    "SUPPORTED_SAMPLING_STRATEGIES",
    "extract_signals_row",
    "run_dca_pipeline",
    "classify_mcav",
    "state_to_binary_prediction",
    "DCA_STATE_ATTACK",
    "DCA_STATE_INCONCLUSIVE",
    "DCA_STATE_NORMAL",
]
