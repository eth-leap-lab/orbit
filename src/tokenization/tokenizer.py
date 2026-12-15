"""The interface every tokenizer implements (the same as in lantern, plus `load`)."""

from abc import ABC, abstractmethod

import numpy as np

from src.data.particles import Particles


class Tokenizer(ABC):
    """Particles -> token ids -> particles, in physical units on both sides.

    ids: int array (N, T, S). T tokens per event, S numbers per token (S > 1 for e.g. one
    number per field, or residual quantisation). Number s is in [0, codebook[s]). Unused
    tokens are -1, at the end of the event and in all S numbers.
    """

    name: str
    # True if decoded particle i is original particle i (needed to compare them one by one).
    order_preserving: bool

    @abstractmethod
    def fit(self, particles: Particles) -> None:
        """Learn from training events. A network can also be trained elsewhere and loaded."""

    @abstractmethod
    def encode(self, particles: Particles) -> np.ndarray: ...

    @abstractmethod
    def decode(self, ids: np.ndarray) -> Particles:
        """Fields the tokenizer does not reconstruct are left out of `values`."""

    @abstractmethod
    def meta(self) -> dict:
        """At least method, order_preserving and codebook (a list of S sizes)."""

    @abstractmethod
    def save(self, path: str) -> None: ...

    @abstractmethod
    def load(self, path: str) -> None: ...
