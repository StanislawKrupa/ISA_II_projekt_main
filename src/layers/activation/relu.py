from src.layers.base import Layer
from src.types import Array


class ReLU(Layer):
    def __init__(self, name: str | None = None):
        super().__init__(name=name)
        self.built = True

    def build(self, input_shape: tuple):
        pass

    def forward(self, x: Array, training: bool = True, **kwargs) -> Array:
        self.input = x
        return self.xp.maximum(0, x)

    def backward(self, output_gradient: Array) -> Array:
        assert self.input is not None
        # keep the gradient's dtype (astype(float) would silently promote float32 gradients to float64)
        relu_gradient = (self.input > 0).astype(output_gradient.dtype)
        return output_gradient * relu_gradient
