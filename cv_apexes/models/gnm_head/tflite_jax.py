"""Run GNM's TFLite networks with JAX, so that they use CUDA. Imported only on Modal.

Upstream runs the landmark and regression networks with LiteRT, whose GPU path is WebGPU on
Vulkan. Modal's containers offer CUDA but not Vulkan (its "graphics" capability needs a higher
plan), and LiteRT on the CPU takes seconds per network call. The networks are plain float32 graphs
with fixed shapes, so ``JaxBackend`` evaluates the same operators and weights in JAX, which GNM's
fitter needs anyway. It covers the operators these files use and refuses any other.
"""

from collections.abc import Callable, Mapping
from functools import partial
from pathlib import Path
from typing import Any, Self

import jax
import jax.numpy as jnp
import numpy as np
from ai_edge_litert import schema_py_generated as schema
from ai_edge_litert.tools import flatbuffer_utils
from gnm.prediction.predictors.backends import base

OPERATORS = {v: k for k, v in vars(schema.BuiltinOperator).items() if isinstance(v, int)}
DTYPES = {
    schema.TensorType.FLOAT32: np.float32,
    schema.TensorType.INT32: np.int32,
    schema.TensorType.UINT8: np.uint8,
    schema.TensorType.BOOL: np.bool_,
}
UNARY: dict[str, Callable] = {
    "ABS": jnp.abs,
    "COS": jnp.cos,
    "EXP": jnp.exp,
    "LOG": jnp.log,
    "NEG": jnp.negative,
    "RELU": jax.nn.relu,
    "RSQRT": jax.lax.rsqrt,
    "SIGN": jnp.sign,
    "SIN": jnp.sin,
    "SQUARE": jnp.square,
}
BINARY: dict[str, Callable] = {
    "ADD": jnp.add,
    "DIV": jnp.divide,
    "GREATER_EQUAL": jnp.greater_equal,
    "LESS": jnp.less,
    "LESS_EQUAL": jnp.less_equal,
    "MAXIMUM": jnp.maximum,
    "MINIMUM": jnp.minimum,
    "MUL": jnp.multiply,
    "SUB": jnp.subtract,
}


def _activation(x: jax.Array, options: Any) -> jax.Array:  # noqa: ANN401
    kind = getattr(options, "fusedActivationFunction", 0)
    if kind == schema.ActivationFunctionType.NONE:
        return x
    if kind == schema.ActivationFunctionType.RELU:
        return jax.nn.relu(x)
    raise NotImplementedError(f"TFLite activation {kind}")


def _convolution(name: str, args: list, options: Any) -> jax.Array:  # noqa: ANN401
    x, kernel = args[:2]
    if name == "DEPTHWISE_CONV_2D":  # (1, H, W, out) -> (out, H, W, 1), one group per channel
        kernel, groups = jnp.transpose(kernel, (3, 1, 2, 0)), x.shape[-1]
    else:
        groups = 1
    y = jax.lax.conv_general_dilated(
        x,
        kernel,
        window_strides=(options.strideH, options.strideW),
        padding="SAME" if options.padding == schema.Padding.SAME else "VALID",
        rhs_dilation=(options.dilationHFactor, options.dilationWFactor),
        dimension_numbers=("NHWC", "OHWI", "NHWC"),
        feature_group_count=groups,
    )
    return y + args[2] if len(args) > 2 else y


def _apply(name: str, args: list, options: Any, dtype: type) -> Any:  # noqa: ANN401
    """Evaluate one operator; shapes, axes and permutations arrive as NumPy constants."""
    if name in UNARY:
        return UNARY[name](args[0])
    if name in BINARY:
        return _activation(BINARY[name](args[0], args[1]), options)
    x = args[0]
    match name:
        case "BATCH_MATMUL":
            a = jnp.swapaxes(x, -1, -2) if options.adjX else x
            b = jnp.swapaxes(args[1], -1, -2) if options.adjY else args[1]
            return a @ b
        case "CAST":
            return x.astype(dtype)
        case "CONCATENATION":
            return _activation(jnp.concatenate(args, axis=options.axis), options)
        case "CONV_2D" | "DEPTHWISE_CONV_2D":
            return _activation(_convolution(name, args, options), options)
        case "FULLY_CONNECTED":
            if not options.keepNumDims:
                x = x.reshape(-1, args[1].shape[-1])
            y = x @ args[1].T
            return _activation(y + args[2] if len(args) > 2 else y, options)
        case "GELU":
            return jax.nn.gelu(x, approximate=options.approximate)
        case "MEAN":
            axes = tuple(int(axis) for axis in np.atleast_1d(args[1]))
            return jnp.mean(x, axis=axes, keepdims=options.keepDims)
        case "PACK":
            return jnp.stack(args, axis=options.axis)
        case "RESHAPE":
            return x.reshape([int(n) for n in args[1]])
        case "SELECT":
            return jnp.where(x, args[1], args[2])
        case "SLICE":
            sizes = [
                n - begin if size == -1 else size
                for n, begin, size in zip(x.shape, args[1], args[2], strict=True)
            ]
            return jax.lax.dynamic_slice(x, args[1], [int(size) for size in sizes])
        case "SOFTMAX":
            return jax.nn.softmax(options.beta * x, axis=-1)
        case "SPLIT":
            return jnp.split(args[1], options.numSplits, axis=int(x))
        case "TRANSPOSE":
            return jnp.transpose(x, [int(axis) for axis in args[1]])
    raise NotImplementedError(f"TFLite operator {name}")


class _Signature:
    """One entry point of the file: its subgraph, its weights on the device and its call."""

    def __init__(self, model: Any, definition: Any) -> None:  # noqa: ANN401
        self.graph = model.subgraphs[definition.subgraphIndex]
        self.inputs = {t.name.decode(): t.tensorIndex for t in definition.inputs}
        self.outputs = {t.name.decode(): t.tensorIndex for t in definition.outputs}
        codes = [max(c.builtinCode, c.deprecatedBuiltinCode) for c in model.operatorCodes]
        self.names = [OPERATORS[codes[op.opcodeIndex]] for op in self.graph.operators]
        self.constants: dict[int, np.ndarray] = {}  # small ones: shapes, axes, permutations
        weights: dict[int, np.ndarray] = {}
        for index, tensor in enumerate(self.graph.tensors):
            data = model.buffers[tensor.buffer].data
            if data is None or len(data) == 0:
                continue
            array = np.asarray(data, np.uint8).view(DTYPES[tensor.type]).reshape(self.shape(index))
            group = weights if array.dtype == np.float32 else self.constants
            group[index] = array
        self.weights = jax.device_put(weights)
        self.call = jax.jit(self._evaluate)

    def shape(self, index: int) -> tuple[int, ...]:
        shape = self.graph.tensors[index].shape
        return tuple(int(n) for n in shape) if shape is not None else ()

    def specs(self, tensors: Mapping[str, int]) -> dict[str, base.ArraySpec]:
        return {
            name: base.ArraySpec(
                shape=self.shape(index), dtype=np.dtype(DTYPES[self.graph.tensors[index].type])
            )
            for name, index in tensors.items()
        }

    def _evaluate(self, weights: dict[int, jax.Array], inputs: dict[str, jax.Array]) -> dict:
        values: dict[int, Any] = {**self.constants, **weights}
        values |= {self.inputs[name]: value for name, value in inputs.items()}
        for name, op in zip(self.names, self.graph.operators, strict=True):
            args = [values[int(i)] for i in op.inputs if i != -1]
            dtype = DTYPES[self.graph.tensors[op.outputs[0]].type]
            result = _apply(name, args, op.builtinOptions, dtype)
            results = result if len(op.outputs) > 1 else [result]
            values |= {int(i): value for i, value in zip(op.outputs, results, strict=True)}
        return {name: values[index] for name, index in self.outputs.items()}


class JaxBackend(base.InferenceBackend):
    """A drop-in for upstream's ``TFLiteBackend`` that runs on JAX's default device."""

    def __init__(self, model: Any) -> None:  # noqa: ANN401
        self._load = {
            d.signatureKey.decode(): partial(_Signature, model, d) for d in model.signatureDefs
        }
        self._signatures: dict[str, _Signature] = {}

    @classmethod
    def from_path(cls, path: Path, *, options: base.BackendOptions | None = None) -> Self:
        """Read the ``model.tflite`` in the checkpoint folder ``path``; ``options`` is unused."""
        return cls(flatbuffer_utils.read_model(str(Path(path) / "model.tflite")))

    def _signature(self, name: str) -> _Signature:
        # signatures share their weights in the file, so only those in use go to the device
        if name not in self._signatures:
            self._signatures[name] = self._load[name]()
        return self._signatures[name]

    def __call__(self, inputs: Mapping[str, np.ndarray], *, signature: str) -> dict:
        """Run ``signature`` on NumPy inputs and return NumPy outputs, both by name."""
        bound = self._signature(signature)
        for name, spec in bound.specs(bound.inputs).items():
            if inputs[name].shape != spec.shape or inputs[name].dtype != spec.dtype:
                raise ValueError(f"{name}: {inputs[name].dtype}{inputs[name].shape}, not {spec}")
        # full float32, as upstream asks of LiteRT's GPU path; JAX may use less by default
        with jax.default_matmul_precision("highest"):
            return jax.device_get(bound.call(bound.weights, dict(inputs)))

    @property
    def signature_names(self) -> tuple[str, ...]:
        """Names of the signatures in the file."""
        return tuple(sorted(self._load))

    def get_input_spec(self, *, signature: str) -> dict[str, base.ArraySpec]:
        """Return the shape and type of each input of ``signature``."""
        bound = self._signature(signature)
        return bound.specs(bound.inputs)

    def get_output_spec(self, *, signature: str) -> dict[str, base.ArraySpec]:
        """Return the shape and type of each output of ``signature``."""
        bound = self._signature(signature)
        return bound.specs(bound.outputs)
