"""
Module that wraps a TensorRT engine so it can be used like a PyTorch model.

This class mirrors the behaviour of ``ModelOnnx`` in that it accepts PyTorch
tensors as input and returns a PyTorch tensor as output, but under the hood
it performs inference with a TensorRT engine.  The engine is loaded from a
``.trt`` file and its bindings are inspected at runtime, so there are no
hard‑coded input or output names.  The first input binding is treated as
the mandatory feature tensor and the second input binding, if present,
corresponds to an optional ``movements`` tensor.  Output bindings are
returned in the order they appear in the engine, with the first output
converted back to a torch tensor for backwards compatibility.  If you need
access to all outputs, you can access the ``forward`` method directly.

Example usage::

    from model_trt import ModelTRT
    import torch

    # Instantiate with the path to a TensorRT engine and whether to use the GPU.
    model = ModelTRT("yolov8s-pose.trt", use_gpu=True)

    # features is a torch.Tensor on CPU; optionally movements can be provided.
    output = model(features)

When ``movements`` is provided, it is passed into the second input binding.
If the engine only defines a single input binding then ``movements`` is
ignored.

This implementation allocates pagelocked host memory and device buffers for
each binding at construction time in a style similar to ``YoloInfer``.  It
assumes the engine has fixed input shapes.  If your engine was built with
dynamic shapes then you may need to adjust the buffer allocation or call
``context.set_binding_shape`` before inference.
"""

from __future__ import annotations

import numpy as np
import torch

try:
    import tensorrt as trt  # type: ignore
    import pycuda.driver as cuda  # type: ignore
    import pycuda.autoinit  # type: ignore  # noqa: F401
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "TensorRT and PyCUDA must be installed to use ModelTRT. "
        "Please install the TensorRT Python bindings and PyCUDA before importing this module."
    ) from exc

from typing import Optional, Dict, Any, Tuple, List


class ModelTRT:
    """A lightweight wrapper around a TensorRT engine for PyTorch‑style inference."""

    def __init__(
        self,
        model_path: str,
        use_gpu: bool = True,
        *,
        input_names: Optional[List[str]] = None,
        output_names: Optional[List[str]] = None,
    ) -> None:
        """
        Parameters
        ----------
        model_path: str
            Filesystem path to the serialized TensorRT engine (``.trt`` file).

        use_gpu: bool, default True
            Whether to run inference on the GPU.  Currently only GPU inference
            is supported.  If set to ``False`` an exception will be raised.

        input_names: list of str, optional
            A list of input binding names to use when mapping the first and
            optional second argument in ``__call__``.  If not provided, the
            engine's input bindings are used in the order returned by the
            engine.  The first name corresponds to the mandatory ``features``
            tensor and the second name (if present) corresponds to an optional
            ``movements`` tensor.

        output_names: list of str, optional
            A list of output binding names to use when returning results.  When
            omitted, all output bindings are returned in the order provided by
            the engine.
        """
        if not use_gpu:
            raise NotImplementedError(
                "ModelTRT currently only supports GPU execution via PyCUDA."
            )

        # Create a TensorRT runtime and load the engine
        self._trt_logger = trt.Logger(trt.Logger.WARNING)
        self._runtime = trt.Runtime(self._trt_logger)
        with open(model_path, "rb") as f:
            engine_data = f.read()
        self._engine = self._runtime.deserialize_cuda_engine(engine_data)
        if self._engine is None:
            raise RuntimeError(f"Failed to deserialize TensorRT engine from {model_path}")

        # Create execution context
        self._context = self._engine.create_execution_context()
        if self._context is None:
            raise RuntimeError("Failed to create TensorRT execution context")

        # Inspect bindings to set up host and device buffers.  We allocate
        # pagelocked memory for efficient transfers in a similar style to
        # ``YoloInfer``.  Bindings are keyed by name with information about
        # their index, size and buffers.
        self._inputs: Dict[str, Dict[str, Any]] = {}
        self._outputs: Dict[str, Dict[str, Any]] = {}
        num_bindings = self._engine.num_bindings
        # Preallocate a list for device pointers; ``execute_v2`` consumes a
        # contiguous array of addresses indexed by binding index.
        self._bindings: List[int] = [0] * num_bindings

        # Determine input and output binding names
        discovered_inputs: List[str] = []
        discovered_outputs: List[str] = []
        for idx in range(num_bindings):
            name = self._engine.get_binding_name(idx)
            is_input = self._engine.binding_is_input(name)
            dtype = trt.nptype(self._engine.get_binding_dtype(name))
            shape = self._engine.get_binding_shape(idx)
            # Replace dynamic dimensions (-1) with 1 for initial allocation;
            # dynamic shapes will require reallocation at call time.
            alloc_shape = tuple(dim if dim > 0 else 1 for dim in shape)
            size = int(np.prod(alloc_shape))
            host_mem = cuda.pagelocked_empty(size, dtype)
            device_mem = cuda.mem_alloc(host_mem.nbytes)
            self._bindings[idx] = int(device_mem)
            entry = {
                "index": idx,
                "host": host_mem,
                "device": device_mem,
                "shape": alloc_shape,
                "dtype": dtype,
            }
            if is_input:
                discovered_inputs.append(name)
                self._inputs[name] = entry
            else:
                discovered_outputs.append(name)
                self._outputs[name] = entry

        # Finalise the order of input and output names.  If explicit names
        # were provided use them, otherwise rely on discovered order.
        self._input_names: List[str] = input_names or discovered_inputs
        self._output_names: List[str] = output_names or discovered_outputs

        # Determine if the second argument (movements) should be used
        self.use_movement_embedding = len(self._input_names) > 1

    def _ensure_capacity(
        self, name: str, requested_shape: Tuple[int, ...], is_input: bool
    ) -> None:
        """Ensure host and device buffers can accommodate the requested shape.

        TensorRT engines are typically built with fixed input and output
        dimensions, in which case the buffers allocated in ``__init__`` will
        suffice.  When dynamic shapes are encountered (for example, batch
        dimension or sequence length), we reallocate the host and device
        memory to fit the new size.  This method is a no‑op if the current
        allocation is already large enough.

        Parameters
        ----------
        name: str
            The binding name to check.
        requested_shape: tuple of ints
            The shape required for this invocation.
        is_input: bool
            Whether the binding is an input or output.  Controls which
            dictionary to update.
        """
        info = (self._inputs if is_input else self._outputs)[name]
        requested_size = int(np.prod(requested_shape))
        current_size = int(np.prod(info["shape"]))
        if requested_size <= current_size:
            return  # existing allocation is sufficient
        # Release current device buffer and allocate a larger one
        info["host"] = cuda.pagelocked_empty(requested_size, info["dtype"])
        info["device"] = cuda.mem_alloc(info["host"].nbytes)
        # Update binding pointer
        self._bindings[info["index"]] = int(info["device"])
        info["shape"] = requested_shape

    def forward(
        self,
        features: np.ndarray,
        movements: Optional[np.ndarray] = None,
    ) -> Dict[str, np.ndarray]:
        """
        Perform inference on the supplied numpy arrays.

        This method copies the provided numpy arrays into the preallocated
        pagelocked host buffers, transfers them to the device, executes the
        TensorRT engine synchronously and copies the outputs back into host
        memory.

        Parameters
        ----------
        features: numpy.ndarray
            The main input tensor.  Its shape must match the shape expected by
            the first input binding or, if the engine supports dynamic input
            shapes, it will be used to resize the binding.

        movements: numpy.ndarray or None, optional
            An optional second input tensor corresponding to a second input
            binding.  If ``use_movement_embedding`` is false then this
            argument is ignored.  When provided the array's shape must
            match the engine's second input binding.

        Returns
        -------
        dict
            A dictionary mapping output binding names to numpy arrays
            containing the inference results.
        """
        # Handle first input (features)
        input0_name = self._input_names[0]
        input0_info = self._inputs[input0_name]
        requested_shape0 = tuple(features.shape)
        # Resize binding if necessary and permitted
        if any(dim < 0 for dim in self._engine.get_binding_shape(input0_info["index"])):
            self._context.set_binding_shape(input0_info["index"], requested_shape0)
            self._ensure_capacity(input0_name, requested_shape0, is_input=True)
        # Flatten features into host buffer
        np.copyto(input0_info["host"], features.reshape(-1))
        cuda.memcpy_htod(input0_info["device"], input0_info["host"])

        # Handle optional second input (movements)
        if self.use_movement_embedding:
            if movements is None:
                raise ValueError(
                    "movements tensor must be provided because the TensorRT engine "
                    "defines more than one input binding"
                )
            input1_name = self._input_names[1]
            input1_info = self._inputs[input1_name]
            requested_shape1 = tuple(movements.shape)
            if any(dim < 0 for dim in self._engine.get_binding_shape(input1_info["index"])):
                self._context.set_binding_shape(input1_info["index"], requested_shape1)
                self._ensure_capacity(input1_name, requested_shape1, is_input=True)
            np.copyto(input1_info["host"], movements.reshape(-1))
            cuda.memcpy_htod(input1_info["device"], input1_info["host"])

        # Execute inference synchronously (blocking)
        self._context.execute_v2(bindings=self._bindings)

        # Copy outputs back into numpy arrays
        outputs: Dict[str, np.ndarray] = {}
        for out_name in self._output_names:
            out_info = self._outputs[out_name]
            # Determine output shape.  If dynamic, use the context shape;
            # otherwise use the static shape from the engine.
            if any(dim < 0 for dim in self._engine.get_binding_shape(out_info["index"])):
                out_shape = tuple(self._context.get_binding_shape(out_info["index"]))
            else:
                out_shape = tuple(self._engine.get_binding_shape(out_info["index"]))
            expected_size = int(np.prod(out_shape))
            # Reallocate output buffer if necessary
            self._ensure_capacity(out_name, out_shape, is_input=False)
            # Copy device to host
            cuda.memcpy_dtoh(out_info["host"], out_info["device"])
            outputs[out_name] = np.array(out_info["host"][:expected_size], copy=True).reshape(out_shape)
        return outputs

    def __call__(
        self,
        features: torch.Tensor,
        movements: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Make the model behave like a callable PyTorch module.

        The call accepts PyTorch tensors, ensures they are on the CPU,
        converts them to NumPy arrays, performs inference and returns the
        first output binding as a ``torch.Tensor``.  This mirrors the
        behaviour of ``ModelOnnx`` so existing test harnesses do not need
        modification when switching between ONNX and TensorRT backends.

        Parameters
        ----------
        features: torch.Tensor
            The primary input tensor.  Must be on the CPU.  If the tensor
            resides on the GPU, it will be moved to the CPU.

        movements: torch.Tensor or None, optional
            Optional second input tensor.  Only used if the engine defines
            more than one input binding.

        Returns
        -------
        torch.Tensor
            A PyTorch tensor containing the data from the first output
            binding.  If you need multiple outputs use the :meth:`forward`
            method directly.
        """
        # Detach and move to CPU if necessary
        features_np = features.detach().cpu().numpy()
        movements_np: Optional[np.ndarray] = None
        if self.use_movement_embedding:
            if movements is None:
                raise ValueError(
                    "movements tensor must be provided because the TensorRT engine "
                    "defines more than one input binding"
                )
            movements_np = movements.detach().cpu().numpy()
        outputs = self.forward(features_np, movements_np)
        # first_output_name = self._output_names[0]
        return torch.tensor(outputs['output'])

    # Properties to expose input and output names for external inspection
    @property
    def input_names(self) -> List[str]:
        """The ordered list of input binding names used by this model."""
        return list(self._input_names)

    @property
    def output_names(self) -> List[str]:
        """The ordered list of output binding names used by this model."""
        return list(self._output_names)