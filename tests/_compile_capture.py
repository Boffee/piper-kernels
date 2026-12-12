"""Inductor capture pass shared by compiler-integration tests."""

import torch
from torch._dynamo.backends.common import aot_autograd
from torch._inductor.custom_graph_pass import CustomInferenceAwareGraphPass


class AotTargetCapture:
    """Record post-AOTAutograd call targets without invoking Inductor C++ codegen."""

    def __init__(self) -> None:
        self.calls = 0
        self.targets: list[object] = []

    def backend(self) -> object:
        def _fw_compiler(
            gm: torch.fx.GraphModule, _example_inputs: list[object]
        ) -> torch.fx.GraphModule:
            self.calls += 1
            self.targets = [node.target for node in gm.graph.nodes if node.op == "call_function"]
            return gm

        return aot_autograd(fw_compiler=_fw_compiler)

    @property
    def target_names(self) -> list[str]:
        """Qualified names of the recorded targets, for string matching."""
        return [str(target) for target in self.targets]


class TargetCapturePass(CustomInferenceAwareGraphPass):
    """Record the call targets of each post-grad inference graph.

    By default the pass returns no uuid, which makes Inductor bypass its FX
    graph cache so the pass runs on every compile. A random uuid would also
    force it to run, but it misses on every run and writes a cache entry that
    nothing can ever read.

    A test that exercises the FX graph cache itself passes a stable
    ``cache_key`` instead. The pass then joins the cache key and a cache hit
    skips it, so such a test must not rely on what the pass records.
    """

    def __init__(self, *, cache_key: bytes | None = None) -> None:
        self.calls = 0
        self.targets: list[object] = []
        self._cache_key = cache_key

    def __call__(self, graph: torch.fx.Graph, is_inference: bool) -> None:
        assert is_inference
        self.calls += 1
        self.targets = [node.target for node in graph.nodes if node.op == "call_function"]

    def wrap_options(self, options: dict[str, object]) -> dict[str, object]:
        """Copy fusion options and append this capture after their post-grad passes."""
        raw = options.get("post_grad_custom_pre_pass")
        passes = () if raw is None else tuple(raw) if isinstance(raw, (list, tuple)) else (raw,)
        return {**options, "post_grad_custom_pre_pass": (*passes, self)}

    @property
    def target_names(self) -> list[str]:
        """Qualified names of the recorded targets, for string matching."""
        return [str(target) for target in self.targets]

    def uuid(self) -> bytes | None:
        return self._cache_key


_AUTO_FUNCTIONALIZED = (
    torch.ops.higher_order.auto_functionalized,
    torch.ops.higher_order.auto_functionalized_v2,
)


class FunctionalTargetCapturePass(TargetCapturePass):
    """Record call targets, naming each functional call by the mutating operator it wraps."""

    def __call__(self, graph: torch.fx.Graph, is_inference: bool) -> None:
        super().__call__(graph, is_inference)
        self.targets = [
            node.args[0] if node.target in _AUTO_FUNCTIONALIZED else node.target
            for node in graph.nodes
            if node.op == "call_function"
        ]
