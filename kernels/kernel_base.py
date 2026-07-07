"""Base class for MiCoTile TileLang kernels.

Adapted from ``tileops.kernels.kernel_base.Kernel``: each kernel subclass
wraps a ``@tilelang.jit``-compiled function, provides ``default_config``,
``autotune_configs``, and a full autotuning pipeline.

Changelog (Phase 1A):
- Ported real autotune() from TileOPs kernel_base.py
- Added _autotune_initial_kwargs() for TileLang 0.1.11 JIT binding
- Added _AUTOTUNE_PARAM_ALIASES for parameter name mapping
- Added autotune_supply_prog callback support
- Fixed init_config to use per-key fallback instead of full overwrite
"""

from abc import ABC, abstractmethod
from typing import Any, Callable, Optional

import torch


def get_sm_version() -> int:
    """Return the SM version of the first visible CUDA GPU, or 0 if none."""
    if not torch.cuda.is_available():
        return 0
    major, minor = torch.cuda.get_device_capability(0)
    return major * 10 + minor


class Kernel(ABC):
    """Abstract base for a TileLang-compiled GPU kernel.

    Subclasses must set:
      - ``dtype`` (torch.dtype) — the compute dtype.
      - ``kernel`` (Callable) — a ``@tilelang.jit``-decorated factory.
      - ``default_config`` (property) — dict of tile / thread parameters.
      - ``forward(*args)`` — execute the compiled kernel.

    Optional:
      - ``autotune_configs`` — list of candidate config dicts.
      - ``autotune_supply_prog`` — callback for scalar-parameter kernels.
      - ``supported_archs`` — list of SM versions (e.g. [80, 86, 90]).
    """

    dtype: Optional[torch.dtype] = None
    config: dict[str, Any]
    autotune_configs: Optional[list[dict]] = None
    autotune_supply_prog: Optional[Callable] = None
    supported_archs: Optional[list[int]] = None
    kernel: Callable

    # Map TileLang JIT parameter names to our config keys.
    # e.g. when the JIT function has ``threads_arg``, we look up ``threads``.
    _AUTOTUNE_PARAM_ALIASES: dict[str, str] = {
        "threads_arg": "threads",
        "npt_arg": "num_per_thread",
        "num_per_thread_arg": "num_per_thread",
    }

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.config = {}
        self._compiled_fn: Optional[Callable] = None

    # ------------------------------------------------------------------
    # Config
    # ------------------------------------------------------------------

    @property
    def default_config(self) -> dict[str, Any]:
        return {}

    def init_config(
        self,
        config: Optional[dict[str, Any]] = None,
        tune: bool = False,
    ) -> None:
        """Merge *config* over *default_config*; optionally auto-tune."""
        if tune and self.autotune_configs is None:
            import warnings
            warnings.warn(
                f"{self.__class__.__name__} has no autotune_configs; "
                f"falling back to default_config.",
            )
            tune = False

        if tune:
            if config is not None:
                import warnings
                warnings.warn(
                    "Both 'config' and 'tune' are set. "
                    "'config' will be ignored in favor of autotuning.",
                )
            self.autotune()
        elif config is not None:
            # Per-key fallback: merge config over defaults key by key,
            # so partial configs don't silently drop default keys.
            for k, v in self.default_config.items():
                self.config[k] = config[k] if config.get(k) is not None else v
        else:
            self.config = dict(self.default_config)

        print(f"{self.__class__.__name__} initialized with config: {self.config}")

    # ------------------------------------------------------------------
    # Dtype helpers
    # ------------------------------------------------------------------

    @property
    def dtype_str(self) -> str:
        """TileLang dtype string (e.g. ``"float16"``)."""
        return self.dtype_to_str(self.dtype)

    @staticmethod
    def dtype_to_str(dtype: torch.dtype) -> str:
        return str(dtype).split(".")[-1]

    # ------------------------------------------------------------------
    # Auto-tuning
    # ------------------------------------------------------------------

    def _autotune_initial_kwargs(
        self,
        kernel: Optional[Callable] = None,
        config: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        """Return initial JIT kwargs for TileLang autotuner binding.

        TileLang 0.1.11 validates/binds the JIT signature before candidate
        configs are applied.  Passing the kernel's default config keeps
        required tunable parameters bindable while the autotuner still
        overrides them with each candidate config during benchmarking.
        """
        source = self.default_config if config is None else config
        if not source:
            return {}

        jit_kernel = getattr(self, "kernel", None) if kernel is None else kernel
        signature = getattr(jit_kernel, "signature", None)
        parameters = getattr(signature, "parameters", None)
        if parameters is None:
            return dict(source)

        kwargs: dict[str, Any] = {}
        for name in parameters:
            if name in source:
                kwargs[name] = source[name]
                continue
            alias = self._AUTOTUNE_PARAM_ALIASES.get(name)
            if alias is not None and alias in source:
                kwargs[name] = source[alias]
        return kwargs

    def autotune(self, warmup: int = 25, rep: int = 50) -> None:
        """Run auto-tune over ``autotune_configs`` and store best config."""
        if self.autotune_configs is None:
            return  # kernel doesn't support autotuning

        if not hasattr(self, "kernel") or self.kernel is None:
            raise AttributeError(
                f"Cannot autotune {self.__class__.__name__}: "
                f"'self.kernel' is not set. "
                "Set 'self.kernel' in __init__ before calling "
                "init_config with tune=True."
            )

        from tilelang.autotuner import autotune

        print(f"Start autotuning {self.__class__.__name__}...")

        # Apply autotune decorator to the kernel function.
        # Pass do_not_specialize so TileLang 0.1.11 excludes the seeded JIT
        # parameters from the cache key; without this, providing the default
        # config values below would cause the autotuner to treat them as
        # "already tuned" and skip the benchmarking sweep entirely
        # (returning config=None).
        tunable_params = list(self._autotune_initial_kwargs(self.kernel).keys())
        autotune_kwargs: dict[str, Any] = dict(
            configs=self.autotune_configs, warmup=warmup, rep=rep,
        )
        if tunable_params:
            autotune_kwargs["do_not_specialize"] = tunable_params
        if self.autotune_supply_prog is not None:
            autotune_kwargs["supply_prog"] = self.autotune_supply_prog

        autotuned_kernel_fn = autotune(**autotune_kwargs)(self.kernel)

        # Seed required tunable JIT parameters for TileLang's pre-autotune
        # validation/binding step.  Candidate configs still override these
        # initial values during the actual autotune run.
        tuned_kernel = autotuned_kernel_fn(
            **self._autotune_initial_kwargs(self.kernel),
        )

        # Extract and store the best config
        self.config = tuned_kernel.config
        print(f"Best config: {self.config}")

    # ------------------------------------------------------------------
    # Abstract interface
    # ------------------------------------------------------------------

    @abstractmethod
    def forward(self, *args: Any, **kwargs: Any) -> Any:
        """Execute the kernel on the given inputs."""
        ...

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.forward(*args, **kwargs)
