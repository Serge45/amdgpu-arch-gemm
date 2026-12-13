from __future__ import annotations
from typing import Dict, Optional, Tuple
import tomli_w

try:
    import tomllib
except ImportError:  # Python < 3.11
    import tomli as tomllib


class KernelSelector:
    """
    Two-tier Size -> Kernel selector for GemmKernelBundle TOML catalogs:
    1. Exact lookup in `[dispatch]` ("MxNxK" -> kernel_name).
    2. Analytical CU/tile heuristic fallback across all bundled kernels.
    """

    def __init__(
        self,
        kernels: Dict[str, dict],
        dispatch: Optional[Dict[str, str]] = None,
        num_cus: int = 304,
    ):
        self.kernels = dict(kernels)
        self.dispatch = dict(dispatch) if dispatch else {}
        self.num_cus = int(num_cus)

    @classmethod
    def from_toml(cls, toml_path: str, num_cus: int = 304) -> "KernelSelector":
        """Loads a multi-kernel bundle TOML catalog and returns a KernelSelector."""
        with open(toml_path, "rb") as f:
            data = tomllib.load(f)
        if "kernels" in data and isinstance(data["kernels"], dict):
            kernels = data["kernels"]
        else:
            name = data.get("name") or "generated_gemm"
            kernels = {name: data}
        dispatch = data.get("dispatch", {})
        return cls(kernels=kernels, dispatch=dispatch, num_cus=num_cus)

    def select(
        self,
        m: int,
        n: int,
        k: int,
        trans_a: Optional[bool] = None,
        trans_b: Optional[bool] = None,
    ) -> Tuple[str, str]:
        """
        Selects the best kernel for (m, n, k).
        Returns (kernel_name, source) where source is "dispatch" or "heuristic".
        """
        if not self.kernels:
            raise ValueError("No kernels available in KernelSelector")

        key = f"{m}x{n}x{k}"
        if key in self.dispatch and self.dispatch[key] in self.kernels:
            return self.dispatch[key], "dispatch"

        eligible = []
        for name, cfg in self.kernels.items():
            depth_k = int(cfg.get("depth_k", 1))
            if depth_k > 0 and (k % depth_k) != 0:
                continue
            if trans_a is not None and bool(cfg.get("trans_a", True)) != bool(trans_a):
                continue
            if trans_b is not None and bool(cfg.get("trans_b", False)) != bool(trans_b):
                continue
            eligible.append((name, cfg))

        if not eligible:
            eligible = list(self.kernels.items())

        best_name = eligible[0][0]
        best_score = -1.0
        for name, cfg in eligible:
            mfma = cfg.get("mfma", [16, 16, 1, 1])
            wg = cfg.get("wave_group", [4, 1])
            wt = cfg.get("wave_tiling", [4, 14])
            bm = int(mfma[0]) * int(wg[0]) * int(wt[0])
            bn = int(mfma[1]) * int(wg[1]) * int(wt[1])
            wgm_xcc = int(cfg.get("wgm_xcc", 1))

            grid_m = (m + bm - 1) // bm
            grid_n = (n + bn - 1) // bn
            grid = grid_m * grid_n
            waves = (grid + self.num_cus - 1) // self.num_cus
            cu_eff = grid / (waves * self.num_cus)
            tile_eff = (m * n) / (grid_m * bm * grid_n * bn)
            ai = (bm * bn) / (bm + bn)
            ai_factor = 0.85 + 0.15 * min(ai / 120.0, 1.0)
            xcc_tie = 1e-4 if ((wgm_xcc > 1) == (waves <= 2 or m < n)) else 0.0
            score = cu_eff * tile_eff * ai_factor + xcc_tie
            if score > best_score:
                best_score = score
                best_name = name

        return best_name, "heuristic"

    def record(self, m: int, n: int, k: int, kernel_name: str) -> None:
        """Records an exact dispatch mapping in memory."""
        if kernel_name not in self.kernels:
            raise ValueError(f"Kernel '{kernel_name}' is not in catalog")
        self.dispatch[f"{m}x{n}x{k}"] = kernel_name

    def save_dispatch(self, toml_path: str) -> None:
        """Persists the current dispatch table back into the bundle TOML file."""
        with open(toml_path, "rb") as f:
            data = tomllib.load(f)
        data["dispatch"] = dict(self.dispatch)
        with open(toml_path, "wb") as f:
            tomli_w.dump(data, f)
