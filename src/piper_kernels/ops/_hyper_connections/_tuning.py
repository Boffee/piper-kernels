"""Shared pure-Python tuning schemas and math helpers for Hyper-Connections."""

from __future__ import annotations

from dataclasses import dataclass

MHC_PROJ_BLOCK_MS = (16, 32, 64)
MHC_PROJ_BLOCK_KS = (32, 64, 128)
MHC_PROJ_WARP_COUNTS = (2, 4, 8)
MHC_PROJ_REQUIRED_MODES: tuple[tuple[bool, bool], ...] = (
    (False, False),
    (False, True),
    (True, False),
)


def next_pow2(n: int) -> int:
    """Return the smallest power of two ``>= n`` (minimum ``1``)."""
    return 1 << (n - 1).bit_length() if n > 1 else 1


def floor_pow2(n: int) -> int:
    """Return the largest power of two ``<= n`` (minimum ``1``)."""
    return 1 << (n.bit_length() - 1) if n > 1 else 1


def is_power_of_two(n: int) -> bool:
    """Return whether ``n`` is a positive power of two."""
    return type(n) is int and n > 0 and (n & (n - 1)) == 0


def clamp_pow2_split_k(desired_sk: int, *, flat_dim: int, block_k: int) -> int:
    """Clamp ``desired_sk`` to at most half the ``block_k`` tiles and floor to a power of two."""
    if flat_dim < 2 * block_k:
        return 1
    max_k_splits = max(1, (flat_dim + block_k - 1) // block_k)
    return floor_pow2(min(desired_sk, max(1, max_k_splits // 2)))


def default_up_block_h(block_g: int) -> int:
    """Return the default packed ``up_block_h`` width for power-of-two stream count ``block_g``."""
    return max(16 // block_g, 4) if block_g <= 4 else max(16 // block_g, 2)


@dataclass(frozen=True, slots=True)
class MhcProjConfig:
    """Tile and launch knobs for ``mhc_rms_proj_kernel``."""

    block_m: int
    block_k: int
    num_warps: int
    num_stages: int


@dataclass(frozen=True, slots=True)
class MhcProjRule:
    """Precision-mode and ``block_n`` threshold rule selecting an ``MhcProjConfig``."""

    cfg: MhcProjConfig
    use_ieee_dot: bool = False
    split_fp32_w: bool = False
    max_block_n: int | None = None


@dataclass(frozen=True, slots=True)
class MhcProjTuning:
    """Ordered ``mhc_rms_proj_kernel`` rule table."""

    rules: tuple[MhcProjRule, ...]


def match_mhc_proj_config(
    tuning: MhcProjTuning,
    *,
    use_ieee_dot: bool,
    split_fp32_w: bool,
    block_n: int,
) -> MhcProjConfig:
    """Return the first ``MhcProjRule`` matching precision flags and ``block_n``."""
    for rule in tuning.rules:
        if (
            rule.use_ieee_dot == use_ieee_dot
            and rule.split_fp32_w == split_fp32_w
            and (rule.max_block_n is None or block_n <= rule.max_block_n)
        ):
            return rule.cfg
    raise ValueError(
        f"No matching mhc_proj rule for use_ieee_dot={use_ieee_dot}, "
        f"split_fp32_w={split_fp32_w}, block_n={block_n}"
    )


def validate_mhc_proj_config(cfg: MhcProjConfig, *, label: str) -> None:
    """Validate physical tile and launch bounds for an ``MhcProjConfig``."""
    if type(cfg.block_m) is not int or cfg.block_m not in MHC_PROJ_BLOCK_MS:
        raise ValueError(f"{label}: block_m must be in {MHC_PROJ_BLOCK_MS}, got {cfg.block_m!r}")
    if type(cfg.block_k) is not int or cfg.block_k not in MHC_PROJ_BLOCK_KS:
        raise ValueError(f"{label}: block_k must be in {MHC_PROJ_BLOCK_KS}, got {cfg.block_k!r}")
    if type(cfg.num_warps) is not int or cfg.num_warps not in MHC_PROJ_WARP_COUNTS:
        raise ValueError(
            f"{label}: num_warps must be in {MHC_PROJ_WARP_COUNTS}, got {cfg.num_warps!r}"
        )
    if type(cfg.num_stages) is not int or not (1 <= cfg.num_stages <= 4):
        raise ValueError(f"{label}: num_stages must be in [1, 4], got {cfg.num_stages!r}")


def validate_mhc_proj_tuning(tuning: MhcProjTuning, *, label: str) -> None:
    """Validate every rule and verify catch-all coverage for all reachable ``mhc_proj`` modes."""
    if not tuning.rules:
        raise ValueError(f"{label}: rules must be non-empty")
    catch_alls: set[tuple[bool, bool]] = set()
    for idx, rule in enumerate(tuning.rules):
        rule_label = f"{label}.rules[{idx}]"
        if type(rule.use_ieee_dot) is not bool:
            raise ValueError(
                f"{rule_label}: use_ieee_dot must be a bool, got {rule.use_ieee_dot!r}"
            )
        if type(rule.split_fp32_w) is not bool:
            raise ValueError(
                f"{rule_label}: split_fp32_w must be a bool, got {rule.split_fp32_w!r}"
            )
        if rule.use_ieee_dot and rule.split_fp32_w:
            raise ValueError(f"{rule_label}: use_ieee_dot and split_fp32_w are mutually exclusive")
        if rule.max_block_n is not None and (
            not is_power_of_two(rule.max_block_n) or rule.max_block_n < 16
        ):
            raise ValueError(
                f"{rule_label}: max_block_n must be None or a power of two >= 16, "
                f"got {rule.max_block_n!r}"
            )
        validate_mhc_proj_config(rule.cfg, label=f"{rule_label}.cfg")
        if rule.max_block_n is None:
            catch_alls.add((rule.use_ieee_dot, rule.split_fp32_w))
    missing = [mode for mode in MHC_PROJ_REQUIRED_MODES if mode not in catch_alls]
    if missing:
        raise ValueError(f"{label}: missing catch-all rules for precision modes {missing}")


__all__ = [
    "MHC_PROJ_BLOCK_KS",
    "MHC_PROJ_BLOCK_MS",
    "MHC_PROJ_REQUIRED_MODES",
    "MHC_PROJ_WARP_COUNTS",
    "MhcProjConfig",
    "MhcProjRule",
    "MhcProjTuning",
    "clamp_pow2_split_k",
    "default_up_block_h",
    "floor_pow2",
    "is_power_of_two",
    "match_mhc_proj_config",
    "next_pow2",
    "validate_mhc_proj_config",
    "validate_mhc_proj_tuning",
]
