"""OpenNGP：非贪心曲率探测、几何感知预处理与 GRPO 权重空间优化器套件。

本包仅开源泛化能力最强的通用优化器、元调度器与 GRPO 权重空间耦合引擎，
不绑定任何特定模型架构，可直接接入 LLM、Loop Transformer、CNN/ViT、音频/扩散与科学计算模型。

模块分层：
  - Layer 1 核心几何引擎：`router`、`polar`、`soap`、`engine`
  - Layer 2 通用元优化层：`prober`、`scheduler`、`sam`、`governor`、`balancer`
  - Layer 3 GRPO 关联权重空间引擎：`boost`（零显存 Host-RAM GRPO-LAWA / GRPO-Extrap）、
                                    `zoo`（NGPWZoo / 切空间 MicrobatchDeltaWZoo）
"""

from ngp.balancer import (
    DiscEquilibriumConfig,
    NGPDiscriminatorEquilibrium,
    NGPObjectiveBalancer,
    ObjectiveBalancerConfig,
)
from ngp.boost import BoostTelemetry, NGPBoost, NGPBoostConfig, NGPBoostV2Pool
from ngp.engine import MatrixBackend, NGPConfig, NGPOptimizer
from ngp.governor import (
    GovernorTelemetry,
    NGPAdaptiveGovernor,
    NGPAdaptiveGovernorConfig,
    classify_param_family,
)
from ngp.polar import (
    NEWTON_SCHULZ_COEFFS_5,
    POLAR_EXPRESS_COEFFS_5,
    moonlight_rms_scale,
    orthogonalize_batch,
    orthogonalize_matrix,
)
from ngp.prober import NGPProber, NGPProberConfig, StepTelemetry
from ngp.router import RoutingSummary, classify_parameters
from ngp.sam import NGPSAMWrapper, SAMConfig
from ngp.scheduler import MetaGearboxConfig, MetaGearboxEvent, NGPMetaGearboxScheduler
from ngp.soap import soap_matrix_step
from ngp.zoo import (
    DeltaWZooEvent,
    MicrobatchDeltaWZoo,
    MicrobatchDeltaWZooConfig,
    NGPWZoo,
    WZooConfig,
    WZooTelemetry,
)

__version__ = "2.2.0"

__all__ = [
    "__version__",
    # Layer 1: 核心几何与优化器引擎
    "NGPConfig",
    "NGPOptimizer",
    "MatrixBackend",
    "RoutingSummary",
    "classify_parameters",
    "orthogonalize_matrix",
    "orthogonalize_batch",
    "moonlight_rms_scale",
    "soap_matrix_step",
    "POLAR_EXPRESS_COEFFS_5",
    "NEWTON_SCHULZ_COEFFS_5",
    # Layer 2: 非贪心曲率探针、零视界元调度器、ASAM 平坦化与自适应平衡器
    "NGPProber",
    "NGPProberConfig",
    "StepTelemetry",
    "MetaGearboxConfig",
    "MetaGearboxEvent",
    "NGPMetaGearboxScheduler",
    "NGPSAMWrapper",
    "SAMConfig",
    "NGPAdaptiveGovernor",
    "NGPAdaptiveGovernorConfig",
    "GovernorTelemetry",
    "classify_param_family",
    "NGPObjectiveBalancer",
    "ObjectiveBalancerConfig",
    "NGPDiscriminatorEquilibrium",
    "DiscEquilibriumConfig",
    # Layer 3: GRPO 权重空间优化引擎（零显存主机池 + 切空间 Delta W-Zoo）
    "NGPBoost",
    "NGPBoostConfig",
    "NGPBoostV2Pool",
    "BoostTelemetry",
    "NGPWZoo",
    "WZooConfig",
    "WZooTelemetry",
    "MicrobatchDeltaWZoo",
    "MicrobatchDeltaWZooConfig",
    "DeltaWZooEvent",
]
