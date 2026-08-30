# Project RoboOrchard
#
# Copyright (c) 2024-2026 Horizon Robotics. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""BIP3D benchmark-side consumer bridge for ``rope-contract``.

The BIP3D plugin retains projection, camera/proposal token ownership, masks,
and the native attention kernels.  This bridge is deliberately narrow: a
provider session transforms declared operands, BIP3D executes its kernel, and
the provider restores the resulting attention message.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Literal

from torch import Tensor

try:
    from rope_contract import CompatibilityReceipt, CONTRACT_DIGEST, CONTRACT_VERSION
except ImportError as exc:  # pragma: no cover - optional middleware dependency
    CompatibilityReceipt = Any  # type: ignore[assignment,misc]
    CONTRACT_DIGEST = None
    CONTRACT_VERSION = None
    _IMPORT_ERROR = exc
else:
    _IMPORT_ERROR = None

ConsumerMode = Literal["contract", "legacy", "compare"]


@dataclass(frozen=True)
class ConsumerExecution:
    """Native attention output plus optional legacy comparison evidence."""

    output: Tensor
    transformed: Any = None
    legacy_output: Tensor | None = None
    max_abs_diff: float | None = None


class RopeContractConsumer:
    """Bracket a BIP3D attention kernel with a provider session.

    ``attention_kernel`` owns BIP3D's masks and grouping and receives
    transformed Q/K/V.  Legacy behavior remains selectable for rollback.
    """

    adapter_id = "bip3d-rope-contract-consumer"
    adapter_version = "1"

    def __init__(self, session: Any, *, mode: ConsumerMode = "contract") -> None:
        if mode not in {"contract", "legacy", "compare"}:
            raise ValueError(f"unknown BIP3D RoPE consumer mode: {mode!r}")
        if mode in {"contract", "compare"} and not hasattr(session, "transform_inputs"):
            if _IMPORT_ERROR is not None:
                raise RuntimeError("rope_contract is required for contract mode") from _IMPORT_ERROR
            raise TypeError("provider session must expose transform_inputs")
        self.session = session
        self.mode = mode

    def execute(
        self,
        request: Any,
        attention_kernel: Callable[[Tensor, Tensor, Tensor], Tensor],
        *,
        legacy_executor: Callable[[], Tensor] | None = None,
    ) -> ConsumerExecution:
        """Execute BIP3D attention with an explicit legacy/contract selector."""

        if self.mode == "legacy":
            if legacy_executor is None:
                raise ValueError("legacy_executor is required in legacy mode")
            return ConsumerExecution(legacy_executor())
        transformed = self.session.transform_inputs(request)
        query = getattr(transformed, "query", None)
        key = getattr(transformed, "key", None)
        value = getattr(transformed, "value", None)
        continuation = getattr(transformed, "continuation", None)
        if query is None or key is None or value is None or continuation is None:
            raise ValueError("provider transform_inputs must return Q/K/V and continuation")
        message = attention_kernel(query, key, value)
        restored = self.session.restore_output(message, continuation=continuation)
        output = getattr(restored, "output", None)
        if output is None:
            raise ValueError("provider restore_output returned no output")
        if self.mode == "contract":
            return ConsumerExecution(output, transformed)
        if legacy_executor is None:
            raise ValueError("legacy_executor is required in compare mode")
        legacy_output = legacy_executor()
        if output.shape != legacy_output.shape:
            raise ValueError("contract and legacy outputs have different shapes")
        return ConsumerExecution(
            output,
            transformed,
            legacy_output,
            float((output.detach() - legacy_output.detach()).abs().max()),
        )

    def compatibility_receipt(
        self,
        *,
        provider_id: str,
        profile_id: str,
        capability_digest: str,
        fixture_digest: str,
        status: str,
        validation_outcome: dict[str, Any],
        consumer_source_commit: str | None = None,
    ) -> Any:
        """Seal a receipt for BIP3D's consumer boundary validation."""

        if CONTRACT_VERSION is None or CONTRACT_DIGEST is None:
            raise RuntimeError(
                "rope_contract is required for compatibility receipts"
            ) from _IMPORT_ERROR
        return CompatibilityReceipt(
            contract_version=CONTRACT_VERSION,
            contract_digest=CONTRACT_DIGEST,
            provider_id=provider_id,
            provider_adapter_id=getattr(self.session, "adapter_id", provider_id),
            consumer_id="robo-orchard-lab/bip3d",
            consumer_adapter_id=self.adapter_id,
            consumer_adapter_version=self.adapter_version,
            consumer_source_commit=consumer_source_commit,
            profile_id=profile_id,
            capability_digest=capability_digest,
            fixture_digest=fixture_digest,
            tensor_layout_summary={
                "owner": "bip3d",
                "token_layout": "camera_or_proposal_native",
                "attention_kernel": "consumer",
            },
            validation_outcome=validation_outcome,
            status=status,
        ).seal()


__all__ = ["ConsumerExecution", "RopeContractConsumer", "ConsumerMode"]
