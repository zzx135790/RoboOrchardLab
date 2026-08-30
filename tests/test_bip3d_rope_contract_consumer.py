# Project RoboOrchard
#
# Copyright (c) 2024-2026 Horizon Robotics. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0

"""Dependency-light tests for the BIP3D rope-contract consumer boundary."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
import torch


ROOT = Path(__file__).parents[1]


def _consumer_module():
    path = ROOT / "projects/bip3d_grounding/plugins/flagrope/contract_consumer.py"
    spec = importlib.util.spec_from_file_location("bip3d_contract_consumer", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # ``dataclasses`` resolves postponed annotations through ``sys.modules``;
    # register the dynamically loaded dependency-light module before exec.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_contract_consumer_keeps_bip3d_kernel_ownership():
    contract = pytest.importorskip("rope_contract")
    module = _consumer_module()
    query, key, value = (torch.randn(1, 2, 3, 4) for _ in range(3))
    token = object()

    class Session:
        def transform_inputs(self, request):
            assert request.query is query
            return contract.TransformResult(
                query=query + 1, key=key, value=value, continuation=token
            )

        def restore_output(self, message, *, continuation):
            assert continuation is token
            return contract.TransformResult(output=message)

    request = contract.TransformRequest(query=query, key=key, value=value)
    calls = []

    def kernel(q, k, v):
        calls.append((q, k, v))
        return q + k + v

    result = module.RopeContractConsumer(Session()).execute(request, kernel)
    assert len(calls) == 1
    torch.testing.assert_close(result.output, query + key + value + 1)
