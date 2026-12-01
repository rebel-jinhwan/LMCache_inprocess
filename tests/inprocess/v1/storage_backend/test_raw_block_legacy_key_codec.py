# SPDX-License-Identifier: Apache-2.0
# Third Party
import pytest
import torch

# First Party
from lmcache.inprocess.utils import CacheEngineKey, LayerCacheEngineKey
from lmcache.inprocess.v1.storage_backend.plugins.rust_raw_block_backend import (
    decode_legacy_key,
    encode_legacy_key,
)
from lmcache.v1.distributed.l2_adapters.raw_block import object_key_slot_identity


@pytest.mark.parametrize(
    "key",
    [
        CacheEngineKey("model", 2, 1, 0xDEADBEEF, torch.bfloat16),
        CacheEngineKey("model", 1, 0, 7, torch.float16, {"lmcache.tag.lora": "a"}),
        LayerCacheEngineKey("model", 2, 1, 42, torch.bfloat16, None, 3),
    ],
)
def test_encode_legacy_key_round_trips(
    key: CacheEngineKey | LayerCacheEngineKey,
) -> None:
    spec = encode_legacy_key(key)

    assert spec.encoded == key.to_string()
    assert decode_legacy_key(spec.encoded) == key


def test_slot_identity_matches_core_recovery_validation() -> None:
    key = CacheEngineKey("model", 1, 0, 12345, torch.bfloat16)
    spec = encode_legacy_key(key)

    assert spec.slot_identity == object_key_slot_identity(spec.encoded)


def test_decode_legacy_key_rejects_malformed_strings() -> None:
    with pytest.raises(ValueError, match="Invalid key string"):
        decode_legacy_key("not-a-cache-key")
