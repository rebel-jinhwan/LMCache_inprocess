# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the RBLN NPU connector.

``RBLNConnector`` moves KV with plain torch ops, so CPU tensors stand in for
the ``device='rbln'`` KV caches vLLM-RBLN allocates: the 6-D attention cache
``[2, num_blocks, num_kv_heads, 1, block_size, head_dim]`` and the 3-D MLA
latent cache ``[num_blocks, block_size, head_size]``.
"""

# Standard
from types import SimpleNamespace
from unittest.mock import MagicMock

# Third Party
import pytest
import torch

# First Party
from lmcache.inprocess.v1 import gpu_connector
from lmcache.inprocess.v1.gpu_connector import rbln_connector
from lmcache.inprocess.v1.gpu_connector.rbln_connector import RBLNConnector
from lmcache.utils import EngineType

NUM_LAYERS = 2
NUM_KV_HEADS = 2
HEAD_DIM = 8
BLOCK_SIZE = 16
NUM_BLOCKS = 4


def _metadata(use_mla: bool = False) -> SimpleNamespace:
    """The ``LMCacheMetadata`` fields ``from_metadata`` reads."""
    return SimpleNamespace(
        kv_dtype=torch.float16,
        kv_shape=(NUM_LAYERS, 1, 256, 1, HEAD_DIM)
        if use_mla
        else (NUM_LAYERS, 2, 256, NUM_KV_HEADS, HEAD_DIM),
        use_mla=use_mla,
        local_worker_id=0,
    )


def _config(**kwargs) -> SimpleNamespace:
    fields = dict(
        use_layerwise=False,
        enable_blending=False,
        use_gpu_connector_v3=False,
        save_unfull_chunk=False,
        enable_pd=False,
    )
    fields.update(kwargs)
    return SimpleNamespace(**fields)


def _chunk(tensor: torch.Tensor) -> SimpleNamespace:
    return SimpleNamespace(tensor=tensor)


def _kv_caches(
    use_mla: bool = False, fill: float = 0.0, blocks_first: bool = False
) -> list[torch.Tensor]:
    if use_mla:
        shape: tuple[int, ...] = (NUM_BLOCKS, BLOCK_SIZE, HEAD_DIM)
    elif blocks_first:
        shape = (NUM_BLOCKS, 2, NUM_KV_HEADS, 1, BLOCK_SIZE, HEAD_DIM)
    else:
        shape = (2, NUM_BLOCKS, NUM_KV_HEADS, 1, BLOCK_SIZE, HEAD_DIM)
    return [torch.full(shape, fill, dtype=torch.float16) for _ in range(NUM_LAYERS)]


class TestCreateGPUConnector:
    @pytest.fixture
    def rbln_device(self, monkeypatch: pytest.MonkeyPatch) -> MagicMock:
        torch_dev = MagicMock()
        monkeypatch.setattr(gpu_connector, "torch_device_type", "rbln")
        monkeypatch.setattr(gpu_connector, "torch_dev", torch_dev)
        return torch_dev

    def test_dispatches_rbln(self, rbln_device: MagicMock) -> None:
        connector = gpu_connector.CreateGPUConnector(
            _config(), _metadata(), EngineType.VLLM
        )
        assert isinstance(connector, RBLNConnector)
        # vLLM-RBLN already bound the worker's device.
        rbln_device.set_device.assert_not_called()

    def test_rejects_layerwise(self, rbln_device: MagicMock) -> None:
        with pytest.raises(ValueError, match="use_layerwise"):
            gpu_connector.CreateGPUConnector(
                _config(use_layerwise=True), _metadata(), EngineType.VLLM
            )


@pytest.mark.parametrize("use_mla", [False, True])
def test_from_metadata(use_mla: bool) -> None:
    connector = RBLNConnector.from_metadata(_metadata(use_mla))
    heads = 1 if use_mla else NUM_KV_HEADS
    assert connector.get_shape(5) == (2 - use_mla, NUM_LAYERS, heads, 5, HEAD_DIM)
    assert connector.block_size is None


@pytest.mark.parametrize("blocks_first", [False, True])
def test_registration_reads_block_size(blocks_first: bool) -> None:
    connector = RBLNConnector.from_metadata(_metadata())
    connector.register_kv_caches(_kv_caches(blocks_first=blocks_first))
    assert connector.block_size == BLOCK_SIZE


def test_registration_rejects_other_geometry() -> None:
    connector = RBLNConnector.from_metadata(_metadata())
    caches = [
        torch.zeros(2, NUM_BLOCKS, NUM_KV_HEADS + 1, 1, BLOCK_SIZE, HEAD_DIM)
        for _ in range(NUM_LAYERS)
    ]
    with pytest.raises(ValueError, match="KV cache 0"):
        connector.register_kv_caches(caches)


def test_transfer_needs_caches() -> None:
    connector = RBLNConnector.from_metadata(_metadata())
    chunk = _chunk(torch.zeros(connector.get_shape(4), dtype=torch.float16))
    with pytest.raises(RuntimeError, match="not registered"):
        connector.to_gpu(chunk, 0, 4, slot_mapping=torch.arange(4))


def test_rejects_negative_slots() -> None:
    connector = RBLNConnector.from_metadata(_metadata())
    chunk = _chunk(torch.zeros(connector.get_shape(2), dtype=torch.float16))
    with pytest.raises(ValueError, match="negative slot"):
        connector.from_gpu(
            chunk, 0, 2, slot_mapping=torch.tensor([3, -1]), kvcaches=_kv_caches()
        )


@pytest.mark.parametrize("use_mla", [False, True])
@pytest.mark.parametrize(
    "slots",
    [
        list(range(BLOCK_SIZE)),  # one full block
        list(range(3, 11)),  # part of a block
        [*range(40, 48), *range(5, 13)],  # scattered across blocks
        [*range(2 * BLOCK_SIZE, 3 * BLOCK_SIZE), *range(BLOCK_SIZE)],  # two blocks
    ],
    ids=["full", "partial", "scattered", "two-blocks"],
)
def test_round_trip(use_mla: bool, slots: list[int]) -> None:
    """The vLLM adapter never registers the caches; each transfer passes them
    as ``kvcaches``."""
    sentinel = 7.0
    kv_caches = _kv_caches(use_mla, fill=sentinel)
    connector = RBLNConnector.from_metadata(_metadata(use_mla))
    num_tokens = len(slots)
    slot_mapping = torch.tensor(slots, dtype=torch.long)
    original = torch.randn(connector.get_shape(num_tokens), dtype=torch.float16)

    connector.to_gpu(
        _chunk(original.clone()),
        0,
        num_tokens,
        slot_mapping=slot_mapping,
        kvcaches=kv_caches,
    )
    read = _chunk(torch.zeros_like(original))
    connector.from_gpu(
        read, 0, num_tokens, slot_mapping=slot_mapping, kvcaches=kv_caches
    )

    assert torch.equal(read.tensor, original)
    # Slots the chunk does not cover keep their contents.
    written = torch.zeros(NUM_BLOCKS * BLOCK_SIZE, dtype=torch.bool)
    written[slot_mapping] = True
    for kv in kv_caches:
        token_major = kv if use_mla else kv.permute(1, 4, 0, 2, 3, 5)
        per_token = token_major.reshape(NUM_BLOCKS * BLOCK_SIZE, -1)
        assert torch.all(per_token[~written] == sentinel)


def test_registration_rejects_two_block_cache() -> None:
    """``[2, 2, ...]`` is K/V-first or blocks-first with two blocks."""
    connector = RBLNConnector.from_metadata(_metadata())
    caches = [
        torch.zeros(2, 2, NUM_KV_HEADS, 1, BLOCK_SIZE, HEAD_DIM, dtype=torch.float16)
        for _ in range(NUM_LAYERS)
    ]
    with pytest.raises(ValueError, match="two blocks"):
        connector.register_kv_caches(caches)


def test_registration_rejects_non_singleton_axis() -> None:
    connector = RBLNConnector.from_metadata(_metadata())
    caches = [
        torch.zeros(
            2, NUM_BLOCKS, NUM_KV_HEADS, 2, BLOCK_SIZE, HEAD_DIM, dtype=torch.float16
        )
        for _ in range(NUM_LAYERS)
    ]
    with pytest.raises(ValueError, match="KV cache 0"):
        connector.register_kv_caches(caches)


def test_registration_rejects_mixed_devices() -> None:
    connector = RBLNConnector.from_metadata(_metadata())
    caches = _kv_caches()
    caches[1] = caches[1].to("meta")
    with pytest.raises(ValueError, match="KV cache 1 is on meta"):
        connector.register_kv_caches(caches)


def test_new_kvcaches_are_registered_again() -> None:
    """vLLM reallocating its caches must not leave the connector on the old
    tensors."""
    connector = RBLNConnector.from_metadata(_metadata())
    slot_mapping = torch.arange(BLOCK_SIZE)
    chunk = torch.randn(connector.get_shape(BLOCK_SIZE), dtype=torch.float16)
    old, new = _kv_caches(), _kv_caches()

    connector.to_gpu(
        _chunk(chunk.clone()), 0, BLOCK_SIZE, slot_mapping=slot_mapping, kvcaches=old
    )
    connector.to_gpu(
        _chunk(chunk.clone()), 0, BLOCK_SIZE, slot_mapping=slot_mapping, kvcaches=new
    )
    read = _chunk(torch.zeros_like(chunk))
    connector.from_gpu(read, 0, BLOCK_SIZE, slot_mapping=slot_mapping)

    assert all(kv[:, 0].abs().sum() > 0 for kv in new)
    assert torch.equal(read.tensor, chunk)


@pytest.mark.parametrize("use_mla", [False, True])
@pytest.mark.parametrize("num_tokens", [BLOCK_SIZE, 5])
def test_writes_into_flat_memory_object(use_mla: bool, num_tokens: int) -> None:
    """Memory objects may hold a flat buffer; the chunk must be a view of it."""
    kv_caches = _kv_caches(use_mla)
    connector = RBLNConnector.from_metadata(_metadata(use_mla))
    shape = connector.get_shape(num_tokens)
    original = torch.randn(shape, dtype=torch.float16)
    slot_mapping = torch.arange(num_tokens)
    connector.to_gpu(
        _chunk(original.flatten()),
        0,
        num_tokens,
        slot_mapping=slot_mapping,
        kvcaches=kv_caches,
    )

    flat = torch.zeros(shape.numel(), dtype=torch.float16)
    connector.from_gpu(
        _chunk(flat), 0, num_tokens, slot_mapping=slot_mapping, kvcaches=kv_caches
    )
    assert torch.equal(flat.view(shape), original)


def test_rejects_memory_object_it_cannot_view() -> None:
    """A tensor whose dims cannot merge into the chunk shape would only be
    reshaped into a copy, losing the writes; refuse it instead."""
    connector = RBLNConnector.from_metadata(_metadata())
    numel = connector.get_shape(BLOCK_SIZE).numel()
    transposed = torch.zeros(32, numel // 32, dtype=torch.float16).t()
    with pytest.raises(RuntimeError, match="view"):
        connector.from_gpu(
            _chunk(transposed),
            0,
            BLOCK_SIZE,
            slot_mapping=torch.arange(BLOCK_SIZE),
            kvcaches=_kv_caches(),
        )


@pytest.mark.parametrize("batched", ["from_gpu", "to_gpu"])
def test_batched_moves_slot_mapping_to_host_once(batched: str) -> None:
    connector = RBLNConnector.from_metadata(_metadata())
    host_slots = torch.arange(2 * BLOCK_SIZE)
    device_slots = MagicMock()
    device_slots.device.type = "rbln"
    device_slots.cpu.return_value = host_slots
    shape = connector.get_shape(BLOCK_SIZE)
    chunks = [_chunk(torch.zeros(shape, dtype=torch.float16)) for _ in range(2)]

    getattr(connector, f"batched_{batched}")(
        chunks,
        [0, BLOCK_SIZE],
        [BLOCK_SIZE, 2 * BLOCK_SIZE],
        slot_mapping=device_slots,
        kvcaches=_kv_caches(),
    )
    device_slots.cpu.assert_called_once_with()


@pytest.fixture
def layout_binding(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """Stand-in for ``torch_rbln.memory.set_device_layout_like``."""
    binding = MagicMock()
    monkeypatch.setattr(rbln_connector, "set_device_layout_like", binding)
    return binding


def _host_upload_connector(use_mla: bool, kv_caches: list[torch.Tensor]):
    connector = RBLNConnector.from_metadata(_metadata(use_mla))
    connector.register_kv_caches(kv_caches)
    # CPU CI has one real device. Giving the registered device an explicit
    # index makes host chunks (``cpu``) count as off-device, as on an NPU.
    connector._device = torch.device("cpu", 0)
    return connector


@pytest.mark.parametrize("use_mla", [False, True])
def test_host_chunks_upload_through_reused_staging(
    use_mla: bool, layout_binding: MagicMock
) -> None:
    """Host chunks reach the caches intact. Outside MLA they go through one
    staging buffer, sized for the largest chunk and bound to the cache layout
    once; MLA host chunks need no layout binding."""
    kv_caches = _kv_caches(use_mla)
    connector = _host_upload_connector(use_mla, kv_caches)

    written = {}
    for num_tokens, first_slot in ((2 * BLOCK_SIZE, 0), (5, 2 * BLOCK_SIZE + 3)):
        slot_mapping = torch.arange(first_slot, first_slot + num_tokens)
        chunk = torch.randn(connector.get_shape(num_tokens), dtype=torch.float16)
        connector.to_gpu(
            _chunk(chunk.clone()),
            0,
            num_tokens,
            slot_mapping=slot_mapping,
            kvcaches=kv_caches,
        )
        written[first_slot] = (slot_mapping, chunk)

    for slot_mapping, chunk in written.values():
        read = _chunk(torch.zeros_like(chunk))
        connector.from_gpu(read, 0, chunk.shape[3], slot_mapping=slot_mapping)
        assert torch.equal(read.tensor, chunk)

    if use_mla:
        layout_binding.assert_not_called()
    else:
        layout_binding.assert_called_once()
        staging, layout_ref = layout_binding.call_args.args
        assert staging.numel() == connector.get_shape(2 * BLOCK_SIZE).numel()
        assert layout_ref is kv_caches[0]


def test_host_upload_needs_torch_rbln(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(rbln_connector, "set_device_layout_like", None)
    kv_caches = _kv_caches()
    connector = _host_upload_connector(False, kv_caches)
    chunk = _chunk(torch.zeros(connector.get_shape(BLOCK_SIZE), dtype=torch.float16))
    with pytest.raises(RuntimeError, match="torch-rbln"):
        connector.to_gpu(
            chunk,
            0,
            BLOCK_SIZE,
            slot_mapping=torch.arange(BLOCK_SIZE),
            kvcaches=kv_caches,
        )


@pytest.mark.parametrize("use_mla", [False, True])
@pytest.mark.parametrize("vllm_cached", [0, 3, BLOCK_SIZE + 5, 2 * BLOCK_SIZE])
def test_to_gpu_skips_vllm_cached_prefix(use_mla: bool, vllm_cached: int) -> None:
    """Tokens vLLM's prefix cache already holds are not written: other
    requests may be reading those blocks."""
    sentinel = 7.0
    kv_caches = _kv_caches(use_mla, fill=sentinel)
    connector = RBLNConnector.from_metadata(_metadata(use_mla))
    start, end = BLOCK_SIZE, 3 * BLOCK_SIZE  # the chunk's tokens
    slot_mapping = torch.arange(4 * BLOCK_SIZE)
    chunk = torch.randn(connector.get_shape(end - start), dtype=torch.float16)

    connector.to_gpu(
        _chunk(chunk.clone()),
        start,
        end,
        slot_mapping=slot_mapping,
        kvcaches=kv_caches,
        vllm_cached_tokens=start + vllm_cached,
    )

    read = _chunk(torch.zeros_like(chunk))
    connector.from_gpu(read, start, end, slot_mapping=slot_mapping)
    assert torch.all(read.tensor[..., :vllm_cached, :] == sentinel)
    assert torch.equal(read.tensor[..., vllm_cached:, :], chunk[..., vllm_cached:, :])


def test_batched_to_gpu_rejects_layerwise_form() -> None:
    connector = RBLNConnector.from_metadata(_metadata())
    with pytest.raises(ValueError, match="layerwise"):
        connector.batched_to_gpu()
