# RBLN NPU Connector

`RBLNConnector` (`lmcache/inprocess/v1/gpu_connector/rbln_connector.py`) moves
KV between vLLM-RBLN's caches and LMCache chunks in in-process mode.

## Scope

vLLM-RBLN serves models on Rebellions RBLN NPUs. It keeps each layer's KV
cache as a `torch` tensor on `device='rbln'`, so the connector moves KV with
torch copies only. It has no native kernel and needs no LMCache extension
beyond what the `lmcache` dependency ships.

`CreateGPUConnector` selects it when `lmcache` reports
`torch_device_type == "rbln"`. LMCache registers that device with
`RblnDeviceSpec` (`lmcache/v1/platform/devices/rbln/`, since v0.5.8). The
connector is built before any `set_device` call, because vLLM-RBLN has
already bound each worker to its device.

## Cache layouts

The connector reads the layout, the block size and the device from the
caches. It reads them at the first transfer, from the `kvcaches` the vLLM
adapter passes, or from an explicit `register_kv_caches` call.

| Model | vLLM-RBLN allocation | Connector view |
|---|---|---|
| Attention, default kernels | `[NB, 2, NH, 1, BS, HD]` | transposed to `[2, NB, NH, 1, BS, HD]` (stride-only) |
| Attention, `rbln_triton_ops` | `[2, NB, NH, 1, BS, HD]` | as allocated |
| MLA | `[NB, BS, HD]` | as allocated |

A `[2, 2, ...]` cache fits both attention layouts, so the tensor cannot tell
them apart. Registration rejects it. When the adapter passes caches that are
not the registered tensors (vLLM reallocated them), the connector registers
them again.

## Chunk format

A chunk is head-major: `[2, L, H, T, D]`, or `[1, L, 1, T, D]` under MLA. Its
element count matches `LMCacheMetadata.get_shapes()`, so the engine allocates
chunks unchanged. The connector views the memory object's tensor in this
shape, never as a copy.

The MLA chunk has the same bytes as `KV_MLA_FMT`. The attention chunk does
not match `KV_2LTD`, the `[2, L, T, H * D]` layout other devices write, and
neither the memory object's format nor the cache key records the difference.
**A storage backend must therefore not be shared between RBLN and other
devices**, through a shared remote backend, P2P sharing or PD transfer to
another device type. RBLN-to-RBLN sharing is unaffected. If cross-device
sharing becomes a goal, the connector can switch to the token-major layout
(upstream `lmcache.v1.platform.devices.rbln.kv_ops` gathers and scatters it).

## Transfers

Slots are grouped into runs: stretches of chunk tokens with consecutive slots
in one block. A chunk of whole, aligned blocks skips the per-token walk.

- **Store (`from_gpu`)**: whole-block chunks copy per-run cache views into
  chunk views with one `torch._foreach_copy_`. Chunks with partial blocks are
  stacked on the device and copied out once.
- **Retrieve (`to_gpu`)**: a host chunk is uploaded once into a reused staging
  buffer and scattered on the device. Outside MLA, the staging buffer is bound
  to the cache layout with `torch_rbln.memory.set_device_layout_like`, so the
  scatter stays on the device. MLA host chunks are copied straight from the
  host, because their rows are contiguous. Tokens before `vllm_cached_tokens`
  are skipped: vLLM's prefix cache already holds them, and other requests may
  be reading those blocks.
- **Batched calls** move `slot_mapping` to the host once per batch.

## Limitations

- `use_layerwise` is rejected: RBLN compiles the whole forward graph, so
  per-layer hooks never run.
- MLA uses the engine's `save_only_first_rank` broadcast. It relies on
  `torch.rbln.Stream` and `torch.rbln.stream` (torch-rbln 0.12.1). MLA with
  tensor parallelism has not been validated end to end.
- Tensor and pipeline parallelism have not been validated.
