.. _rbln_quickstart:

Example: Run on Rebellions RBLN NPUs
====================================

.. warning::

   This page documents the behavior of LMCache's in-process mode (deprecated). Please consider using :doc:`LMCache MP mode </mp/index>` for better feature support and performance.


vLLM-RBLN serves models on Rebellions RBLN NPUs and keeps its KV caches as
``torch`` tensors on ``device='rbln'``. When LMCache detects the ``rbln``
device, the in-process connector moves KV between those caches and LMCache
with ``RBLNConnector``. No LMCache configuration is specific to RBLN: the
storage backends and options in the other examples apply unchanged.

Prerequisites
-------------

- vLLM-RBLN with ``torch-rbln`` on a host with RBLN NPUs.
- ``lmcache_inprocess`` and its ``lmcache`` dependency. ``lmcache`` detects
  the ``rbln`` device through ``torch.rbln``.
- vLLM-RBLN KV caches allocated as device tensors, which is the default
  (``VLLM_RBLN_USE_DEVICE_TENSOR=1``). Compile-mode caches cannot be copied.

Configure vLLM
--------------

Select this package's connector explicitly, so that vLLM loads it rather than
its own ``LMCacheConnectorV1`` wrapper:

.. code-block:: python

    import os

    from vllm import LLM
    from vllm.config import KVTransferConfig

    os.environ["LMCACHE_CHUNK_SIZE"] = "256"
    os.environ["LMCACHE_LOCAL_CPU"] = "True"
    os.environ["LMCACHE_MAX_LOCAL_CPU_SIZE"] = "5.0"

    ktc = KVTransferConfig(
        kv_connector="LMCacheConnectorV1Dynamic",
        kv_connector_module_path="lmcache.inprocess.integration.vllm.lmcache_connector_v1",
        kv_role="kv_both",
    )
    llm = LLM(model="Qwen/Qwen3-0.6B", kv_transfer_config=ktc)

On the second request for a shared prefix, the log reports a non-zero
``LMCache hit tokens`` value.

KV cache layouts
----------------

``RBLNConnector`` reads the block size and layout from the caches vLLM-RBLN
allocates:

- Attention: ``[num_blocks, 2, num_kv_heads, 1, block_size, head_dim]``
  (default kernels) or ``[2, num_blocks, num_kv_heads, 1, block_size, head_dim]``
  (``rbln_triton_ops``). With exactly two blocks the two layouts cannot be
  told apart, so such a cache is rejected.
- MLA: ``[num_blocks, block_size, head_dim]``.

Each LMCache chunk is stored head-major, ``[2, L, H, T, D]`` (``[1, L, 1, T,
D]`` under MLA). Other devices store ``[2, L, T, H * D]``. Do not share a
storage backend between RBLN and other devices.

Limitations
-----------

- ``use_layerwise`` is not supported: RBLN compiles the whole forward graph,
  so per-layer hooks never run. Setting it raises an error at startup.
- Validated end to end on a dense model (Qwen3-0.6B) with a local CPU backend
  and a single NPU. MLA models are covered by unit tests only, and tensor or
  pipeline parallelism has not been validated.
