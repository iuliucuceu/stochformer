"""DEPRECATED (2026-11-06): PyTorch <-> Haiku weight bridge for an NPE warm start that
was never wired in; last used by no run; known issues: no test covers it. See
DEPRECATED.md.

Weight transfer utilities: PyTorch GlobalUNet1DEmbedder ↔ Haiku GlobalUNet1DEmbedder.

Motivation
----------
The NPE UNet (PyTorch, `embeddings_npe` in the `stochastic_sbi_toolbox` repo) and
the Simformer UNet (Haiku/JAX, `simreturn.embedding.global_unet1d`) share the
exact same architecture.  Once the NPE is trained, its UNet weights can be
transferred into the Simformer checkpoint to warm-start embedding training.

Key mapping rules
-----------------
1. Conv weights
   Haiku Conv1D ``w`` : (kernel, C_in, C_out)
   PyTorch Conv1d ``weight`` : (C_out, C_in, kernel)
   Conversion: ``torch_weight = haiku_w.transpose(2, 1, 0)``

2. Linear weights
   Haiku Linear ``w`` : (in, out)
   PyTorch Linear ``weight`` : (out, in)
   Conversion: ``torch_weight = haiku_w.T``

3. Biases and LayerNorm · same shape, no transposition.
   Haiku LayerNorm: ``scale`` → PyTorch ``weight``, ``offset`` → PyTorch ``bias``.

4. Attention (MultiHeadAttention)
   Haiku stores separate Q, K, V projections; PyTorch concatenates them.
   Haiku: ``query/w`` (C, C), ``key/w`` (C, C), ``value/w`` (C, C), ``linear/w`` (C, C)
   PyTorch: ``in_proj_weight`` (3*C, C), ``out_proj.weight`` (C, C)

5. Skip projection in ResNet1DBlock
   Haiku: ``hk.Linear(channels, with_bias=False)`` → shape (C_in, C_out)
   PyTorch: ``nn.Conv1d(C_in, C_out, 1, bias=False)`` → weight (C_out, C_in, 1)
   Conversion: ``torch_weight = haiku_w.T[:, :, None]``

Haiku parameter paths
---------------------
Haiku scopes method calls with ``~method_name``, so paths depend on which
method creates the sub-module:

- Direct sub-modules (created in ``__call__``):
    ``global_unet1d_embedder/init_conv``
    ``global_unet1d_embedder/down0``
    ``global_unet1d_embedder/up2``
    ``global_unet1d_embedder/tok0_proj``

- ResNet blocks (created in ``_resnet_stack``):
    ``global_unet1d_embedder/~_resnet_stack/enc0_blk0/conv0``
    ``global_unet1d_embedder/~_resnet_stack/bottleneck_blk0/conv0``
    ``global_unet1d_embedder/~_resnet_stack/dec2_blk0/conv0``

- Attention (created in ``_self_attn``):
    ``global_unet1d_embedder/~_self_attn/enc0_attn_ln``
    ``global_unet1d_embedder/~_self_attn/enc0_attn_mha``

PyTorch state_dict keys mirror GlobalUNet1DEmbedder attribute names:
    init_conv.weight
    enc_stacks.0.blk0.conv0.weight
    enc_stacks.0.attn.mha.in_proj_weight
    down_convs.0.weight
    bottleneck.blk0.conv0.weight
    up_convs.0.weight
    dec_stacks.0.blk0.conv0.weight
    output_proj.weight

Limitations
-----------
- Haiku parameter names depend on module names used during hk.transform · verify
  against your actual checkpoint before running.
- output_norm (the final LayerNorm) is new in PyTorch and has no Haiku counterpart.
- Always run test_shape_match() after transfer to verify shapes.
"""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import torch

from embeddings_npe import GlobalUNet1DEmbedder

__all__ = [
    "pytorch_state_dict_to_haiku",
    "haiku_to_pytorch_state_dict",
    "extract_unet_state_dict",
    "inject_into_simformer_checkpoint",
    "test_shape_match",
    "print_key_mapping",
]

# Haiku param path prefixes.  Haiku scopes method calls on the parent module
# with ``~method_name``, so modules created in ``_resnet_stack`` and
# ``_self_attn`` live under separate sub-trees, while direct sub-modules
# created in ``__call__`` sit directly under the root module name.
_ROOT   = "global_unet1d_embedder"
_RESNET = f"{_ROOT}/~_resnet_stack"
_ATTN   = f"{_ROOT}/~_self_attn"


# ── Core conversion helpers ───────────────────────────────────────────────────

def _conv_w_haiku_to_torch(w: np.ndarray) -> torch.Tensor:
    """(k, C_in, C_out) → (C_out, C_in, k)"""
    return torch.tensor(w.transpose(2, 1, 0), dtype=torch.float32)


def _conv_w_torch_to_haiku(t: torch.Tensor) -> np.ndarray:
    """(C_out, C_in, k) → (k, C_in, C_out)"""
    return t.detach().cpu().numpy().transpose(2, 1, 0)


def _linear_w_haiku_to_torch(w: np.ndarray) -> torch.Tensor:
    """(in, out) → (out, in)"""
    return torch.tensor(w.T, dtype=torch.float32)


def _linear_w_torch_to_haiku(t: torch.Tensor) -> np.ndarray:
    """(out, in) → (in, out)"""
    return t.detach().cpu().numpy().T


def _skip_proj_haiku_to_torch(w: np.ndarray) -> torch.Tensor:
    """Linear skip proj: (C_in, C_out) → Conv1d weight (C_out, C_in, 1)"""
    return torch.tensor(w.T[:, :, None], dtype=torch.float32)


def _skip_proj_torch_to_haiku(t: torch.Tensor) -> np.ndarray:
    """Conv1d skip proj: (C_out, C_in, 1) → (C_in, C_out)"""
    return t.detach().cpu().numpy()[:, :, 0].T


def _as_tensor(x) -> torch.Tensor:
    return torch.tensor(np.asarray(x), dtype=torch.float32)


# ── ResNet1DBlock mapping ─────────────────────────────────────────────────────

def _resnet_block_haiku_to_torch(haiku_params: dict, haiku_path: str) -> dict:
    """
    Convert one Haiku ResNet1DBlock subtree to PyTorch state_dict entries.

    Haiku path example: ``global_unet1d_embedder/~_resnet_stack/enc0_blk0``
    Sub-modules sit directly under the block (no extra ``~``).
    """
    result = {}
    p = haiku_path

    result["conv0.weight"] = _conv_w_haiku_to_torch(_nested_get(haiku_params, f"{p}/conv0/w"))
    result["conv0.bias"] = _as_tensor(_nested_get(haiku_params, f"{p}/conv0/b"))
    result["conv1.weight"] = _conv_w_haiku_to_torch(_nested_get(haiku_params, f"{p}/conv1/w"))
    result["conv1.bias"] = _as_tensor(_nested_get(haiku_params, f"{p}/conv1/b"))
    result["ln0.ln.weight"] = _as_tensor(_nested_get(haiku_params, f"{p}/ln0/scale"))
    result["ln0.ln.bias"] = _as_tensor(_nested_get(haiku_params, f"{p}/ln0/offset"))
    result["ln1.ln.weight"] = _as_tensor(_nested_get(haiku_params, f"{p}/ln1/scale"))
    result["ln1.ln.bias"] = _as_tensor(_nested_get(haiku_params, f"{p}/ln1/offset"))

    skip_key = f"{p}/skip_proj/w"
    if _nested_exists(haiku_params, skip_key):
        result["skip_proj.weight"] = _skip_proj_haiku_to_torch(
            _nested_get(haiku_params, skip_key)
        )

    return result


# ── Attention mapping ─────────────────────────────────────────────────────────

def _attn_haiku_to_torch(haiku_params: dict, attn_root: str, tag: str) -> dict:
    """
    Convert one Haiku self-attention block to PyTorch state_dict entries.

    Parameters
    ----------
    attn_root : e.g. ``global_unet1d_embedder/~_self_attn``
    tag       : e.g. ``enc0_attn``  →  sub-modules ``{tag}_ln``, ``{tag}_mha``
    """
    result = {}
    ln_path = f"{attn_root}/{tag}_ln"
    mha_path = f"{attn_root}/{tag}_mha"

    # LayerNorm
    result["ln.ln.weight"] = _as_tensor(_nested_get(haiku_params, f"{ln_path}/scale"))
    result["ln.ln.bias"] = _as_tensor(_nested_get(haiku_params, f"{ln_path}/offset"))

    # MHA: concat Q, K, V → in_proj_weight (3*C, C)
    q_w = np.asarray(_nested_get(haiku_params, f"{mha_path}/query/w"))
    k_w = np.asarray(_nested_get(haiku_params, f"{mha_path}/key/w"))
    v_w = np.asarray(_nested_get(haiku_params, f"{mha_path}/value/w"))
    in_proj = np.concatenate([q_w.T, k_w.T, v_w.T], axis=0)
    result["mha.in_proj_weight"] = torch.tensor(in_proj, dtype=torch.float32)

    # Output projection
    out_w = _nested_get(haiku_params, f"{mha_path}/linear/w")
    result["mha.out_proj.weight"] = _linear_w_haiku_to_torch(out_w)

    if _nested_exists(haiku_params, f"{mha_path}/linear/b"):
        result["mha.out_proj.bias"] = _as_tensor(
            _nested_get(haiku_params, f"{mha_path}/linear/b")
        )

    # MHA bias: concat Q, K, V biases → in_proj_bias (3*C,)
    if _nested_exists(haiku_params, f"{mha_path}/query/b"):
        q_b = np.asarray(_nested_get(haiku_params, f"{mha_path}/query/b"))
        k_b = np.asarray(_nested_get(haiku_params, f"{mha_path}/key/b"))
        v_b = np.asarray(_nested_get(haiku_params, f"{mha_path}/value/b"))
        result["mha.in_proj_bias"] = torch.tensor(
            np.concatenate([q_b, k_b, v_b], axis=0), dtype=torch.float32
        )

    return result


def _attn_torch_to_haiku(
    state_dict: dict,
    torch_prefix: str,
    result: dict,
    attn_root: str,
    tag: str,
) -> None:
    """
    Convert one PyTorch SelfAttention1D block into a Haiku param subtree.

    Parameters
    ----------
    torch_prefix : e.g. ``enc_stacks.0.attn``
    attn_root    : e.g. ``global_unet1d_embedder/~_self_attn``
    tag          : e.g. ``enc0_attn``
    """
    def sdt(name):
        return state_dict[name].detach().cpu().numpy()

    ln_path = f"{attn_root}/{tag}_ln"
    mha_path = f"{attn_root}/{tag}_mha"

    # LayerNorm
    _nested_set(result, ln_path, "scale", sdt(f"{torch_prefix}.ln.ln.weight"))
    _nested_set(result, ln_path, "offset", sdt(f"{torch_prefix}.ln.ln.bias"))

    # MHA: split in_proj_weight (3*C, C) → Q, K, V each (C, C)
    in_proj_w = sdt(f"{torch_prefix}.mha.in_proj_weight")  # (3*C, C)
    C = in_proj_w.shape[1]
    q_w, k_w, v_w = np.split(in_proj_w, 3, axis=0)  # each (C, C)
    _nested_set(result, f"{mha_path}/query", "w", q_w.T)  # (C, C)
    _nested_set(result, f"{mha_path}/key",   "w", k_w.T)
    _nested_set(result, f"{mha_path}/value", "w", v_w.T)

    # MHA bias
    bias_key = f"{torch_prefix}.mha.in_proj_bias"
    if bias_key in state_dict:
        in_proj_b = sdt(bias_key)  # (3*C,)
        q_b, k_b, v_b = np.split(in_proj_b, 3, axis=0)
        _nested_set(result, f"{mha_path}/query", "b", q_b)
        _nested_set(result, f"{mha_path}/key",   "b", k_b)
        _nested_set(result, f"{mha_path}/value", "b", v_b)

    # Output projection
    _nested_set(result, f"{mha_path}/linear", "w",
                _linear_w_torch_to_haiku(state_dict[f"{torch_prefix}.mha.out_proj.weight"]))
    out_bias_key = f"{torch_prefix}.mha.out_proj.bias"
    if out_bias_key in state_dict:
        _nested_set(result, f"{mha_path}/linear", "b", sdt(out_bias_key))


# ── Main conversion functions ─────────────────────────────────────────────────

def haiku_to_pytorch_state_dict(
    haiku_params: dict,
    channels: tuple = (32, 64, 128, 256),
    with_attention: bool = True,
) -> dict[str, torch.Tensor]:
    """
    Convert Haiku GlobalUNet1DEmbedder params to a PyTorch state_dict.

    Parameters
    ----------
    haiku_params   : nested dict from a Simformer checkpoint (``ckpt["params"]``)
    channels       : UNet channel progression (must match checkpoint)
    with_attention : whether attention layers are present

    Returns
    -------
    state_dict : dict[str, Tensor] suitable for ``model.load_state_dict()``
    """
    C = list(channels)
    n_stages = len(C) - 1
    result = {}

    # Initial conv
    result["init_conv.weight"] = _conv_w_haiku_to_torch(_nested_get(haiku_params, f"{_ROOT}/init_conv/w"))
    result["init_conv.bias"] = _as_tensor(_nested_get(haiku_params, f"{_ROOT}/init_conv/b"))

    # Encoder
    for i in range(n_stages):
        for blk in range(2):
            hp = f"{_RESNET}/enc{i}_blk{blk}"
            pt = f"enc_stacks.{i}.blk{blk}."
            for k, v in _resnet_block_haiku_to_torch(haiku_params, hp).items():
                result[pt + k] = v
        if with_attention:
            pt = f"enc_stacks.{i}.attn."
            for k, v in _attn_haiku_to_torch(haiku_params, _ATTN, f"enc{i}_attn").items():
                result[pt + k] = v
        result[f"down_convs.{i}.weight"] = _conv_w_haiku_to_torch(
            _nested_get(haiku_params, f"{_ROOT}/down{i}/w")
        )
        result[f"down_convs.{i}.bias"] = _as_tensor(_nested_get(haiku_params, f"{_ROOT}/down{i}/b"))

    # Bottleneck
    for blk in range(2):
        hp = f"{_RESNET}/bottleneck_blk{blk}"
        pt = f"bottleneck.blk{blk}."
        for k, v in _resnet_block_haiku_to_torch(haiku_params, hp).items():
            result[pt + k] = v
    if with_attention:
        for k, v in _attn_haiku_to_torch(haiku_params, _ATTN, "bottleneck_attn").items():
            result["bottleneck.attn." + k] = v

    # Decoder (PyTorch j=0,1,2 ↔ Haiku stage n_stages-1, n_stages-2, ..., 0)
    for j in range(n_stages):
        hs = n_stages - 1 - j   # Haiku stage index
        result[f"up_convs.{j}.weight"] = _conv_w_haiku_to_torch(
            _nested_get(haiku_params, f"{_ROOT}/up{hs}/w")
        )
        result[f"up_convs.{j}.bias"] = _as_tensor(_nested_get(haiku_params, f"{_ROOT}/up{hs}/b"))
        for blk in range(2):
            hp = f"{_RESNET}/dec{hs}_blk{blk}"
            pt = f"dec_stacks.{j}.blk{blk}."
            for k, v in _resnet_block_haiku_to_torch(haiku_params, hp).items():
                result[pt + k] = v
        if with_attention:
            for k, v in _attn_haiku_to_torch(haiku_params, _ATTN, f"dec{hs}_attn").items():
                result[f"dec_stacks.{j}.attn." + k] = v

    # Output projection
    result["output_proj.weight"] = _linear_w_haiku_to_torch(
        _nested_get(haiku_params, f"{_ROOT}/tok0_proj/w")
    )
    result["output_proj.bias"] = _as_tensor(_nested_get(haiku_params, f"{_ROOT}/tok0_proj/b"))
    # output_norm has no Haiku counterpart: keep PyTorch random init

    return result


def pytorch_state_dict_to_haiku(
    state_dict: dict,
    channels: tuple = (32, 64, 128, 256),
    with_attention: bool = True,
) -> dict:
    """
    Convert a PyTorch GlobalUNet1DEmbedder state_dict to Haiku params.

    This is the inverse of haiku_to_pytorch_state_dict.  Used to inject
    NPE-trained weights into a Simformer checkpoint.

    Returns a nested dict structured as Haiku expects.
    """
    C = list(channels)
    n_stages = len(C) - 1
    result = {}

    def sdt(name):
        return state_dict[name].detach().cpu().numpy()

    # Initial conv  (direct sub-module of __call__)
    _nested_set(result, f"{_ROOT}/init_conv", "w", _conv_w_torch_to_haiku(state_dict["init_conv.weight"]))
    _nested_set(result, f"{_ROOT}/init_conv", "b", sdt("init_conv.bias"))

    # Encoder
    for i in range(n_stages):
        for blk in range(2):
            bp = f"enc_stacks.{i}.blk{blk}"
            hp = f"{_RESNET}/enc{i}_blk{blk}"
            _nested_set(result, f"{hp}/conv0", "w", _conv_w_torch_to_haiku(state_dict[f"{bp}.conv0.weight"]))
            _nested_set(result, f"{hp}/conv0", "b", sdt(f"{bp}.conv0.bias"))
            _nested_set(result, f"{hp}/conv1", "w", _conv_w_torch_to_haiku(state_dict[f"{bp}.conv1.weight"]))
            _nested_set(result, f"{hp}/conv1", "b", sdt(f"{bp}.conv1.bias"))
            _nested_set(result, f"{hp}/ln0", "scale", sdt(f"{bp}.ln0.ln.weight"))
            _nested_set(result, f"{hp}/ln0", "offset", sdt(f"{bp}.ln0.ln.bias"))
            _nested_set(result, f"{hp}/ln1", "scale", sdt(f"{bp}.ln1.ln.weight"))
            _nested_set(result, f"{hp}/ln1", "offset", sdt(f"{bp}.ln1.ln.bias"))
            skip_key = f"{bp}.skip_proj.weight"
            if skip_key in state_dict:
                _nested_set(result, f"{hp}/skip_proj", "w", _skip_proj_torch_to_haiku(state_dict[skip_key]))
        if with_attention:
            _attn_torch_to_haiku(
                state_dict, f"enc_stacks.{i}.attn", result, _ATTN, f"enc{i}_attn"
            )
        _nested_set(result, f"{_ROOT}/down{i}", "w", _conv_w_torch_to_haiku(state_dict[f"down_convs.{i}.weight"]))
        _nested_set(result, f"{_ROOT}/down{i}", "b", sdt(f"down_convs.{i}.bias"))

    # Bottleneck
    for blk in range(2):
        bp = f"bottleneck.blk{blk}"
        hp = f"{_RESNET}/bottleneck_blk{blk}"
        _nested_set(result, f"{hp}/conv0", "w", _conv_w_torch_to_haiku(state_dict[f"{bp}.conv0.weight"]))
        _nested_set(result, f"{hp}/conv0", "b", sdt(f"{bp}.conv0.bias"))
        _nested_set(result, f"{hp}/conv1", "w", _conv_w_torch_to_haiku(state_dict[f"{bp}.conv1.weight"]))
        _nested_set(result, f"{hp}/conv1", "b", sdt(f"{bp}.conv1.bias"))
        _nested_set(result, f"{hp}/ln0", "scale", sdt(f"{bp}.ln0.ln.weight"))
        _nested_set(result, f"{hp}/ln0", "offset", sdt(f"{bp}.ln0.ln.bias"))
        _nested_set(result, f"{hp}/ln1", "scale", sdt(f"{bp}.ln1.ln.weight"))
        _nested_set(result, f"{hp}/ln1", "offset", sdt(f"{bp}.ln1.ln.bias"))
    if with_attention:
        _attn_torch_to_haiku(
            state_dict, "bottleneck.attn", result, _ATTN, "bottleneck_attn"
        )

    # Decoder
    for j in range(n_stages):
        hs = n_stages - 1 - j
        _nested_set(result, f"{_ROOT}/up{hs}", "w", _conv_w_torch_to_haiku(state_dict[f"up_convs.{j}.weight"]))
        _nested_set(result, f"{_ROOT}/up{hs}", "b", sdt(f"up_convs.{j}.bias"))
        for blk in range(2):
            bp = f"dec_stacks.{j}.blk{blk}"
            hp = f"{_RESNET}/dec{hs}_blk{blk}"
            _nested_set(result, f"{hp}/conv0", "w", _conv_w_torch_to_haiku(state_dict[f"{bp}.conv0.weight"]))
            _nested_set(result, f"{hp}/conv0", "b", sdt(f"{bp}.conv0.bias"))
            _nested_set(result, f"{hp}/conv1", "w", _conv_w_torch_to_haiku(state_dict[f"{bp}.conv1.weight"]))
            _nested_set(result, f"{hp}/conv1", "b", sdt(f"{bp}.conv1.bias"))
            _nested_set(result, f"{hp}/ln0", "scale", sdt(f"{bp}.ln0.ln.weight"))
            _nested_set(result, f"{hp}/ln0", "offset", sdt(f"{bp}.ln0.ln.bias"))
            _nested_set(result, f"{hp}/ln1", "scale", sdt(f"{bp}.ln1.ln.weight"))
            _nested_set(result, f"{hp}/ln1", "offset", sdt(f"{bp}.ln1.ln.bias"))
            skip_key = f"{bp}.skip_proj.weight"
            if skip_key in state_dict:
                _nested_set(
                    result, f"{hp}/skip_proj", "w",
                    _skip_proj_torch_to_haiku(state_dict[skip_key]),
                )
        if with_attention:
            _attn_torch_to_haiku(
                state_dict, f"dec_stacks.{j}.attn", result, _ATTN, f"dec{hs}_attn"
            )

    # Output projection  (direct sub-module of __call__)
    _nested_set(result, f"{_ROOT}/tok0_proj", "w", _linear_w_torch_to_haiku(state_dict["output_proj.weight"]))
    _nested_set(result, f"{_ROOT}/tok0_proj", "b", sdt("output_proj.bias"))

    return result


# ── High-level extraction & injection ─────────────────────────────────────────

def extract_unet_state_dict(ckpt_path: Path | str) -> dict[str, torch.Tensor]:
    """
    Extract the bare GlobalUNet1DEmbedder state_dict from an NPE ``posterior.pkl``.

    sbi wraps the user's embedding inside ``nn.Sequential(StandardizeInputs,
    GlobalUNet1DEmbedder)``.  Calling ``embed_net.state_dict()`` on the
    Sequential returns keys prefixed with ``1.`` (e.g. ``1.init_conv.weight``).
    This helper accesses the UNet at index 1 directly to get bare keys.

    Returns
    -------
    dict[str, Tensor] with bare keys like ``init_conv.weight``, ready for
    ``pytorch_state_dict_to_haiku()``.
    """
    with open(ckpt_path, "rb") as f:
        payload = pickle.load(f)
    posterior = payload["posterior"]
    embed_seq = posterior.posterior_estimator._embedding_net  # nn.Sequential
    unet = embed_seq[1]  # index 0 = StandardizeInputs, index 1 = GlobalUNet1DEmbedder
    return dict(unet.state_dict())


def inject_into_simformer_checkpoint(
    pytorch_ckpt_path: Path | str,
    simformer_ckpt_path: Path | str,
    output_path: Path | str,
    channels: tuple = (32, 64, 128, 256),
    with_attention: bool = True,
) -> None:
    """
    Load the NPE checkpoint, convert the UNet weights, and inject them into
    a Simformer checkpoint.

    Parameters
    ----------
    pytorch_ckpt_path   : path to NPE ``posterior.pkl``
    simformer_ckpt_path : path to Simformer ``checkpoint_step*.pkl``
    output_path         : destination path for the modified checkpoint
    channels            : UNet channel progression
    with_attention      : whether attention layers are present
    """
    pt_sd = extract_unet_state_dict(pytorch_ckpt_path)

    haiku_embed_params = pytorch_state_dict_to_haiku(
        pt_sd, channels=channels, with_attention=with_attention
    )

    with open(simformer_ckpt_path, "rb") as f:
        sf_ckpt = pickle.load(f)

    sf_ckpt["params"] = _deep_update(sf_ckpt["params"], haiku_embed_params)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "wb") as f:
        pickle.dump(sf_ckpt, f)
    print(f"[weight_transfer] Injected NPE weights → {output_path}")


# ── Diagnostics ───────────────────────────────────────────────────────────────

def test_shape_match(
    pytorch_model: GlobalUNet1DEmbedder,
    haiku_params: dict,
    channels: tuple = (32, 64, 128, 256),
    with_attention: bool = True,
    verbose: bool = True,
) -> bool:
    """
    Verify that every converted weight has the expected shape.

    Returns True if all shapes match, False otherwise.
    """
    converted = haiku_to_pytorch_state_dict(
        haiku_params, channels=channels, with_attention=with_attention
    )
    pt_sd = pytorch_model.state_dict()

    all_ok = True
    for key, tensor in converted.items():
        if key not in pt_sd:
            print(f"  MISSING in PyTorch model: {key}")
            all_ok = False
            continue
        expected = pt_sd[key].shape
        got = tuple(tensor.shape)
        ok = expected == got
        if not ok:
            all_ok = False
        if verbose or not ok:
            status = "OK" if ok else "MISMATCH"
            print(f"  [{status}] {key}: expected {expected}, got {got}")

    return all_ok


def print_key_mapping(channels: tuple = (32, 64, 128, 256), with_attention: bool = True) -> None:
    """Print the full PyTorch ↔ Haiku key mapping table."""
    C = list(channels)
    n_stages = len(C) - 1
    rows = [
        ("init_conv.weight", f"{_ROOT}/init_conv/w"),
        ("init_conv.bias",   f"{_ROOT}/init_conv/b"),
    ]
    for i in range(n_stages):
        for blk in range(2):
            for layer in ["conv0", "conv1"]:
                for wt in ["weight", "bias"]:
                    haiku_wt = "w" if wt == "weight" else "b"
                    rows.append((
                        f"enc_stacks.{i}.blk{blk}.{layer}.{wt}",
                        f"{_RESNET}/enc{i}_blk{blk}/{layer}/{haiku_wt}",
                    ))
        if with_attention:
            rows.append((f"enc_stacks.{i}.attn.ln.ln.weight", f"{_ATTN}/enc{i}_attn_ln/scale"))
            rows.append((f"enc_stacks.{i}.attn.mha.in_proj_weight", f"{_ATTN}/enc{i}_attn_mha/query,key,value/w"))
        rows.append((f"down_convs.{i}.weight", f"{_ROOT}/down{i}/w"))
        rows.append((f"down_convs.{i}.bias",   f"{_ROOT}/down{i}/b"))
    for blk in range(2):
        for layer in ["conv0", "conv1"]:
            for wt in ["weight", "bias"]:
                haiku_wt = "w" if wt == "weight" else "b"
                rows.append((
                    f"bottleneck.blk{blk}.{layer}.{wt}",
                    f"{_RESNET}/bottleneck_blk{blk}/{layer}/{haiku_wt}",
                ))
    if with_attention:
        rows.append(("bottleneck.attn.ln.ln.weight", f"{_ATTN}/bottleneck_attn_ln/scale"))
        rows.append(("bottleneck.attn.mha.in_proj_weight", f"{_ATTN}/bottleneck_attn_mha/query,key,value/w"))
    for j in range(n_stages):
        hs = n_stages - 1 - j
        rows.append((f"up_convs.{j}.weight", f"{_ROOT}/up{hs}/w"))
        rows.append((f"up_convs.{j}.bias",   f"{_ROOT}/up{hs}/b"))
        for blk in range(2):
            for layer in ["conv0", "conv1"]:
                for wt in ["weight", "bias"]:
                    haiku_wt = "w" if wt == "weight" else "b"
                    rows.append((
                        f"dec_stacks.{j}.blk{blk}.{layer}.{wt}",
                        f"{_RESNET}/dec{hs}_blk{blk}/{layer}/{haiku_wt}",
                    ))
        if with_attention:
            rows.append((f"dec_stacks.{j}.attn.ln.ln.weight", f"{_ATTN}/dec{hs}_attn_ln/scale"))
            rows.append((f"dec_stacks.{j}.attn.mha.in_proj_weight", f"{_ATTN}/dec{hs}_attn_mha/query,key,value/w"))
    rows += [
        ("output_proj.weight",  f"{_ROOT}/tok0_proj/w"),
        ("output_proj.bias",    f"{_ROOT}/tok0_proj/b"),
        ("output_norm.*",       "(no Haiku counterpart — skip)"),
    ]
    print(f"{'PyTorch key':<55}  Haiku param path")
    print("-" * 120)
    for pt, hk in rows:
        print(f"  {pt:<53}  {hk}")


# ── Internal helpers ──────────────────────────────────────────────────────────

def _nested_get(d: dict, path: str):
    """Retrieve a value from a Haiku-style flat two-level param dict.

    Haiku params are structured as ``{module_path: {param_name: array}}``,
    where ``module_path`` contains literal ``/`` characters (e.g.
    ``"global_unet1d_embedder/init_conv"``).

    *path* is a full param path like ``"module/~/sub/w"``; the last ``/``
    separates the module path from the parameter name.
    """
    idx = path.rfind("/")
    module_path, param_name = path[:idx], path[idx + 1:]
    if module_path not in d:
        raise KeyError(f"Path not found: {path!r}  (module {module_path!r} missing)")
    sub = d[module_path]
    if param_name not in sub:
        raise KeyError(f"Path not found: {path!r}  (param {param_name!r} missing in {module_path!r})")
    return sub[param_name]


def _nested_exists(d: dict, path: str) -> bool:
    try:
        _nested_get(d, path)
        return True
    except KeyError:
        return False


def _nested_set(d: dict, path: str, key: str, val) -> None:
    """Set ``d[path][key] = val`` in Haiku's flat two-level dict structure.

    *path* is the module path (e.g. ``"global_unet1d_embedder/init_conv"``),
    *key* is the parameter name (e.g. ``"w"``).
    """
    if path not in d:
        d[path] = {}
    d[path][key] = val


def _deep_update(base: dict, update: dict) -> dict:
    """Recursively update ``base`` with ``update``."""
    result = dict(base)
    for k, v in update.items():
        if k in result and isinstance(result[k], dict) and isinstance(v, dict):
            result[k] = _deep_update(result[k], v)
        else:
            result[k] = v
    return result
