"""Interactive Streamlit inspector for learned-prior transformer checkpoints.

Run with streamlit run app.py
"""
from __future__ import annotations

import io
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
import torch
from transformers import AutoTokenizer

from checkpoints import default_checkpoint, tokenizer_dir
from generate import choose_device
from model import PriorTransformer

st.set_page_config(page_title="transformer-prior inspector", layout="wide")
st.title("transformer-prior inspector")
st.caption("Inspect learned prior parameters, post-softmax per-head attention, and module activations.")


def first_tensor(value):
    if torch.is_tensor(value):
        return value
    if isinstance(value, (tuple, list)):
        for item in value:
            found = first_tensor(item)
            if found is not None:
                return found
    if isinstance(value, dict):
        for item in value.values():
            found = first_tensor(item)
            if found is not None:
                return found
    return None


def to_matrix(tensor, batch_index=0):
    tensor = tensor.detach().float().cpu()
    original_shape = tuple(tensor.shape)
    if tensor.ndim == 0:
        matrix = tensor.reshape(1, 1)
    elif tensor.ndim == 1:
        matrix = tensor.reshape(1, -1)
    elif tensor.ndim == 2:
        matrix = tensor
    else:
        batch_index = min(max(int(batch_index), 0), tensor.shape[0] - 1)
        tensor = tensor[batch_index]
        if tensor.ndim == 1:
            matrix = tensor.reshape(1, -1)
        elif tensor.ndim == 2:
            matrix = tensor
        else:
            matrix = tensor.reshape(tensor.shape[0], -1)
    return matrix[:512, :512], original_shape


def show_heatmap(tensor, title, batch_index=0, x_labels=None, y_labels=None):
    matrix, original_shape = to_matrix(tensor, batch_index)
    fig = px.imshow(
        matrix.numpy(), aspect="auto", color_continuous_scale="RdBu_r",
        origin="upper", labels={"x": "Column", "y": "Row", "color": "Value"},
        title=f"{title} · source shape {original_shape}",
    )
    if x_labels:
        n = min(len(x_labels), matrix.shape[1])
        fig.update_xaxes(tickmode="array", tickvals=list(range(n)), ticktext=x_labels[:n])
    if y_labels:
        n = min(len(y_labels), matrix.shape[0])
        fig.update_yaxes(tickmode="array", tickvals=list(range(n)), ticktext=y_labels[:n])
    fig.update_layout(height=620, margin=dict(l=20, r=20, t=60, b=30))
    st.plotly_chart(fig, use_container_width=True)


def load_prior_file(upload, device, expected_dim, max_len):
    raw = torch.load(io.BytesIO(upload.getvalue()), map_location="cpu", weights_only=False)
    if isinstance(raw, dict):
        for key in ("prior_tokens", "prior", "tensor"):
            if key in raw:
                raw = raw[key]
                break
    if not torch.is_tensor(raw):
        raise ValueError("The .pt file must contain a tensor or a dict with prior_tokens/prior/tensor.")
    raw = raw.detach().float()
    if raw.ndim == 3 and raw.shape[0] == 1:
        raw = raw.squeeze(0)
    if raw.ndim != 2:
        raise ValueError(f"Expected prior shape [S,D] or [1,S,D], got {tuple(raw.shape)}")
    if raw.shape[1] != expected_dim:
        raise ValueError(f"Prior feature dimension must be {expected_dim}; file has {raw.shape[1]}.")
    if raw.shape[0] > max_len:
        raise ValueError(f"Prior length must be <= {max_len}; file has {raw.shape[0]}.")
    return raw.to(device)


with st.sidebar:
    st.header("Checkpoint")
    checkpoint_path = st.text_input("Checkpoint path", str(default_checkpoint()))
    checkpoint_upload = st.file_uploader("Or upload checkpoint", type=["pt", "pth"], key="checkpoint")
    tokenizer_path = st.text_input("Tokenizer directory / name", placeholder="Use tokenizer beside checkpoint")
    load_clicked = st.button("Load model", type="primary", use_container_width=True)
    st.caption("Device priority: CUDA → Intel XPU → CPU.")

if "bundle" not in st.session_state:
    st.session_state.bundle = None
if load_clicked:
    try:
        dev = choose_device()
        ckpt = (
            torch.load(io.BytesIO(checkpoint_upload.getvalue()), map_location="cpu", weights_only=True)
            if checkpoint_upload else
            torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        )
        cfg = ckpt["config"]
        if tokenizer_path:
            source = tokenizer_path
        elif not checkpoint_upload:
            source = tokenizer_dir(Path(checkpoint_path).parent)
            if not (source / "tokenizer_config.json").is_file():
                source = cfg.get("output_dir", cfg.get("tokenizer", "gpt2"))
        else:
            source = cfg.get("output_dir", cfg.get("tokenizer", "gpt2"))
        tokenizer = AutoTokenizer.from_pretrained(source)
        model = PriorTransformer(
            vocab_size=ckpt["vocab_size"], d_model=cfg["d_model"],
            n_blocks=cfg["n_blocks"], n_heads=cfg["n_heads"],
            max_seq_len=cfg["block_size"], max_prior_len=cfg["prior_len"],
            dropout=cfg.get("dropout", 0.0),
            attn_include_x=cfg.get("attn_include_x", True),
        ).to(dev)
        model.load_state_dict(ckpt["model"])
        model.eval()
        st.session_state.bundle = (model, tokenizer, cfg, dev)
        st.session_state.inspect_result = None
        st.success(f"Loaded on {dev}. Learned prior shape: {tuple(model.prior_tokens.shape)}")
    except Exception as exc:
        st.error(f"Could not load model: {exc}")

bundle = st.session_state.bundle
if bundle is None:
    st.info("Load a trained checkpoint, or train one first with `python train.py`.")
    st.stop()

model, tokenizer, cfg, device = bundle
max_x, max_p = int(cfg["block_size"]), int(cfg["prior_len"])

st.subheader("1. Input sequence X")
source = st.radio("Input source", ["Type text", "Upload .txt", "Random token IDs"],
                  horizontal=True, key="x_source")
x_text = ""
x_ids = None
if source == "Type text":
    x_text = st.text_area("Text input", "Once upon a time, a small fox lived in a forest.", height=120)
elif source == "Upload .txt":
    upload = st.file_uploader("Choose text file", type=["txt"], key="x_text_file")
    if upload:
        x_text = upload.getvalue().decode("utf-8", errors="replace")
        st.text_area("File preview", x_text[:4000], height=120, disabled=True)
else:
    n = st.slider("Number of random input tokens", 1, max_x, min(24, max_x))
    seed = st.number_input("Input random seed", min_value=0, value=123)
    gen = torch.Generator().manual_seed(int(seed))
    x_ids = torch.randint(0, len(tokenizer), (n,), generator=gen).tolist()
    st.code(tokenizer.decode(x_ids))

if x_ids is None:
    x_ids = tokenizer.encode(x_text, add_special_tokens=False)[:max_x]
if len(x_ids) > max_x:
    st.warning(f"Input truncated to {max_x} tokens.")
if not x_ids:
    st.error("Input X must contain at least one token.")

st.subheader("2. Learned prior P")
prior_sources = (
    ["Checkpoint learned prior"] if max_p == 0 else
    ["Checkpoint learned prior", "Upload prior tensor (.pt)", "Randomly initialise prior"]
)
prior_mode = st.radio("Prior source", prior_sources, horizontal=True)
prior_override = None
if prior_mode == "Checkpoint learned prior":
    prior_override = None
    st.caption(
        "This checkpoint has no prior slots."
        if max_p == 0 else
        "Uses the trainable `model.prior_tokens` parameter loaded from the checkpoint."
    )
elif prior_mode == "Upload prior tensor (.pt)":
    prior_upload = st.file_uploader("Choose prior tensor", type=["pt", "pth"], key="prior_tensor_file")
    if prior_upload:
        try:
            prior_override = load_prior_file(prior_upload, device, model.d_model, max_p)
        except Exception as exc:
            st.error(str(exc))
elif prior_mode == "Randomly initialise prior":
    random_len = st.slider("Random prior length", 1, max_p, max_p)
    prior_seed = st.number_input("Prior random seed", min_value=0, value=456)
    prior_scale = st.number_input("Random prior standard deviation", min_value=0.0001,
                                  max_value=2.0, value=0.02, format="%.4f")
    gen = torch.Generator(device="cpu").manual_seed(int(prior_seed))
    prior_override = torch.randn(random_len, model.d_model, generator=gen) * float(prior_scale)
    prior_override = prior_override.to(device)
    st.caption("This replaces the learned prior for this forward pass only; it does not update the checkpoint.")

active_prior = model.prior_tokens.detach() if prior_override is None else prior_override.detach()
prior_stats = {"prior shape": tuple(active_prior.shape)}
if active_prior.numel():
    prior_stats.update({
        "min": float(active_prior.min()),
        "max": float(active_prior.max()),
        "mean": float(active_prior.mean()),
        "std": float(active_prior.std(unbiased=False)),
    })
st.write(prior_stats)

if st.button("Run forward pass", type="primary", disabled=not bool(x_ids)):
    try:
        activations = {}
        handles = []
        for name, module in model.named_modules():
            if not name:
                continue
            def save_hook(_module, _inputs, output, module_name=name):
                tensor = first_tensor(output)
                if tensor is not None:
                    activations[module_name] = tensor.detach().cpu()
            handles.append(module.register_forward_hook(save_hook))
        for block in model.blocks:
            block.capture_attention = True
        x = torch.tensor([x_ids], dtype=torch.long, device=device)
        with torch.inference_mode():
            logits = model(x, prior_override=prior_override)
        for handle in handles:
            handle.remove()
        attentions = [b.last_attention_weights.detach().cpu() for b in model.blocks]
        key_masses = [b.last_key_mass.detach().cpu() for b in model.blocks]
        for block in model.blocks:
            block.capture_attention = False
        activations["learned_prior_parameter"] = active_prior.detach().cpu()
        st.session_state.inspect_result = {
            "activations": activations,
            "attention": attentions,
            "key_mass": key_masses,
            "logits": logits.detach().cpu(),
            "x_ids": list(x_ids),
            "x_tokens": tokenizer.convert_ids_to_tokens(x_ids),
            "prior": active_prior.detach().cpu(),
            "prior_source": prior_mode,
        }
        st.success(f"Forward pass complete: X={len(x_ids)} tokens; P={active_prior.shape[-2]} learned vectors.")
    except Exception as exc:
        for handle in locals().get("handles", []):
            handle.remove()
        for block in model.blocks:
            block.capture_attention = False
        st.error(f"Forward pass failed: {exc}")

result = st.session_state.get("inspect_result")
if result is None:
    st.stop()

st.subheader("3. Attention explorer")
c1, c2 = st.columns(2)
with c1:
    layer = st.selectbox("Transformer block", range(len(result["attention"])),
                         format_func=lambda i: f"Block {i}")
with c2:
    head = st.selectbox("Attention head", range(result["attention"][layer].shape[1]),
                        format_func=lambda i: f"Head {i}")
scale_by_key_mass = st.checkbox(
    "Scale post-softmax attention by projected key-vector norm",
    value=False,
    help="Multiplies each post-softmax attention weight by the L2 norm of its projected key for this head.",
)
attn = result["attention"][layer][0, head]
if scale_by_key_mass:
    attn = attn * result["key_mass"][layer][0, head].unsqueeze(0)
x_labels = ([*result["x_tokens"]] if cfg.get("attn_include_x", True) else []) + [
    f"P[{i}]" for i in range(result["prior"].shape[0])
]
view_name = "Post-softmax attention × key norm" if scale_by_key_mass else "Post-softmax attention"
show_heatmap(attn, f"{view_name} · Block {layer} · Head {head}", x_labels=x_labels,
             y_labels=result["x_tokens"])
if scale_by_key_mass:
    st.caption("Post-softmax attention probabilities multiplied by projected key-vector L2 norm. Future X positions remain zero. Rows are query positions in X; columns are the available keys.")
else:
    st.caption("Post-softmax attention probabilities. Future X positions are masked to zero. Rows are query positions in X; columns are causal X keys followed by all learned-prior slots."
               if cfg.get("attn_include_x", True) else
               "Post-softmax attention probabilities. Rows are query positions in X; columns are learned-prior slots only.")

st.subheader("4. Activation explorer")
names = list(result["activations"].keys())
names = [name for name in names if result["activations"][name].numel()]
default_idx = names.index("learned_prior_parameter") if "learned_prior_parameter" in names else 0
selected = st.selectbox("Captured tensor / module output", names, index=default_idx)
tensor = result["activations"][selected]
st.write(f"**Shape:** `{tuple(tensor.shape)}` · **dtype:** `{tensor.dtype}`")
batch_idx = 0
if tensor.ndim >= 3:
    batch_idx = st.number_input("Batch index", min_value=0, max_value=tensor.shape[0]-1, value=0)
show_heatmap(tensor, f"Activation: {selected}", int(batch_idx))
flat = tensor.float()
st.write({
    "min": float(flat.min()), "max": float(flat.max()),
    "mean": float(flat.mean()), "std": float(flat.std(unbiased=False)),
    "L2 norm": float(torch.linalg.vector_norm(flat)),
})
with st.expander("Inspect tensor values"):
    st.dataframe(pd.DataFrame(to_matrix(tensor, int(batch_idx))[0].numpy()),
                 use_container_width=True)
    st.download_button(
        "Download selected activation as .pt",
        data=_tensor_bytes(tensor),
        file_name=f"{selected.replace('.', '_')}.pt",
        mime="application/octet-stream",
    )

with st.expander("Input tokenisation and model output"):
    st.dataframe(pd.DataFrame({
        "position": range(len(result["x_tokens"])),
        "token": result["x_tokens"], "token_id": result["x_ids"],
    }), use_container_width=True, hide_index=True)
    st.write(f"Logits shape: `{tuple(result['logits'].shape)}`")


def _tensor_bytes(tensor):
    buffer = io.BytesIO()
    torch.save(tensor, buffer)
    return buffer.getvalue()
