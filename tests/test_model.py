import math

import pytest
import torch
import torch.nn.functional as F

from yuan800m.config import YuanConfig
from yuan800m.corpus import build_documents
from yuan800m.export_hf import load_hf_weights, save_hf_checkpoint
from yuan800m.model import YuanForCausalLM
from yuan800m.tokenizer import train_tokenizer


def test_parameter_formula_matches_module():
    config = YuanConfig.tiny()
    model = YuanForCausalLM(config)
    counted = sum(param.numel() for param in model.parameters())
    assert counted == config.parameter_count()


def test_full_model_is_about_0_8b():
    config = YuanConfig.full()
    count = config.parameter_count()
    assert count == 799_756_288
    assert 790_000_000 <= count <= 810_000_000
    assert config.tie_word_embeddings is True
    assert config.hidden_size == 2048
    assert config.num_hidden_layers == 12
    assert config.intermediate_size == 6720
    assert config.vocab_size == 50257


def test_forward_shape_and_finite():
    config = YuanConfig.tiny()
    model = YuanForCausalLM(config)
    tokens = torch.randint(0, config.vocab_size, (2, 8))
    logits = model(tokens)
    assert logits.shape == (2, 8, config.vocab_size)
    assert torch.isfinite(logits).all()


def test_overfit_one_batch():
    torch.manual_seed(0)
    config = YuanConfig.tiny()
    model = YuanForCausalLM(config)
    batch = torch.randint(0, config.vocab_size, (4, 32))
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, betas=(0.9, 0.95), eps=1e-6)
    losses = []
    for _ in range(40):
        optimizer.zero_grad(set_to_none=True)
        logits = model(batch[:, :-1])
        loss = F.cross_entropy(logits.reshape(-1, config.vocab_size), batch[:, 1:].reshape(-1))
        loss.backward()
        optimizer.step()
        losses.append(float(loss.item()))
    assert math.isfinite(losses[-1])
    assert losses[-1] < losses[0] * 0.5


def test_corpus_is_deterministic():
    first = build_documents(seed=1, n_zh=3, n_en=3, n_math=5, canary_repeats=2)
    second = build_documents(seed=1, n_zh=3, n_en=3, n_math=5, canary_repeats=2)
    third = build_documents(seed=2, n_zh=3, n_en=3, n_math=5, canary_repeats=2)
    assert first == second
    assert first != third
    assert any("自检句" in doc for doc in first)


def test_tokenizer_roundtrip_and_special_ids():
    docs = ["hello world", "你好，世界", "12+7=19", "Once upon a time"] * 30
    tokenizer = train_tokenizer(docs, vocab_size=300)
    assert tokenizer.get_vocab_size() == 300
    assert tokenizer.token_to_id("<unk>") == 0
    assert tokenizer.token_to_id("<s>") == 1
    assert tokenizer.token_to_id("</s>") == 2
    assert tokenizer.token_to_id("<pad>") == 3
    for text in ("hello world", "你好，世界", "12+7=19"):
        assert tokenizer.decode(tokenizer.encode(text).ids) == text


def test_hf_checkpoint_roundtrip(tmp_path):
    torch.manual_seed(1)
    config = YuanConfig.tiny()
    model = YuanForCausalLM(config)
    docs = ["alpha beta", "你好 世界", "3+4=7"] * 40
    tokenizer = train_tokenizer(docs, 300)
    save_hf_checkpoint(model, tokenizer, config, tmp_path, dtype=torch.float32)
    tokens = torch.randint(0, config.vocab_size, (2, 6))
    with torch.no_grad():
        original = model(tokens)
    restored = YuanForCausalLM(config)
    load_hf_weights(restored, tmp_path, torch.float32)
    with torch.no_grad():
        copied = restored(tokens)
    assert torch.allclose(original, copied, atol=1e-5, rtol=1e-5)


def test_matches_hf_llama_numerically():
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(2)
    config = YuanConfig.tiny()
    model = YuanForCausalLM(config)
    hf_config = transformers.LlamaConfig(
        vocab_size=config.vocab_size,
        hidden_size=config.hidden_size,
        intermediate_size=config.intermediate_size,
        num_hidden_layers=config.num_hidden_layers,
        num_attention_heads=config.num_attention_heads,
        num_key_value_heads=config.num_key_value_heads,
        max_position_embeddings=config.max_position_embeddings,
        rms_norm_eps=config.rms_norm_eps,
        rope_theta=config.rope_theta,
        tie_word_embeddings=True,
        attention_bias=False,
        mlp_bias=False,
        hidden_act="silu",
        bos_token_id=config.bos_token_id,
        eos_token_id=config.eos_token_id,
        pad_token_id=None,
    )
    hf_config._attn_implementation = "eager"
    hf_model = transformers.LlamaForCausalLM(hf_config)
    missing, unexpected = hf_model.load_state_dict(model.hf_state_dict(), strict=False)
    real_missing = [key for key in missing if "inv_freq" not in key]
    assert real_missing == []
    assert unexpected == []
    hf_model.lm_head.weight = hf_model.model.embed_tokens.weight
    tokens = torch.randint(0, config.vocab_size, (2, 16))
    with torch.no_grad():
        ours = model(tokens).float()
        theirs = hf_model(tokens).logits.float()
    assert ours.shape == theirs.shape, (tuple(ours.shape), tuple(theirs.shape))
    assert torch.allclose(ours, theirs, atol=1e-4, rtol=1e-4), (ours - theirs).abs().max().item()
