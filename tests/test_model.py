from dataclasses import replace

import torch

from multi_gpu_llm_lab.model import GPT, GPTConfig


def test_gpt_with_eager_attention_computes_the_same_logits_as_flash_attention():
    config = GPTConfig(n_layer=2, n_head=2, n_embd=16, block_size=8, vocab_size=32)
    flash = GPT(replace(config, flash=True))
    eager = GPT(replace(config, flash=False))
    eager.load_state_dict(flash.state_dict(), strict=False)
    tokens = torch.randint(0, 32, (2, 8))

    eager_logits, _ = eager(tokens, tokens)

    assert torch.allclose(eager_logits, flash(tokens, tokens)[0], atol=1e-5)
