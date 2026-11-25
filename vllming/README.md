# SkinnyVllm notes
Link to model: https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct
wrong one i use not instruct

Weights are in B16 Format
llm architecture article: https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison


### Safetenors format:
header size (8 bytes unsigned)
header
tensors data

### Dump of Hugging Face Transformers LlamaForCasualLm Obj (the -> text one)
LlamaForCausalLM(
  (model): LlamaModel(
    (embed_tokens): Embedding(128256, 2048)
    (layers): ModuleList(
      (0-15): 16 x LlamaDecoderLayer(
        (self_attn): LlamaAttention(
          (q_proj): Linear(in_features=2048, out_features=2048, bias=False)
          (k_proj): Linear(in_features=2048, out_features=512, bias=False)
          (v_proj): Linear(in_features=2048, out_features=512, bias=False)
          (o_proj): Linear(in_features=2048, out_features=2048, bias=False)
        )
        (mlp): LlamaMLP(
          (gate_proj): Linear(in_features=2048, out_features=8192, bias=False)
          (up_proj): Linear(in_features=2048, out_features=8192, bias=False)
          (down_proj): Linear(in_features=8192, out_features=2048, bias=False)
          (act_fn): SiLUActivation()
        )
        (input_layernorm): LlamaRMSNorm((2048,), eps=1e-05)
        (post_attention_layernorm): LlamaRMSNorm((2048,), eps=1e-05)
      )
    )
    (norm): LlamaRMSNorm((2048,), eps=1e-05)
    (rotary_emb): LlamaRotaryEmbedding()
  )
  (lm_head): Linear(in_features=2048, out_features=128256, bias=False)
)


### bfloat16

### implementation
using nlohmann json (json for modern c+) 3.12.0
Using ai generated build script for now

### Embeddings:
token embeddings: fixed vectors assigned to input tokens at the beginning of llm
- not the same as contextual representations that evolve and are later produced 




















