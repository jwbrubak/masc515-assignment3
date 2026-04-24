# MASC 515 Assignment 3: microgpt extensions

This repository starts from the original `microgpt.py` implementation and adds four transformer techniques:

- Gaussian Error Linear Units (GELUs)
- LoRA (Low-Rank Adaptation)
- RoPE (Rotary Position Embedding)
- Mixture of Experts (MoE)

## How to run

```powershell
python microgpt.py
```

The script downloads `input.txt` automatically if it is missing, trains the small character-level GPT, and prints generated names.

For a quick smoke test, run fewer training steps:

```powershell
$env:MICROGPT_STEPS = "2"
python microgpt.py
```

## GELU

GELU is an activation function used in many transformer MLP blocks. The original code used ReLU, which returns `x` for positive inputs and `0` for negative inputs. GELU is smoother: it keeps positive values mostly unchanged, but lets some negative values partially pass through.

In this implementation, `gelu(x)` uses the common tanh approximation:

```python
0.5 * x * (1 + tanh(sqrt(2 / pi) * (x + 0.044715 * x ** 3)))
```

Because this project has its own tiny autograd engine, I added `Value.tanh()` so gradients can flow through GELU during `loss.backward()`.

## LoRA

LoRA adapts a large weight matrix using two smaller low-rank matrices. Instead of only using:

```python
W @ x
```

the model computes:

```python
W @ x + scale * B @ (A @ x)
```

where `A` compresses the input into a small rank dimension, and `B` expands it back to the original output dimension. In `microgpt.py`, LoRA adapters are added to the attention query and value projections:

- `attn_wq_lora_a`, `attn_wq_lora_b`
- `attn_wv_lora_a`, `attn_wv_lora_b`

This demonstrates the main LoRA idea: a small trainable update can modify an existing projection without replacing the full matrix.

## RoPE

RoPE gives the attention mechanism position information by rotating query and key vectors according to token position. Instead of relying only on learned position embeddings, RoPE changes the geometry of attention directly.

The function `apply_rope(x, pos_id)` processes each attention head in pairs of dimensions. For each pair, it applies a 2D rotation:

```python
x0' = x0 * cos(angle) - x1 * sin(angle)
x1' = x0 * sin(angle) + x1 * cos(angle)
```

The angle depends on the token position and the dimension index. Queries and keys are rotated before attention scores are computed, so tokens can attend based on relative positional structure.

## Mixture of Experts

MoE replaces one MLP with multiple expert MLPs plus a router. The router produces weights saying how much each expert should contribute for the current token.

In this implementation:

1. `moe_router` computes router logits from the current hidden state.
2. `softmax()` turns those logits into expert weights.
3. Each expert runs its own `fc1 -> GELU -> fc2` MLP.
4. The final MoE output is the weighted sum of the expert outputs.

This uses a soft mixture instead of top-k routing so the tiny educational autograd engine can send gradients through all experts and the router.

## Git workflow used

After editing the code and README, the Step 2 workflow is:

```powershell
git status
git add microgpt.py README.md
git commit -m "Implement Step 2 transformer extensions"
git push
```

`git status` shows what changed, `git add` stages files for the next snapshot, `git commit` creates the local snapshot, and `git push` uploads it to GitHub.
