# Why CoreML/ANE Loses For Batch-1 MoE Decode

## One-line takeaway

At `batch=1`, `top_k=2`, and `d_model=2048`, the hybrid CoreML path is slower because it turns MoE expert execution into several small, sequential `predict()` calls, while the MLX path keeps expert work fused on the GPU.

## Figure 1. Two different execution shapes

### Pure MLX path: one fused MoE segment

```text
token t
  |
  v
[attention on GPU]
  |
  v
[router on GPU]
  |
  v
[selected experts run in one fused MLX path]
  |
  v
[shared expert + residual + next layer]
```

Mental model: one wide highway. The selected experts are packed into one trip.

### Hybrid CoreML path: multiple tiny remote calls

```text
token t
  |
  v
[attention on GPU]
  |
  v
[router on GPU]
  |
  v
[materialize routing]
  |
  +--> [CoreML predict(expert A)] --+
  |                                 |
  +--> [CoreML predict(expert B)] --+--> [sum + shared expert + next layer]
```

Mental model: several side roads with a toll booth at each entrance.

What changes is not just "where compute runs." The execution shape changes:

- MLX baseline uses fused expert dispatch with `mx.gather_mm`.
- Hybrid path loops over selected experts and calls CoreML once per selected expert.
- That fixed per-call tax dominates at batch-1 decode.

Code anchors:

- Fused MLX expert path: [models/transformer_block.py](/Users/adriendjonkep/Documents/mlx-coreml-hybrid/models/transformer_block.py#L134)
- Hybrid per-expert loop: [hybrid/hybrid_transformer_loop.py](/Users/adriendjonkep/Documents/mlx-coreml-hybrid/hybrid/hybrid_transformer_loop.py#L150)
- Bridge timing split: [hybrid/bridge.py](/Users/adriendjonkep/Documents/mlx-coreml-hybrid/hybrid/bridge.py#L72)

## Figure 2. Where the extra latency comes from

Observed headline numbers:

- Pure MLX graph mode: about `5.8 ms/token`
- All experts on CoreML: about `25.2 ms/token`
- Materialization only: about `0.018 ms/token`

### Latency decomposition

```text
Pure MLX token
|----- base transformer work on MLX/GPU -----|   ~= 5.8 ms

Hybrid CoreML token
|----- same base transformer work -----| + |-- repeated CoreML call tax --|
                                       5.8 ms         ~19.4 ms extra
```

### Bridge breakdown per CoreML expert call

```text
[MLX -> NumPy] + [CoreML predict()] + [NumPy -> MLX]
    tiny              dominant            tiny
```

Interpretation:

- The copy/materialization path is not the issue.
- The expensive part is the `predict()` invocation itself.
- So this is primarily runtime scheduling / dispatch overhead, not data movement overhead.

Important nuance:

- "Loaded experts" is model capacity, not calls per token.
- The actual number of `predict()` calls per token is bounded by selected routed experts.
- With `top_k=2`, each layer can trigger at most 2 expert calls per token.

## Figure 3. Why async helped at small `d`, but not at `d=2048`

### Small model regime

```text
token time = [tiny compute] + [coordination overhead]
```

When compute is tiny, pipelining and async scheduling can hide a meaningful fraction of total time.

### Larger model regime (`d=2048`)

```text
token time = [real GPU compute] + [smaller coordination share]
```

Now the GPU kernels are large enough that there is much less idle coordination to hide.

Mental picture:

- At small `d`, the machine spends too much time asking hardware to work.
- At `d=2048`, the machine is actually busy doing useful GPU math.
- Async helps most when launch/sync overhead is a large slice of token time.
- Async helps less when the step is already compute-shaped.

This matches:

- `Phase 2 graph`: about `5.80 ms/token`
- `Phase 3 all`: about `6.07 ms/token`

Those are effectively the same regime: compute-dominated enough that extra scheduling tricks do not buy much.

## Slide-ready explanation

### Slide title

Why CoreML/ANE Hurts MoE Decode At `batch=1`

### Core message

The experiment does **not** show that ANE is inherently bad at matrix math. It shows that the current **per-expert bridge architecture** is wrong for batch-1 decode.

### Supporting points

1. The MLX baseline keeps MoE expert work fused.
2. The hybrid path breaks expert work into separate sequential CoreML calls.
3. The bridge copy cost is tiny, so the loss is not from moving tensors.
4. The dominant penalty is fixed `predict()` overhead paid once per selected CoreML expert.
5. At `d=2048`, MLX GPU compute is already large enough that async coordination tricks no longer matter much.

### Implication

ANE only becomes interesting if we reduce the number of CoreML calls or overlap them with independent GPU work.

## What would actually make ANE competitive?

### Better architecture 1: batch several experts into one CoreML call

```text
bad:   predict(expert A) + predict(expert B)
better: predict(expert_group[A,B,...])
```

This is the idea behind [models/expert_mlp.py](/Users/adriendjonkep/Documents/mlx-coreml-hybrid/models/expert_mlp.py#L40).

### Better architecture 2: true heterogeneous overlap

```text
GPU: attention for token t+1
ANE: expert MLP for token t
CPU: routing / bookkeeping
```

The key is concurrency across devices, not sequential handoff.

## Phase 4b: Why Batching Still Did Not Save CoreML

Phase 4b tested a stronger version of the hybrid idea:

- not one CoreML call per selected expert
- but one `ExpertMLPGroup` CoreML call per layer
- across a 2D sweep of `d_model` and `batch_size`

Result:

- MLX won at every tested point
- no crossover was found

### Figure 4. What changed from Phase 4 to Phase 4b

```text
Phase 4
MLX router -> predict(expert A) -> predict(expert B) -> combine
           many small CoreML calls

Phase 4b
MLX router -> build expert_weights -> predict(expert_group) -> combine
           one larger CoreML call per layer
```

This setup is implemented in [hybrid/batched_hybrid_loop.py](/Users/adriendjonkep/Documents/mlx-coreml-hybrid/hybrid/batched_hybrid_loop.py#L160).

At first glance, this should help:

- fewer CoreML calls
- larger batches should amortize fixed overhead

But the grouped CoreML model changes the compute pattern in a worse way.

### Figure 5. The grouped CoreML model gives up sparsity

The grouped expert model is defined in [models/expert_mlp.py](/Users/adriendjonkep/Documents/mlx-coreml-hybrid/models/expert_mlp.py#L40).

Its forward pass does this:

```text
run expert 0
run expert 1
run expert 2
run expert 3
stack outputs
apply routing weights
sum
```

This is visible in [models/expert_mlp.py](/Users/adriendjonkep/Documents/mlx-coreml-hybrid/models/expert_mlp.py#L66).

So the comparison is no longer:

- sparse MLX versus sparse CoreML

It is:

- MLX sparse top-k dispatch
- CoreML dense all-expert execution, then weighted sum

That is a structural disadvantage for CoreML.

### Figure 6. Why batch did not create a crossover

Expected hypothesis:

```text
hybrid time = fixed call overhead + useful compute
larger batch => fixed overhead amortizes
```

What the experiment actually measured:

```text
hybrid time = CoreML predict() cost that grows with input size
            + dense all-experts compute
            + tiny bridge copy cost
```

This is why the result kept favoring MLX:

- bridge copy cost stayed small
- `predict()` itself got slower with larger batch and larger `d_model`
- the grouped CoreML model computed all experts, not just top-k
- MLX still used fused sparse dispatch

So batching reduced the number of CoreML calls, but it did **not** preserve the main efficiency advantage of MoE.

### Phase 4b takeaway

Batching solved only part of the problem:

- yes, it reduced CoreML call count
- no, it did not make the CoreML path sparse
- therefore no crossover appeared

In other words:

- Phase 4 failed because there were too many small CoreML calls
- Phase 4b failed because the grouped CoreML model did too much dense work

## Final mental model

Do not picture this experiment as "GPU versus ANE."

Picture it as:

- MLX: one fused highway
- Current CoreML hybrid: many small toll booths

At batch-1 decode, the toll booths dominate before ANE has enough work to show an advantage.
