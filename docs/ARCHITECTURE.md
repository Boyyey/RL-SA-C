# Architecture Overview

This document describes the layered design of the RL Sandbox & Engine (`rl_engine`). The goal is to keep subsystems composable, testable, and independently deployable while still supporting tight integration for high-performance RL training loops.

## 1. Layer Stack

```
┌────────────────────────────────────────────────────────────┐
│                         cli / tools                        │
├──────────────────────────────────┬─────────────────────────┤
│ experiment configs & logging     │ render (ASCII / SDL2)   │
├───────────────┬───────────────┬──┴─────┬──────────────────┤
│ algo          │ replay        │ env    │ multiagent        │
├───────────────┴───────────────────────┴───────────────────┤
│ physics engine (for continuous control envs)              │
├───────────────────────────────────────────────────────────┤
│ nn (layers, losses, optimizers, autograd)                 │
├───────────────────────────────────────────────────────────┤
│ core (math, tensors, memory, utils)                       │
└───────────────────────────────────────────────────────────┘
```

The lower layers have zero knowledge of RL concepts, keeping them reusable for other workloads. Higher layers opt-in to the capabilities they need.

## 2. Module Summaries

### `core/`
- **Math primitives**: vector/matrix struct definitions, allocation helpers, contiguous storage.
- **Tensor abstraction**: `Tensor` shares layout with `Matrix` but supports up to 4 dimensions for CNN-like ops.
- **Autograd tape**: DAG of `Node`s storing forward values and backprop closures.
- **Utilities**: logging hooks, error macros, PRNG seed utilities, arena allocators for short-lived buffers.

### `nn/`
- **Layers**: dense, activation, normalization, softmax, policy/value heads.
- **Losses**: MSE, cross-entropy, clipped PPO loss components, entropy bonus.
- **Optimizers**: SGD, Adam (with bias correction), RMSProp (optional).
- **Serialization**: snapshot/load weights to binary blobs for checkpoints.
- **Thread safety**: parameter buffers live in contiguous pools; optimizers operate per-parameter to support asynchronous updates.

### `env/`
- **Interface**: `EnvSpec`, `EnvState`, `env_reset()`, `env_step()`, `env_render()`.
- **Observation/action types**: discrete (int), continuous (float vector), mixed.
- **Examples**: GridWorld, CartPole, MountainCar, multi-joint walker, hopper, pendulum.
- **Config-driven**: each environment reads from JSON/YAML descriptors in `experiments/`.

### `physics/`
- **World state**: rigid bodies, joints, constraints, contact manifolds.
- **Solvers**: semi-implicit Euler + Baumgarte stabilization, with option for Runge-Kutta integration.
- **Collision primitives**: circles, capsules, convex polygons for 2D tasks.
- **API**: `phys_world_step(World*, float dt)` consumed by physics-backed environments.

### `algo/`
- **Policy gradient stack**: PPO, A3C.
- **Value-based stack**: DQN (with target network), support for Double/DUELING variants later.
- **Training loop service**: unifies rollout sampling, loss computation, optimizer steps, evaluation hooks.
- **Threading**: A3C uses pthread workers; PPO supports vectorized environments via batched env handles.

### `replay/`
- **Buffers**: ring buffer for experiences, prioritized replay (optional), trajectory storage for PPO/A3C.
- **Sampling**: random uniform, stratified, mini-batch assembly utilities.
- **Persistence**: ability to dump buffer snapshots for debugging or offline RL experiments.

### `multiagent/`
- **Agent registry**: describe N agents per environment, their observation/action spaces, and reward semantics (buffer struct exists, registry planned).
- **Interaction patterns**: synchronous (single-step barrier) and asynchronous (event queues).
- **Communication**: optional message passing channels.
- **Use cases**: predator/prey gridworld, team-based capture-the-flag, competitive pong.

### `render/`
- **ASCII renderer**: deterministic viewport for CI/logs (current placeholder in `render/ascii.c`).
- **SDL2/OpenGL backend**: immediate-mode rendering for inspection, camera controls, video export (future).
- **Recording**: write frames to `.ppm` or pipe to ffmpeg for mp4 generation.

### `cli/`
- **Entry point**: single binary `rl`.
- **Commands**: `train`, `eval`, `play`, `inspect`.
- **Config ingestion**: load experiment profiles from `experiments/`, merge with CLI flags.
- **Logging**: metrics to stdout, JSON logs, optional TensorBoard-compatible event files.

### `experiments/`
- **Configuration schemas**: environment params, algorithm hyperparams, rollout settings.
- **Run directories**: autopopulated with checkpoints, logs, metadata.

### `tests/`
- **Unit tests**: math ops, autograd correctness, replay buffer behavior.
- **Integration tests**: short CartPole training, deterministic rollouts.
- **Property tests**: invariants for physics engine (energy bounds, momentum).

## 3. Data Flow

1. **CLI → Experiment Config**: parse CLI flags, load config file, instantiate environment + algorithm stacks.
2. **Rollout Loop**:
   - Policy network samples actions via `nn` module.
   - `env` (optionally backed by `physics`) advances state and returns observation, reward, done.
   - `replay` stores transition if algorithm requires it.
3. **Learning Step**:
   - `algo` pulls batches from replay or trajectory buffers.
   - Loss nodes built via `nn` + `core` autograd tape.
   - Optimizer updates parameters.
4. **Logging & Rendering**:
   - Stats pushed to logger.
   - Optional render frames recorded via `render`.
5. **Checkpointing**:
   - `nn` serialization dumps weights.
   - Experiment metadata stored under `experiments/<run-id>/`.

## 4. Threading & Concurrency

- **A3C workers**: each worker owns an environment, performs forward/backward locally, then applies gradients to global parameters inside a mutex-protected optimizer call.
- **PPO vectorized envs**: share a dispatcher thread that steps multiple environments in lockstep to build large batches.
- **Physics simulations**: single-threaded per environment for determinism (optional multi-threaded broad-phase planned).
- **Render loop**: runs on main thread when interactive; disabled during headless training.

## 5. Memory Management

- **Arena allocators** for short-lived tensors in forward passes to reduce `malloc` churn.
- **Reference counting** for autograd nodes to release grads once no longer needed.
- **Aligned buffers** for SIMD-friendly math routines.
- **Configurable precision**: default `float`, optional `double` builds.

## 6. Build & Tooling

- **Build system**: CMake (initial) generating static library + CLI binary + tests.
- **Third-party deps**: SDL2 (render), cJSON/tiny-json (configs), stb headers (image dumps). All optional/isolated.
- **Continuous integration**: run formatting, static analysis (clang-tidy), unit/integration tests.

## 7. Extensibility Guidelines

1. Keep new environments encapsulated under `env/<name>/`.
2. Expose new algorithms via `algo/<name>/` with a shared `AlgoVTable`.
3. Update `docs/ROADMAP.md` when architecture-level changes occur.
4. Prefer pure C interfaces; wrap in C++ only in optional tooling if necessary.

## 8. Open Questions

- Deterministic physics vs. speed trade-offs for multi-agent scenarios.
- Plugin API for custom renderers (e.g., web front-ends).
- Shared-memory replay buffers for multi-process training.

Contributions should document decisions here to keep the architecture coherent as the codebase grows.
