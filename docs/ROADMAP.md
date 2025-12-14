# RL Engine Roadmap

This roadmap turns the high-level vision into actionable phases. Each phase should conclude with runnable tests or demos before moving forward. The milestones are designed so a single developer can iterate sequentially while still supporting branching/parallel work if a team joins.

---

## Phase 0 — Tooling & Scaffolding
- [ ] Initialize build system (CMake minimum viable project).
- [ ] Add unity-style build target for quick iteration (`rl_unity.c`).
- [ ] Set up formatter (clang-format), static analyzer config, and CI skeleton.
- [ ] Build placeholder CLI that prints version info.

**Exit criteria**: `cmake --build` produces `rl` binary with `--help`.

---

## Phase 1 — Core Math & Autograd
- [ ] Implement contiguous matrix/tensor structs, allocation, and basic operations (add, sub, scalar mul, matmul).
- [ ] Provide vectorized activation helpers (ReLU, Tanh, Sigmoid, Softmax).
- [ ] Implement minimal autograd tape (Node struct, backward callbacks, gradient accumulation).
- [ ] Write unit tests to verify gradient correctness using finite differences.

**Exit criteria**: Train a tiny 2-layer network on XOR and match analytical gradients.

---

## Phase 2 — Neural Network Stack
- [ ] Layer abstractions (`LayerVTable`), forward/backward implementations for Dense, ReLU, Tanh, LayerNorm, Softmax head.
- [ ] Loss functions (MSE, cross-entropy).
- [ ] Optimizers: SGD + momentum, Adam (with bias correction, epsilon handling).
- [ ] Serialization utilities for saving/loading weights.
- [ ] Benchmark suite to ensure forward/backward performance stays within targets.

**Exit criteria**: MNIST-like toy dataset training reaches accuracy >95% in a few epochs (sanity check).

---

## Phase 3 — Environment Interface & Starter Tasks
- [ ] Define `EnvSpec`, `EnvState`, and API functions (`env_make`, `env_reset`, `env_step`, `env_destroy`).
- [ ] Implement GridWorld (configurable size, obstacles, reward map).
- [ ] Implement CartPole (continuous dynamics, discrete actions).
- [ ] Implement MountainCar (continuous state, discrete actions).
- [ ] Provide deterministic seed controls and snapshotting for env state.

**Exit criteria**: CLI can run `./rl play gridworld --render ascii`.

---

## Phase 4 — Physics Engine
- [ ] Design rigid body representation (position, velocity, mass, inertia).
- [ ] Implement force accumulation, integrators (semi-implicit Euler baseline).
- [ ] Collision detection for basic shapes, contact resolution.
- [ ] Build pendulum + double pendulum environment.
- [ ] Build walker or hopper prototype using joints/constraints.

**Exit criteria**: Physics envs remain stable for >10k steps at fixed timestep.

---

## Phase 5 — Replay Buffers & Data Pipelines
- [ ] Implement uniform replay buffer with ring memory.
- [ ] Add support for prioritized replay (optional weights, importance sampling).
- [ ] Implement trajectory buffers for on-policy algorithms (PPO/A3C).
- [ ] Provide diagnostics (occupancy, sample distribution).

**Exit criteria**: DQN prototype can sample batches without memory leaks; tests cover wrap-around logic.

---

## Phase 6 — Algorithms
1. **DQN**
   - [ ] Policy/value network definitions.
   - [ ] Target network synchronization.
   - [ ] ε-greedy exploration schedule.
   - [ ] Training loop integrated with replay buffer.
   - [ ] Solve CartPole and MountainCar benchmarks.
2. **PPO**
   - [ ] Actor-critic networks, advantage estimation (GAE).
   - [ ] Clipped surrogate loss + entropy bonus.
   - [ ] Mini-batch updates from trajectory buffer.
   - [ ] Solve CartPole, Walker-2D prototypes.
3. **A3C**
   - [ ] pthread-based worker pool.
   - [ ] Shared global network with atomic/mutex-protected updates.
   - [ ] Multi-environment rollout handling.

**Exit criteria**: Each algorithm passes reference score thresholds defined in experiments configs.

---

## Phase 7 — Multi-Agent Framework
- [ ] Extend environment API to support multiple simultaneous agents (vector observations/actions).
- [ ] Define reward aggregation strategies (shared, individual, custom).
- [ ] Implement example environments: predator-prey gridworld, cooperative push box.
- [ ] Add multi-agent training adapters for PPO/A3C.

**Exit criteria**: Demo scenario with two agents learning cooperative behavior.

---

## Phase 8 — Rendering & Visualization
- [ ] ASCII renderer for every environment.
- [ ] SDL2 renderer with camera controls, overlays for stats.
- [ ] Frame capture + video export pipeline.
- [ ] CLI flag `--render` toggles interactive playback.

**Exit criteria**: `./rl train walker --render` streams live visuals without degrading training stability.

---

## Phase 9 — CLI, Experiments, Tooling Polish
- [ ] Command parsing (`train`, `eval`, `play`, `inspect`), consistent flag schema.
- [ ] Config loader (JSON/YAML) + override via CLI.
- [ ] Experiment logging (JSON lines, CSV, TensorBoard optional).
- [ ] Checkpoint management (best model, periodic snapshots).
- [ ] Documentation refresh + tutorials.

**Exit criteria**: Reproducible experiments tracked under `experiments/<run-id>` with metadata + checkpoints.

---

## Phase 10 — Stretch Goals (Optional)
- Curriculum learning frameworks.
- Domain randomization hooks.
- Self-play for competitive tasks.
- Offline RL pipelines.
- Differentiable physics toggles (adjoint methods).
- Evolution strategies / neuroevolution add-ons.
- Policy distillation / knowledge transfer.

---

## Milestone Tracking
Use GitHub Projects or a lightweight Kanban in `docs/roadmap_board.md` (optional) to track progress, linking PRs/issues to specific checklist items above.

---

**Reminder**: Do not advance phases without regression tests and documentation updates. Stability first, features second.
