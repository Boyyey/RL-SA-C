# RL Sandbox & Engine (`rl_engine`)

A from-scratch reinforcement learning sandbox and simulation stack written entirely in C. The project aims to deliver a compact yet powerful alternative to the combined capabilities of OpenAI Gym (environment API) and MuJoCo (physics simulator), complete with modern RL algorithms (DQN, PPO, A3C), neural network/autograd primitives, replay buffers, multi-agent coordination, and tooling for training, evaluation, and visualization. The current scaffold already includes a CMake build, a CLI that can launch GridWorld or Pendulum runs (from CLI flags or JSON configs), matrix/tensor helpers, dense/ReLU layer stubs, and optimizer scaffolding.

## Vision

Build a single binary that can:

```bash
./rl train cartpole   --algo PPO
./rl train gridworld  --algo DQN
./rl train walker     --algo PPO --render
./rl eval  hopper     --algo A3C --model checkpoints/hopper.bin
```

Key traits:

- **Pure C** implementation for maximum control, performance, and portability.
- **Modular design** — swap environments, physics backends, or algorithms without rewiring the stack.
- **Deterministic & reproducible** training runs.
- **Extensible** via configuration files, CLI options, and clean interfaces.

## Project Layout

| Path          | Purpose |
|---------------|---------|
| `core/`       | Math primitives, tensor structs, autograd tape, utility routines. |
| `nn/`         | Layer implementations (Dense, ReLU, Tanh, LayerNorm, etc.) and optimizers (SGD, Adam). |
| `env/`        | Gym-like environments (GridWorld, CartPole, MountainCar, physics-backed tasks). |
| `physics/`    | Lightweight rigid-body dynamics, integrators, collision handling. |
| `algo/`       | Reinforcement learning algorithms (DQN + replay, PPO, A3C). |
| `replay/`     | Replay buffers, prioritized sampling, trajectory storage. |
| `multiagent/` | Multi-agent coordination, reward sharing, action routing. |
| `render/`     | ASCII and SDL/OpenGL visualization backends. |
| `cli/`        | Entry points, configuration parsing, experiment launcher. |
| `experiments/`| YAML/JSON configs, reproducible run scripts, logging outputs. |
| `tests/`      | Unit and integration tests (math, NN, envs, RL algorithms). |
| `docs/`       | Architecture notes, roadmap, design discussions. |

See `docs/ARCHITECTURE.md` and `docs/ROADMAP.md` for additional depth.

## Current Progress

- ✅ **Core math** (vectors/matrices, matmul, activations) and **tensor** helpers.
- ✅ **NN scaffolding**: dense + ReLU layers, SGD optimizer stub ready to integrate with future autograd.
- ✅ **GridWorld environment** with configurable size and max steps.
- ✅ **Pendulum environment** running inside the physics world (`physics/world.*`) to prove dynamics integration.
- ✅ **Replay buffer** module with push/sample APIs for off-policy algorithms (+ unit test).
- ✅ **Multi-agent buffer** abstraction for rolling out multiple actors in the same environment.
- ✅ **ASCII renderer** that visualizes GridWorld progress inline (via `--render`).
- ✅ **CLI** that selects environments via `./rl train <env> --algo <name>` and wires env ↔ algo.
- ✅ **Experiments folder** with JSON configs (e.g., `experiments/gridworld_dqn.json`) to capture reproducible runs.
- ⏳ Rich physics envs, prioritized replay, advanced algorithms, and full visualization layers follow next.

## Foundational Components

1. **Math & Tensor Core**
   - Vector/matrix operations, BLAS-lite routines.
   - Minimal autograd tape for neural networks.
2. **Neural Network Engine**
   - Layers: Dense, activation funcs, LayerNorm, Softmax.
   - Losses: MSE, cross-entropy.
   - Optimizers: SGD, Adam.
3. **Environment API**
   - Unified interface for reset/step/reward/done/observation.
   - Support for discrete and continuous action spaces.
4. **Physics Engine**
   - 2D rigid body simulation, joints, constraints, integrators.
   - Serves walker/hopper/pendulum environments.
5. **RL Algorithms**
   - DQN with target networks + replay.
   - PPO with actor-critic, GAE, clipping.
   - A3C with pthread-based async workers.
6. **Ecosystem**
   - CLI runner, experiment configs, logging/checkpointing, rendering.

## Development Roadmap

The project is staged into phases from math foundations to advanced RL. Each phase has concrete deliverables and test plans. Read the full roadmap in [`docs/ROADMAP.md`](docs/ROADMAP.md).

## Getting Started

1. **Toolchain**
   - C17-compatible compiler (clang or GCC recommended).
   - CMake (>=3.20) or Meson/Ninja — final build system TBD, but CMake scaffolding will be provided first.
   - SDL2 (optional, for graphical renderer).

2. **Clone & bootstrap**
   ```bash
   git clone https://github.com/bpyyey/RL-SA-C.git
   cd rl_engine
   # On Windows MinGW: cmake -S . -B build -G "MinGW Makefiles"
   cmake -S . -B build
   cmake --build build
   ```

3. **Launch experiments**
   ```bash
   ./build/rl train gridworld --algo DQN --render
   ./build/rl train pendulum  --algo PPO
   ./build/rl train --config experiments/gridworld_dqn.json --render
   ```
   - `--render` toggles ASCII playback for GridWorld (agent/goal positions). Pendulum demonstrates physics integration (torque actions, cost reward).
   - `--config` loads JSON profiles from `experiments/` to set env/algo/run parameters (env name can be omitted when provided via config).

4. **Run tests**
   ```bash
   ./build/rl_tests
   ```
   Covers replay buffer push/sample, GridWorld reset invariants, and pendulum length preservation. Extend with more suites as modules evolve.

Tooling scripts and CI instructions will land once the initial modules compile.

## Testing Strategy

- Unit tests for math ops, tensor gradients, replay buffers, and environment transitions.
- Golden-file tests for deterministic policy rollouts.
- Stress tests for multi-agent synchronization and physics stability.

## 📚 Documentation

- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md): Layered architecture, data flows, threading model.
- [`docs/ROADMAP.md`](docs/ROADMAP.md): Step-by-step build order inspired by classic RL curricula.
- [`experiments/`](experiments/): JSON configs describing env/algo/run parameters (loadable via `./rl train --config experiments/*.json`).
- Additional deep dives (physics, RL algorithms, rendering) will be added as modules solidify.

## 🤝 Contributing

1. Fork & branch (`feature/<component-name>`).
2. Ensure linters/tests pass.
3. Document decisions in `docs/` and update relevant READMEs.

## 📄 License

Released under the MIT License, copyright © 2025 AmirHosseinRasti.

---

*“Build the tools you wish you had.”* — This project is an invitation to craft a serious RL playground from the metal up.
