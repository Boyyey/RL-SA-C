#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "algo/algo.h"
#include "env/env.h"
#include "render/ascii.h"
#include "config_loader.h"

static void print_usage(const char *exe) {
    fprintf(stderr,
            "Usage:\n"
            "  %s train [<env>] [--algo <DQN|PPO|A3C>] [--config experiments/*.json] [--render]\n"
            "  %s help\n",
            exe, exe);
}

static rl_algo_type_t parse_algo(const char *name) {
    if (!name) {
        return RL_ALGO_NONE;
    }
    if (strcmp(name, "DQN") == 0) {
        return RL_ALGO_DQN;
    }
    if (strcmp(name, "PPO") == 0) {
        return RL_ALGO_PPO;
    }
    if (strcmp(name, "A3C") == 0) {
        return RL_ALGO_A3C;
    }
    return RL_ALGO_NONE;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        print_usage(argv[0]);
        return EXIT_FAILURE;
    }

    if (strcmp(argv[1], "help") == 0) {
        print_usage(argv[0]);
        return EXIT_SUCCESS;
    }

    if (strcmp(argv[1], "train") != 0) {
        print_usage(argv[0]);
        return EXIT_FAILURE;
    }

    const char *env_name = NULL;
    const char *algo_name = NULL;
    const char *config_path = NULL;
    int render_enabled = 0;
    for (int i = 2; i < argc; ++i) {
        if (strcmp(argv[i], "--algo") == 0 && i + 1 < argc) {
            algo_name = argv[i + 1];
            ++i;
        } else if (strcmp(argv[i], "--config") == 0 && i + 1 < argc) {
            config_path = argv[i + 1];
            ++i;
        } else if (strcmp(argv[i], "--render") == 0) {
            render_enabled = 1;
        } else if (!env_name) {
            env_name = argv[i];
        }
    }

    rl_experiment_config_t exp_cfg = {0};
    if (config_path) {
        if (!rl_experiment_config_load(config_path, &exp_cfg)) {
            fprintf(stderr, "Failed to load config: %s\n", config_path);
            return EXIT_FAILURE;
        }
    }
    if (!env_name && exp_cfg.has_env) {
        env_name = exp_cfg.env_name;
    }
    if (!algo_name && exp_cfg.has_algo) {
        switch (exp_cfg.algo_cfg.type) {
            case RL_ALGO_DQN:
                algo_name = "DQN";
                break;
            case RL_ALGO_PPO:
                algo_name = "PPO";
                break;
            case RL_ALGO_A3C:
                algo_name = "A3C";
                break;
            default:
                break;
        }
    }
    if (!env_name || !algo_name) {
        print_usage(argv[0]);
        return EXIT_FAILURE;
    }

    rl_algo_type_t algo_type = parse_algo(algo_name);
    if (algo_type == RL_ALGO_NONE) {
        fprintf(stderr, "Unknown algorithm: %s\n", algo_name);
        return EXIT_FAILURE;
    }

    rl_gridworld_config_t grid_cfg = {
        .width = 5,
        .height = 5,
        .max_steps = 50,
    };
    rl_pendulum_config_t pendulum_cfg = {
        .length = 1.0f,
        .gravity = -9.8f,
        .time_step = 0.02f,
        .torque_scale = 2.0f,
        .damping = 0.01f,
        .max_steps = 200,
    };
    if (exp_cfg.has_grid_cfg) {
        if (exp_cfg.grid_cfg.width > 0) grid_cfg.width = exp_cfg.grid_cfg.width;
        if (exp_cfg.grid_cfg.height > 0) grid_cfg.height = exp_cfg.grid_cfg.height;
        if (exp_cfg.grid_cfg.max_steps > 0) grid_cfg.max_steps = exp_cfg.grid_cfg.max_steps;
    }
    if (exp_cfg.has_pendulum_cfg) {
        if (exp_cfg.pendulum_cfg.length > 0.0f) pendulum_cfg.length = exp_cfg.pendulum_cfg.length;
        if (exp_cfg.pendulum_cfg.gravity != 0.0f) pendulum_cfg.gravity = exp_cfg.pendulum_cfg.gravity;
        if (exp_cfg.pendulum_cfg.time_step > 0.0f) pendulum_cfg.time_step = exp_cfg.pendulum_cfg.time_step;
        if (exp_cfg.pendulum_cfg.torque_scale != 0.0f)
            pendulum_cfg.torque_scale = exp_cfg.pendulum_cfg.torque_scale;
        if (exp_cfg.pendulum_cfg.damping >= 0.0f) pendulum_cfg.damping = exp_cfg.pendulum_cfg.damping;
        if (exp_cfg.pendulum_cfg.max_steps > 0) pendulum_cfg.max_steps = exp_cfg.pendulum_cfg.max_steps;
    }
    rl_env_t *env = NULL;
    if (strcmp(env_name, "gridworld") == 0) {
        env = rl_env_create_gridworld(&grid_cfg);
    } else if (strcmp(env_name, "pendulum") == 0) {
        env = rl_env_create_pendulum(&pendulum_cfg);
    } else {
        fprintf(stderr, "Unknown environment: %s\n", env_name);
        return EXIT_FAILURE;
    }
    if (!env) {
        fprintf(stderr, "Failed to create environment\n");
        return EXIT_FAILURE;
    }

    rl_algo_config_t config = {
        .type = algo_type,
        .learning_rate = (exp_cfg.has_algo && exp_cfg.algo_cfg.learning_rate > 0.0f)
                             ? exp_cfg.algo_cfg.learning_rate
                             : 1e-3f,
        .seed = exp_cfg.has_algo ? exp_cfg.algo_cfg.seed : 0,
    };
    rl_algo_t *algo = rl_algo_create(&config);
    if (!algo) {
        fprintf(stderr, "Failed to create algorithm\n");
        rl_env_destroy(env);
        return EXIT_FAILURE;
    }

    rl_env_spec_t spec = rl_env_spec(env);
    float *state = (float *)calloc((size_t)spec.obs_dim, sizeof(float));
    float *next_state = (float *)calloc((size_t)spec.obs_dim, sizeof(float));
    if (!state || !next_state) {
        fprintf(stderr, "Failed to allocate observation buffers\n");
        free(state);
        free(next_state);
        rl_algo_destroy(algo);
        rl_env_destroy(env);
        return EXIT_FAILURE;
    }
    rl_env_reset(env, state);

    rl_ascii_renderer_t *renderer = NULL;
    if (render_enabled && rl_env_kind(env) == RL_ENV_KIND_GRIDWORLD) {
        rl_gridworld_view_t view = {0};
        if (rl_env_gridworld_view(env, &view)) {
            renderer = rl_ascii_renderer_create(view.width, view.height);
        }
    }

    int max_steps =
        (rl_env_kind(env) == RL_ENV_KIND_GRIDWORLD) ? grid_cfg.max_steps : pendulum_cfg.max_steps;
    if (exp_cfg.has_run_steps && exp_cfg.run_steps > 0) {
        max_steps = exp_cfg.run_steps;
    }
    int step = 0;
    int done = 0;
    while (!done && step < max_steps) {
        const int action = spec.action_dim > 0 ? (step % spec.action_dim) : 0;
        rl_env_step_result_t result = rl_env_step(env, action, next_state);
        rl_algo_train_step(algo, env, state, action, &result, next_state);
        if (renderer) {
            rl_ascii_renderer_draw_gridworld(renderer, env);
        }
        memcpy(state, next_state, sizeof(float) * spec.obs_dim);
        done = result.done;
        ++step;
    }

    rl_ascii_renderer_destroy(renderer);
    free(state);
    free(next_state);

    rl_algo_destroy(algo);
    rl_env_destroy(env);

    printf("Training session completed (env=%s, algo=%s, steps=%d)\n", env_name, algo_name, step);
    return EXIT_SUCCESS;
}
