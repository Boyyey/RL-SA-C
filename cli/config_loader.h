#ifndef RL_CLI_CONFIG_LOADER_H
#define RL_CLI_CONFIG_LOADER_H

#include "algo/algo.h"
#include "env/env.h"

typedef struct {
    int has_env;
    char env_name[32];
    int has_grid_cfg;
    rl_gridworld_config_t grid_cfg;
    int has_pendulum_cfg;
    rl_pendulum_config_t pendulum_cfg;
    int has_algo;
    rl_algo_config_t algo_cfg;
    int has_run_steps;
    int run_steps;
} rl_experiment_config_t;

int rl_experiment_config_load(const char *path, rl_experiment_config_t *out_cfg);

#endif /* RL_CLI_CONFIG_LOADER_H */
