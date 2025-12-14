#ifndef RL_ALGO_ALGO_H
#define RL_ALGO_ALGO_H

#include "env/env.h"

typedef enum {
    RL_ALGO_NONE = 0,
    RL_ALGO_DQN,
    RL_ALGO_PPO,
    RL_ALGO_A3C
} rl_algo_type_t;

typedef struct {
    rl_algo_type_t type;
    float learning_rate;
    int seed;
} rl_algo_config_t;

typedef struct rl_algo rl_algo_t;

rl_algo_t *rl_algo_create(const rl_algo_config_t *config);
void rl_algo_destroy(rl_algo_t *algo);
void rl_algo_train_step(rl_algo_t *algo,
                        const rl_env_t *env,
                        const float *state,
                        int action,
                        const rl_env_step_result_t *transition,
                        const float *next_state);

#endif /* RL_ALGO_ALGO_H */
