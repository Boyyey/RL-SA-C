#include "algo.h"

#include <stdio.h>
#include <stdlib.h>

#include "replay/replay_buffer.h"

struct rl_algo {
    rl_algo_config_t config;
    rl_replay_buffer_t *replay;
    size_t state_dim;
    size_t batch_size;
    size_t warmup;
};

rl_algo_t *rl_algo_create(const rl_algo_config_t *config) {
    rl_algo_t *algo = (rl_algo_t *)calloc(1, sizeof(*algo));
    if (!algo) {
        return NULL;
    }
    if (config) {
        algo->config = *config;
    } else {
        algo->config.type = RL_ALGO_NONE;
        algo->config.learning_rate = 0.0f;
        algo->config.seed = 0;
    }
    algo->batch_size = 16;
    algo->warmup = 32;
    return algo;
}

void rl_algo_destroy(rl_algo_t *algo) {
    if (!algo) {
        return;
    }
    rl_replay_buffer_destroy(algo->replay);
    free(algo);
}

static void rl_algo_train_dqn(rl_algo_t *algo,
                              const rl_env_t *env,
                              const float *state,
                              int action,
                              const rl_env_step_result_t *transition,
                              const float *next_state) {
    const rl_env_spec_t spec = rl_env_spec(env);
    if (algo->state_dim == 0) {
        algo->state_dim = (size_t)spec.obs_dim;
    }
    if (!algo->replay) {
        algo->replay = rl_replay_buffer_create(2048, algo->state_dim);
        if (!algo->replay) {
            fprintf(stderr, "[algo][DQN] Failed to allocate replay buffer\n");
            return;
        }
    }
    rl_replay_buffer_push(algo->replay,
                          state,
                          action,
                          transition->reward,
                          next_state,
                          transition->done);
    if (algo->replay->size < algo->warmup) {
        return;
    }
    const size_t batch = algo->batch_size;
    float *states = (float *)malloc(sizeof(float) * batch * algo->state_dim);
    float *next_states = (float *)malloc(sizeof(float) * batch * algo->state_dim);
    float *rewards = (float *)malloc(sizeof(float) * batch);
    int *actions = (int *)malloc(sizeof(int) * batch);
    int *dones = (int *)malloc(sizeof(int) * batch);
    if (!states || !next_states || !rewards || !actions || !dones) {
        fprintf(stderr, "[algo][DQN] Failed to allocate sample buffers\n");
        free(states);
        free(next_states);
        free(rewards);
        free(actions);
        free(dones);
        return;
    }
    const size_t sampled =
        rl_replay_buffer_sample(algo->replay, batch, states, actions, rewards, next_states, dones);
    if (sampled > 0) {
        printf("[algo][DQN] sampled %zu transitions (buffer size=%zu)\n",
               sampled,
               algo->replay->size);
    }
    free(states);
    free(next_states);
    free(rewards);
    free(actions);
    free(dones);
}

void rl_algo_train_step(rl_algo_t *algo,
                        const rl_env_t *env,
                        const float *state,
                        int action,
                        const rl_env_step_result_t *transition,
                        const float *next_state) {
    if (!algo || !env || !state || !next_state || !transition) {
        return;
    }
    switch (algo->config.type) {
        case RL_ALGO_DQN:
            rl_algo_train_dqn(algo, env, state, action, transition, next_state);
            break;
        default: {
            rl_env_spec_t spec = rl_env_spec(env);
            printf("[algo] training step (algo=%d, obs_dim=%d, action_dim=%d)\n",
                   algo->config.type,
                   spec.obs_dim,
                   spec.action_dim);
        } break;
    }
}
