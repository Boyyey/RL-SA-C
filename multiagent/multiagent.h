#ifndef RL_MULTIAGENT_MULTIAGENT_H
#define RL_MULTIAGENT_MULTIAGENT_H

#include <stddef.h>

typedef struct {
    size_t agent_count;
    size_t obs_dim;
    size_t action_dim;
} rl_multiagent_spec_t;

typedef struct {
    size_t agent_count;
    size_t obs_dim;
    size_t action_dim;
    float *observations;
    float *actions;
    float *rewards;
} rl_multiagent_buffer_t;

rl_multiagent_buffer_t *rl_multiagent_buffer_create(size_t agent_count, size_t obs_dim, size_t action_dim);
void rl_multiagent_buffer_destroy(rl_multiagent_buffer_t *buffer);
void rl_multiagent_buffer_clear(rl_multiagent_buffer_t *buffer);

#endif /* RL_MULTIAGENT_MULTIAGENT_H */
