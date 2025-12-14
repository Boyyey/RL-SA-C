#ifndef RL_REPLAY_REPLAY_BUFFER_H
#define RL_REPLAY_REPLAY_BUFFER_H

#include <stddef.h>

typedef struct {
    float *states;
    float *next_states;
    int *actions;
    float *rewards;
    int *dones;
    size_t head;
    size_t size;
    size_t capacity;
    size_t state_dim;
} rl_replay_buffer_t;

rl_replay_buffer_t *rl_replay_buffer_create(size_t capacity, size_t state_dim);
void rl_replay_buffer_destroy(rl_replay_buffer_t *buffer);
void rl_replay_buffer_push(rl_replay_buffer_t *buffer,
                           const float *state,
                           int action,
                           float reward,
                           const float *next_state,
                           int done);
size_t rl_replay_buffer_sample(const rl_replay_buffer_t *buffer,
                               size_t batch_size,
                               float *out_states,
                               int *out_actions,
                               float *out_rewards,
                               float *out_next_states,
                               int *out_dones);

#endif /* RL_REPLAY_REPLAY_BUFFER_H */
