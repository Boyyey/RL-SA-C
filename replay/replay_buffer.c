#include "replay_buffer.h"

#include <stdlib.h>
#include <string.h>

rl_replay_buffer_t *rl_replay_buffer_create(size_t capacity, size_t state_dim) {
    rl_replay_buffer_t *buffer = (rl_replay_buffer_t *)calloc(1, sizeof(*buffer));
    if (!buffer) {
        return NULL;
    }
    buffer->capacity = capacity;
    buffer->state_dim = state_dim;
    buffer->states = (float *)calloc(capacity * state_dim, sizeof(float));
    buffer->next_states = (float *)calloc(capacity * state_dim, sizeof(float));
    buffer->actions = (int *)calloc(capacity, sizeof(int));
    buffer->rewards = (float *)calloc(capacity, sizeof(float));
    buffer->dones = (int *)calloc(capacity, sizeof(int));
    if (!buffer->states || !buffer->next_states || !buffer->actions ||
        !buffer->rewards || !buffer->dones) {
        rl_replay_buffer_destroy(buffer);
        return NULL;
    }
    return buffer;
}

void rl_replay_buffer_destroy(rl_replay_buffer_t *buffer) {
    if (!buffer) {
        return;
    }
    free(buffer->states);
    free(buffer->next_states);
    free(buffer->actions);
    free(buffer->rewards);
    free(buffer->dones);
    free(buffer);
}

void rl_replay_buffer_push(rl_replay_buffer_t *buffer,
                           const float *state,
                           int action,
                           float reward,
                           const float *next_state,
                           int done) {
    if (!buffer || !state || !next_state || buffer->capacity == 0) {
        return;
    }
    const size_t idx = buffer->head;
    memcpy(&buffer->states[idx * buffer->state_dim], state, sizeof(float) * buffer->state_dim);
    memcpy(&buffer->next_states[idx * buffer->state_dim], next_state, sizeof(float) * buffer->state_dim);
    buffer->actions[idx] = action;
    buffer->rewards[idx] = reward;
    buffer->dones[idx] = done;
    buffer->head = (buffer->head + 1) % buffer->capacity;
    if (buffer->size < buffer->capacity) {
        buffer->size++;
    }
}

size_t rl_replay_buffer_sample(const rl_replay_buffer_t *buffer,
                               size_t batch_size,
                               float *out_states,
                               int *out_actions,
                               float *out_rewards,
                               float *out_next_states,
                               int *out_dones) {
    if (!buffer || buffer->size == 0 || batch_size == 0) {
        return 0;
    }
    if (!out_states || !out_actions || !out_rewards || !out_next_states || !out_dones) {
        return 0;
    }
    if (batch_size > buffer->size) {
        batch_size = buffer->size;
    }
    for (size_t i = 0; i < batch_size; ++i) {
        const size_t idx = (buffer->head + buffer->capacity - 1 - i) % buffer->capacity;
        memcpy(&out_states[i * buffer->state_dim],
               &buffer->states[idx * buffer->state_dim],
               sizeof(float) * buffer->state_dim);
        memcpy(&out_next_states[i * buffer->state_dim],
               &buffer->next_states[idx * buffer->state_dim],
               sizeof(float) * buffer->state_dim);
        out_actions[i] = buffer->actions[idx];
        out_rewards[i] = buffer->rewards[idx];
        out_dones[i] = buffer->dones[idx];
    }
    return batch_size;
}
