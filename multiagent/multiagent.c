#include "multiagent.h"

#include <stdlib.h>
#include <string.h>

rl_multiagent_buffer_t *rl_multiagent_buffer_create(size_t agent_count, size_t obs_dim, size_t action_dim) {
    rl_multiagent_buffer_t *buffer = (rl_multiagent_buffer_t *)calloc(1, sizeof(*buffer));
    if (!buffer) {
        return NULL;
    }
    buffer->agent_count = agent_count;
    buffer->obs_dim = obs_dim;
    buffer->action_dim = action_dim;
    const size_t obs_total = agent_count * obs_dim;
    const size_t action_total = agent_count * action_dim;
    buffer->observations = (float *)calloc(obs_total, sizeof(float));
    buffer->actions = (float *)calloc(action_total, sizeof(float));
    buffer->rewards = (float *)calloc(agent_count, sizeof(float));
    if (!buffer->observations || !buffer->actions || !buffer->rewards) {
        rl_multiagent_buffer_destroy(buffer);
        return NULL;
    }
    return buffer;
}

void rl_multiagent_buffer_destroy(rl_multiagent_buffer_t *buffer) {
    if (!buffer) {
        return;
    }
    free(buffer->observations);
    free(buffer->actions);
    free(buffer->rewards);
    free(buffer);
}

void rl_multiagent_buffer_clear(rl_multiagent_buffer_t *buffer) {
    if (!buffer) {
        return;
    }
    const size_t obs_total = buffer->agent_count * buffer->obs_dim;
    const size_t action_total = buffer->agent_count * buffer->action_dim;
    memset(buffer->observations, 0, sizeof(float) * obs_total);
    memset(buffer->actions, 0, sizeof(float) * action_total);
    memset(buffer->rewards, 0, sizeof(float) * buffer->agent_count);
}
