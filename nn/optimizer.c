#include "optimizer.h"

#include <stdlib.h>

struct rl_optimizer {
    rl_optimizer_config_t config;
};

rl_optimizer_t *rl_optimizer_create(const rl_optimizer_config_t *config) {
    rl_optimizer_t *opt = (rl_optimizer_t *)calloc(1, sizeof(*opt));
    if (!opt) {
        return NULL;
    }
    if (config) {
        opt->config = *config;
    } else {
        opt->config.type = RL_OPTIMIZER_SGD;
        opt->config.learning_rate = 1e-3f;
    }
    return opt;
}

void rl_optimizer_destroy(rl_optimizer_t *opt) {
    if (!opt) {
        return;
    }
    free(opt);
}

void rl_optimizer_step(rl_optimizer_t *opt, rl_matrix_t *weights, rl_matrix_t *grads) {
    if (!opt || !weights || !grads || !weights->data || !grads->data) {
        return;
    }
    const float lr = opt->config.learning_rate;
    const size_t count = weights->rows * weights->cols;
    for (size_t i = 0; i < count; ++i) {
        weights->data[i] -= lr * grads->data[i];
    }
}
