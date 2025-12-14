#ifndef RL_NN_OPTIMIZER_H
#define RL_NN_OPTIMIZER_H

#include "core/math.h"

typedef enum {
    RL_OPTIMIZER_SGD = 0
} rl_optimizer_type_t;

typedef struct {
    rl_optimizer_type_t type;
    float learning_rate;
} rl_optimizer_config_t;

typedef struct rl_optimizer rl_optimizer_t;

rl_optimizer_t *rl_optimizer_create(const rl_optimizer_config_t *config);
void rl_optimizer_destroy(rl_optimizer_t *opt);
void rl_optimizer_step(rl_optimizer_t *opt, rl_matrix_t *weights, rl_matrix_t *grads);

#endif /* RL_NN_OPTIMIZER_H */
