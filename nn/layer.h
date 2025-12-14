#ifndef RL_NN_LAYER_H
#define RL_NN_LAYER_H

#include <stddef.h>

#include "core/math.h"

typedef enum {
    RL_LAYER_DENSE = 0,
    RL_LAYER_RELU
} rl_layer_type_t;

typedef struct rl_layer rl_layer_t;

rl_layer_t *rl_layer_dense_create(size_t input_dim, size_t output_dim);
rl_layer_t *rl_layer_relu_create(size_t dim);
void rl_layer_destroy(rl_layer_t *layer);

void rl_layer_forward(const rl_layer_t *layer, const float *input, float *output);

#endif /* RL_NN_LAYER_H */
