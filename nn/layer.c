#include "layer.h"

#include <stdlib.h>
#include <string.h>

#include "core/math.h"

struct rl_layer {
    rl_layer_type_t type;
    size_t input_dim;
    size_t output_dim;
    rl_matrix_t weights;
    rl_matrix_t bias;
};

static rl_layer_t *rl_layer_alloc(rl_layer_type_t type, size_t input_dim, size_t output_dim) {
    rl_layer_t *layer = (rl_layer_t *)calloc(1, sizeof(*layer));
    if (!layer) {
        return NULL;
    }
    layer->type = type;
    layer->input_dim = input_dim;
    layer->output_dim = output_dim;
    return layer;
}

rl_layer_t *rl_layer_dense_create(size_t input_dim, size_t output_dim) {
    rl_layer_t *layer = rl_layer_alloc(RL_LAYER_DENSE, input_dim, output_dim);
    if (!layer) {
        return NULL;
    }
    layer->weights = rl_matrix_create(output_dim, input_dim);
    layer->bias = rl_matrix_create(output_dim, 1);
    if (!layer->weights.data || !layer->bias.data) {
        rl_layer_destroy(layer);
        return NULL;
    }
    for (size_t i = 0; i < layer->weights.rows * layer->weights.cols; ++i) {
        layer->weights.data[i] = 0.01f;
    }
    return layer;
}

rl_layer_t *rl_layer_relu_create(size_t dim) {
    rl_layer_t *layer = rl_layer_alloc(RL_LAYER_RELU, dim, dim);
    if (!layer) {
        return NULL;
    }
    return layer;
}

void rl_layer_destroy(rl_layer_t *layer) {
    if (!layer) {
        return;
    }
    rl_matrix_free(&layer->weights);
    rl_matrix_free(&layer->bias);
    free(layer);
}

void rl_layer_forward(const rl_layer_t *layer, const float *input, float *output) {
    if (!layer || !input || !output) {
        return;
    }
    if (layer->type == RL_LAYER_DENSE) {
        rl_matrix_t in = {.rows = layer->input_dim, .cols = 1, .data = (float *)input};
        rl_matrix_t out = {.rows = layer->output_dim, .cols = 1, .data = output};
        rl_matrix_matmul(&layer->weights, &in, &out);
        for (size_t i = 0; i < layer->output_dim; ++i) {
            out.data[i] += layer->bias.data[i];
        }
    } else if (layer->type == RL_LAYER_RELU) {
        memcpy(output, input, sizeof(float) * layer->input_dim);
        rl_vector_relu(output, layer->output_dim);
    }
}
