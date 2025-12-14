#include "tensor.h"

#include <stdlib.h>
#include <string.h>

static size_t rl_tensor_compute_count(size_t dims, const size_t *shape) {
    size_t count = 1;
    for (size_t i = 0; i < dims; ++i) {
        count *= shape[i];
    }
    return count;
}

rl_tensor_t rl_tensor_create(size_t dims, const size_t *shape) {
    rl_tensor_t tensor = {0};
    if (dims == 0 || dims > RL_TENSOR_MAX_DIMS || !shape) {
        return tensor;
    }
    tensor.dims = dims;
    tensor.count = rl_tensor_compute_count(dims, shape);
    for (size_t i = 0; i < dims; ++i) {
        tensor.shape[i] = shape[i];
    }
    tensor.data = (float *)calloc(tensor.count, sizeof(float));
    return tensor;
}

void rl_tensor_free(rl_tensor_t *tensor) {
    if (!tensor || !tensor->data) {
        return;
    }
    free(tensor->data);
    tensor->data = NULL;
    tensor->dims = 0;
    tensor->count = 0;
    memset(tensor->shape, 0, sizeof(tensor->shape));
}

void rl_tensor_fill(rl_tensor_t *tensor, float value) {
    if (!tensor || !tensor->data) {
        return;
    }
    for (size_t i = 0; i < tensor->count; ++i) {
        tensor->data[i] = value;
    }
}

size_t rl_tensor_offset(const rl_tensor_t *tensor, const size_t *indices) {
    if (!tensor || !indices || tensor->dims == 0) {
        return 0;
    }
    size_t stride = 1;
    size_t offset = 0;
    for (size_t dim = tensor->dims; dim-- > 0;) {
        offset += indices[dim] * stride;
        stride *= tensor->shape[dim];
    }
    return offset;
}
