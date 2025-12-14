#ifndef RL_CORE_TENSOR_H
#define RL_CORE_TENSOR_H

#include <stddef.h>

#define RL_TENSOR_MAX_DIMS 4

typedef struct {
    size_t dims;
    size_t shape[RL_TENSOR_MAX_DIMS];
    size_t count;
    float *data;
} rl_tensor_t;

rl_tensor_t rl_tensor_create(size_t dims, const size_t *shape);
void rl_tensor_free(rl_tensor_t *tensor);
void rl_tensor_fill(rl_tensor_t *tensor, float value);
size_t rl_tensor_offset(const rl_tensor_t *tensor, const size_t *indices);

#endif /* RL_CORE_TENSOR_H */
