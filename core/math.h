#ifndef RL_CORE_MATH_H
#define RL_CORE_MATH_H

#include <stddef.h>

typedef struct {
    size_t rows;
    size_t cols;
    float *data;
} rl_matrix_t;

rl_matrix_t rl_matrix_create(size_t rows, size_t cols);
void rl_matrix_free(rl_matrix_t *mat);
void rl_matrix_fill(rl_matrix_t *mat, float value);
void rl_matrix_add(const rl_matrix_t *a, const rl_matrix_t *b, rl_matrix_t *out);
void rl_matrix_matmul(const rl_matrix_t *a, const rl_matrix_t *b, rl_matrix_t *out);

float rl_vector_dot(const float *a, const float *b, size_t n);
void rl_vector_relu(float *data, size_t n);
void rl_vector_softmax(float *data, size_t n);

#endif /* RL_CORE_MATH_H */
