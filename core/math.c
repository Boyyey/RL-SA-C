#include "math.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

rl_matrix_t rl_matrix_create(size_t rows, size_t cols) {
    rl_matrix_t mat = {0};
    mat.rows = rows;
    mat.cols = cols;
    mat.data = (float *)calloc(rows * cols, sizeof(float));
    return mat;
}

void rl_matrix_free(rl_matrix_t *mat) {
    if (!mat || !mat->data) {
        return;
    }
    free(mat->data);
    mat->data = NULL;
    mat->rows = 0;
    mat->cols = 0;
}

void rl_matrix_fill(rl_matrix_t *mat, float value) {
    if (!mat || !mat->data) {
        return;
    }
    for (size_t i = 0; i < mat->rows * mat->cols; ++i) {
        mat->data[i] = value;
    }
}

void rl_matrix_add(const rl_matrix_t *a, const rl_matrix_t *b, rl_matrix_t *out) {
    if (!a || !b || !out || !a->data || !b->data || !out->data) {
        return;
    }
    if (a->rows != b->rows || a->cols != b->cols ||
        out->rows != a->rows || out->cols != a->cols) {
        return;
    }
    const size_t count = a->rows * a->cols;
    for (size_t i = 0; i < count; ++i) {
        out->data[i] = a->data[i] + b->data[i];
    }
}

void rl_matrix_matmul(const rl_matrix_t *a, const rl_matrix_t *b, rl_matrix_t *out) {
    if (!a || !b || !out || !a->data || !b->data || !out->data) {
        return;
    }
    if (a->cols != b->rows || a->rows != out->rows || b->cols != out->cols) {
        return;
    }
    const size_t m = a->rows;
    const size_t n = a->cols;
    const size_t p = b->cols;
    memset(out->data, 0, sizeof(float) * m * p);
    for (size_t i = 0; i < m; ++i) {
        for (size_t k = 0; k < n; ++k) {
            const float a_val = a->data[i * n + k];
            for (size_t j = 0; j < p; ++j) {
                out->data[i * p + j] += a_val * b->data[k * p + j];
            }
        }
    }
}

float rl_vector_dot(const float *a, const float *b, size_t n) {
    if (!a || !b) {
        return 0.0f;
    }
    float sum = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

void rl_vector_relu(float *data, size_t n) {
    if (!data) {
        return;
    }
    for (size_t i = 0; i < n; ++i) {
        if (data[i] < 0.0f) {
            data[i] = 0.0f;
        }
    }
}

void rl_vector_softmax(float *data, size_t n) {
    if (!data || n == 0) {
        return;
    }
    float max_val = data[0];
    for (size_t i = 1; i < n; ++i) {
        if (data[i] > max_val) {
            max_val = data[i];
        }
    }
    float sum = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        data[i] = expf(data[i] - max_val);
        sum += data[i];
    }
    if (sum == 0.0f) {
        return;
    }
    const float inv_sum = 1.0f / sum;
    for (size_t i = 0; i < n; ++i) {
        data[i] *= inv_sum;
    }
}
