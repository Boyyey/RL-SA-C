#include "config_loader.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    const char *ptr;
    size_t len;
} rl_json_section_t;

static const char *rl_strnstr(const char *haystack, size_t haystack_len, const char *needle) {
    const size_t needle_len = strlen(needle);
    if (needle_len == 0 || haystack_len < needle_len) {
        return NULL;
    }
    for (size_t i = 0; i <= haystack_len - needle_len; ++i) {
        if (strncmp(haystack + i, needle, needle_len) == 0) {
            return haystack + i;
        }
    }
    return NULL;
}

static int rl_extract_section(const char *json, const char *section_name, rl_json_section_t *out_sec) {
    const char *section = strstr(json, section_name);
    if (!section) {
        return 0;
    }
    const char *brace = strchr(section, '{');
    if (!brace) {
        return 0;
    }
    int depth = 0;
    const char *cur = brace;
    while (*cur) {
        if (*cur == '{') {
            depth += 1;
        } else if (*cur == '}') {
            depth -= 1;
            if (depth == 0) {
                out_sec->ptr = brace;
                out_sec->len = (size_t)(cur - brace + 1);
                return 1;
            }
        }
        ++cur;
    }
    return 0;
}

static const char *rl_find_key(const rl_json_section_t *section, const char *key) {
    return rl_strnstr(section->ptr, section->len, key);
}

static const char *rl_find_value_start(const rl_json_section_t *section, const char *key) {
    const char *key_pos = rl_find_key(section, key);
    if (!key_pos) {
        return NULL;
    }
    const char *colon = memchr(key_pos, ':', (section->ptr + section->len) - key_pos);
    if (!colon) {
        return NULL;
    }
    const char *value = colon + 1;
    const char *limit = section->ptr + section->len;
    while (value < limit && isspace((unsigned char)*value)) {
        ++value;
    }
    return (value < limit) ? value : NULL;
}

static int rl_extract_string(const rl_json_section_t *section, const char *key, char *out, size_t out_len) {
    const char *value = rl_find_value_start(section, key);
    if (!value || *value != '"') {
        return 0;
    }
    value += 1;
    const char *limit = section->ptr + section->len;
    const char *end = value;
    while (end < limit && *end != '"') {
        ++end;
    }
    if (end >= limit || end == value) {
        return 0;
    }
    size_t copy_len = (size_t)(end - value);
    if (copy_len >= out_len) {
        copy_len = out_len - 1;
    }
    memcpy(out, value, copy_len);
    out[copy_len] = '\0';
    return 1;
}

static int rl_extract_float(const rl_json_section_t *section, const char *key, float *out_value) {
    const char *value = rl_find_value_start(section, key);
    if (!value) {
        return 0;
    }
    char *end_ptr = NULL;
    float parsed = strtof(value, &end_ptr);
    if (value == end_ptr) {
        return 0;
    }
    *out_value = parsed;
    return 1;
}

static int rl_extract_int(const rl_json_section_t *section, const char *key, int *out_value) {
    const char *value = rl_find_value_start(section, key);
    if (!value) {
        return 0;
    }
    char *end_ptr = NULL;
    long parsed = strtol(value, &end_ptr, 10);
    if (value == end_ptr) {
        return 0;
    }
    *out_value = (int)parsed;
    return 1;
}

static rl_algo_type_t rl_algo_type_from_string(const char *value) {
    if (strcmp(value, "DQN") == 0) {
        return RL_ALGO_DQN;
    }
    if (strcmp(value, "PPO") == 0) {
        return RL_ALGO_PPO;
    }
    if (strcmp(value, "A3C") == 0) {
        return RL_ALGO_A3C;
    }
    return RL_ALGO_NONE;
}

int rl_experiment_config_load(const char *path, rl_experiment_config_t *out_cfg) {
    if (!path || !out_cfg) {
        return 0;
    }
    memset(out_cfg, 0, sizeof(*out_cfg));
    FILE *file = fopen(path, "rb");
    if (!file) {
        return 0;
    }
    fseek(file, 0, SEEK_END);
    long size = ftell(file);
    fseek(file, 0, SEEK_SET);
    if (size <= 0) {
        fclose(file);
        return 0;
    }
    char *buffer = (char *)malloc((size_t)size + 1);
    if (!buffer) {
        fclose(file);
        return 0;
    }
    fread(buffer, 1, (size_t)size, file);
    buffer[size] = '\0';
    fclose(file);

    rl_json_section_t env_section = {0};
    if (rl_extract_section(buffer, "\"env\"", &env_section)) {
        if (rl_extract_string(&env_section, "\"name\"", out_cfg->env_name, sizeof(out_cfg->env_name))) {
            out_cfg->has_env = 1;
        }
        rl_gridworld_config_t grid = out_cfg->grid_cfg;
        int grid_fields = 0;
        if (rl_extract_int(&env_section, "\"width\"", &grid.width)) {
            grid_fields += 1;
        }
        if (rl_extract_int(&env_section, "\"height\"", &grid.height)) {
            grid_fields += 1;
        }
        if (rl_extract_int(&env_section, "\"max_steps\"", &grid.max_steps)) {
            grid_fields += 1;
        }
        if (grid_fields > 0) {
            out_cfg->grid_cfg = grid;
            out_cfg->has_grid_cfg = 1;
        }

        rl_pendulum_config_t pend = out_cfg->pendulum_cfg;
        int pend_fields = 0;
        if (rl_extract_float(&env_section, "\"length\"", &pend.length)) {
            pend_fields += 1;
        }
        if (rl_extract_float(&env_section, "\"gravity\"", &pend.gravity)) {
            pend_fields += 1;
        }
        if (rl_extract_float(&env_section, "\"time_step\"", &pend.time_step)) {
            pend_fields += 1;
        }
        if (rl_extract_float(&env_section, "\"torque_scale\"", &pend.torque_scale)) {
            pend_fields += 1;
        }
        if (rl_extract_float(&env_section, "\"damping\"", &pend.damping)) {
            pend_fields += 1;
        }
        if (rl_extract_int(&env_section, "\"max_steps\"", &pend.max_steps)) {
            pend_fields += 1;
        }
        if (pend_fields > 0) {
            out_cfg->pendulum_cfg = pend;
            out_cfg->has_pendulum_cfg = 1;
        }
    }

    rl_json_section_t algo_section = {0};
    if (rl_extract_section(buffer, "\"algo\"", &algo_section)) {
        rl_algo_config_t algo = out_cfg->algo_cfg;
        char type_buf[16] = {0};
        if (rl_extract_string(&algo_section, "\"type\"", type_buf, sizeof(type_buf))) {
            algo.type = rl_algo_type_from_string(type_buf);
        }
        rl_extract_float(&algo_section, "\"learning_rate\"", &algo.learning_rate);
        rl_extract_int(&algo_section, "\"seed\"", &algo.seed);
        out_cfg->algo_cfg = algo;
        out_cfg->has_algo = (algo.type != RL_ALGO_NONE);
    }

    rl_json_section_t run_section = {0};
    if (rl_extract_section(buffer, "\"run\"", &run_section)) {
        if (rl_extract_int(&run_section, "\"steps\"", &out_cfg->run_steps)) {
            out_cfg->has_run_steps = 1;
        }
    }

    free(buffer);
    return out_cfg->has_env || out_cfg->has_algo || out_cfg->has_run_steps ||
           out_cfg->has_grid_cfg || out_cfg->has_pendulum_cfg;
}
