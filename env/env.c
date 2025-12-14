#include "env.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "physics/world.h"

typedef struct {
    rl_gridworld_config_t cfg;
    int agent_x;
    int agent_y;
    int goal_x;
    int goal_y;
    int steps;
    float *state;
} rl_gridworld_state_t;

typedef struct {
    rl_pendulum_config_t cfg;
    rl_world_t *world;
    size_t body_index;
    int steps;
    float observation[2];
} rl_pendulum_state_t;

struct rl_env {
    rl_env_kind_t kind;
    rl_env_spec_t spec;
    union {
        rl_gridworld_state_t grid;
        rl_pendulum_state_t pendulum;
    } data;
};

static void grid_encode_obs(const rl_env_t *env, float *out_obs) {
    if (!env || !out_obs || env->kind != RL_ENV_KIND_GRIDWORLD) {
        return;
    }
    const rl_gridworld_state_t *grid = &env->data.grid;
    const float inv_w = grid->cfg.width > 1 ? 1.0f / (float)(grid->cfg.width - 1) : 1.0f;
    const float inv_h = grid->cfg.height > 1 ? 1.0f / (float)(grid->cfg.height - 1) : 1.0f;
    out_obs[0] = grid->agent_x * inv_w;
    out_obs[1] = grid->agent_y * inv_h;
    out_obs[2] = grid->goal_x * inv_w;
    out_obs[3] = grid->goal_y * inv_h;
}

static void grid_reset(rl_env_t *env, float *out_observation) {
    rl_gridworld_state_t *grid = &env->data.grid;
    grid->agent_x = 0;
    grid->agent_y = 0;
    grid->steps = 0;
    grid_encode_obs(env, grid->state);
    memcpy(out_observation, grid->state, sizeof(float) * env->spec.obs_dim);
}

static rl_env_step_result_t grid_step(rl_env_t *env, int action, float *out_observation) {
    rl_env_step_result_t result = {0};
    rl_gridworld_state_t *grid = &env->data.grid;
    if (action == 0 && grid->agent_y > 0) {
        grid->agent_y -= 1;
    } else if (action == 1 && grid->agent_y < grid->cfg.height - 1) {
        grid->agent_y += 1;
    } else if (action == 2 && grid->agent_x > 0) {
        grid->agent_x -= 1;
    } else if (action == 3 && grid->agent_x < grid->cfg.width - 1) {
        grid->agent_x += 1;
    }
    grid->steps += 1;
    grid_encode_obs(env, grid->state);
    memcpy(out_observation, grid->state, sizeof(float) * env->spec.obs_dim);
    const int at_goal = (grid->agent_x == grid->goal_x) && (grid->agent_y == grid->goal_y);
    result.reward = at_goal ? 1.0f : -0.01f;
    if (at_goal || grid->steps >= grid->cfg.max_steps) {
        result.done = 1;
    }
    return result;
}

static rl_body_t *pendulum_body(rl_env_t *env) {
    rl_pendulum_state_t *pend = &env->data.pendulum;
    if (!pend->world || pend->body_index >= pend->world->body_count) {
        return NULL;
    }
    return &pend->world->bodies[pend->body_index];
}

static void pendulum_update_observation(rl_env_t *env, float *out_observation) {
    rl_pendulum_state_t *pend = &env->data.pendulum;
    rl_body_t *body = pendulum_body(env);
    if (!body) {
        memset(pend->observation, 0, sizeof(pend->observation));
        memcpy(out_observation, pend->observation, sizeof(float) * env->spec.obs_dim);
        return;
    }
    const float len = pend->cfg.length > 0.0f ? pend->cfg.length : 1.0f;
    const float angle = atan2f(body->x, -body->y);
    const float omega = (body->x * body->vy - body->y * body->vx) / (len * len);
    pend->observation[0] = angle;
    pend->observation[1] = omega;
    memcpy(out_observation, pend->observation, sizeof(float) * env->spec.obs_dim);
}

static void pendulum_reset(rl_env_t *env, float *out_observation) {
    rl_pendulum_state_t *pend = &env->data.pendulum;
    rl_body_t *body = pendulum_body(env);
    if (!body) {
        return;
    }
    pend->steps = 0;
    body->x = 0.0f;
    body->y = -pend->cfg.length;
    body->vx = 0.0f;
    body->vy = 0.0f;
    pendulum_update_observation(env, out_observation);
}

static rl_env_step_result_t pendulum_step(rl_env_t *env, int action, float *out_observation) {
    rl_env_step_result_t result = {0};
    rl_pendulum_state_t *pend = &env->data.pendulum;
    rl_body_t *body = pendulum_body(env);
    if (!body) {
        return result;
    }
    const int clamped_action = action < 0 ? 0 : (action > 2 ? 2 : action);
    const float torque = (float)(clamped_action - 1) * pend->cfg.torque_scale;
    const float dt = pend->cfg.time_step;
    const float len = pend->cfg.length > 0.0f ? pend->cfg.length : 1.0f;
    const float angle = pend->observation[0];
    const float tangential_x = cosf(angle);
    const float tangential_y = sinf(angle);
    const float inv_mass = body->mass > 0.0f ? 1.0f / body->mass : 1.0f;
    const float accel = torque * inv_mass / len;
    body->vx += accel * tangential_x * dt;
    body->vy += accel * tangential_y * dt;
    rl_world_step(pend->world);
    float dx = body->x;
    float dy = body->y;
    float current_len = sqrtf(dx * dx + dy * dy);
    if (current_len > 1e-6f) {
        const float scale = len / current_len;
        dx *= scale;
        dy *= scale;
        body->x = dx;
        body->y = dy;
    } else {
        body->x = 0.0f;
        body->y = -len;
    }
    const float inv_len = 1.0f / len;
    float nx = body->x * inv_len;
    float ny = body->y * inv_len;
    const float radial_v = body->vx * nx + body->vy * ny;
    body->vx -= radial_v * nx;
    body->vy -= radial_v * ny;
    pendulum_update_observation(env, out_observation);
    const float new_angle = pend->observation[0];
    const float omega = pend->observation[1];
    const float cost = new_angle * new_angle + 0.1f * omega * omega + 0.001f * torque * torque;
    result.reward = -cost;
    pend->steps += 1;
    if (pend->steps >= pend->cfg.max_steps) {
        result.done = 1;
    }
    return result;
}

rl_env_t *rl_env_create_gridworld(const rl_gridworld_config_t *config) {
    rl_env_t *env = (rl_env_t *)calloc(1, sizeof(*env));
    if (!env) {
        return NULL;
    }
    env->kind = RL_ENV_KIND_GRIDWORLD;
    env->data.grid.cfg.width = config && config->width > 0 ? config->width : 5;
    env->data.grid.cfg.height = config && config->height > 0 ? config->height : 5;
    env->data.grid.cfg.max_steps = config && config->max_steps > 0 ? config->max_steps : 100;
    env->data.grid.state = (float *)calloc(4, sizeof(float));
    if (!env->data.grid.state) {
        free(env);
        return NULL;
    }
    env->data.grid.goal_x = env->data.grid.cfg.width - 1;
    env->data.grid.goal_y = env->data.grid.cfg.height - 1;
    env->spec.obs_dim = 4;
    env->spec.action_dim = 4;
    return env;
}

rl_env_t *rl_env_create_pendulum(const rl_pendulum_config_t *config) {
    rl_env_t *env = (rl_env_t *)calloc(1, sizeof(*env));
    if (!env) {
        return NULL;
    }
    env->kind = RL_ENV_KIND_PENDULUM;
    rl_pendulum_state_t *pend = &env->data.pendulum;
    pend->cfg.length = config && config->length > 0.0f ? config->length : 1.0f;
    pend->cfg.gravity = config ? config->gravity : -9.8f;
    pend->cfg.time_step = config && config->time_step > 0.0f ? config->time_step : 0.02f;
    pend->cfg.torque_scale = config ? config->torque_scale : 2.0f;
    pend->cfg.damping = config ? config->damping : 0.01f;
    pend->cfg.max_steps = config && config->max_steps > 0 ? config->max_steps : 200;
    pend->world = rl_world_create(1);
    if (!pend->world) {
        free(env);
        return NULL;
    }
    rl_body_t body = {0};
    body.mass = 1.0f;
    body.y = -pend->cfg.length;
    pend->body_index = rl_world_add_body(pend->world, &body);
    if (pend->body_index == (size_t)-1) {
        rl_world_destroy(pend->world);
        free(env);
        return NULL;
    }
    env->spec.obs_dim = 2;
    env->spec.action_dim = 3;
    return env;
}

void rl_env_destroy(rl_env_t *env) {
    if (!env) {
        return;
    }
    if (env->kind == RL_ENV_KIND_GRIDWORLD) {
        free(env->data.grid.state);
    } else if (env->kind == RL_ENV_KIND_PENDULUM) {
        rl_world_destroy(env->data.pendulum.world);
    }
    free(env);
}

rl_env_spec_t rl_env_spec(const rl_env_t *env) {
    rl_env_spec_t spec = {0};
    if (!env) {
        return spec;
    }
    return env->spec;
}

rl_env_kind_t rl_env_kind(const rl_env_t *env) {
    if (!env) {
        return RL_ENV_KIND_GRIDWORLD;
    }
    return env->kind;
}

void rl_env_reset(rl_env_t *env, float *out_observation) {
    if (!env || !out_observation) {
        return;
    }
    if (env->kind == RL_ENV_KIND_GRIDWORLD) {
        grid_reset(env, out_observation);
    } else if (env->kind == RL_ENV_KIND_PENDULUM) {
        pendulum_reset(env, out_observation);
    }
}

rl_env_step_result_t rl_env_step(rl_env_t *env, int action, float *out_observation) {
    rl_env_step_result_t result = {0};
    if (!env || !out_observation) {
        return result;
    }
    if (env->kind == RL_ENV_KIND_GRIDWORLD) {
        return grid_step(env, action, out_observation);
    }
    if (env->kind == RL_ENV_KIND_PENDULUM) {
        return pendulum_step(env, action, out_observation);
    }
    return result;
}

int rl_env_gridworld_view(const rl_env_t *env, rl_gridworld_view_t *out_view) {
    if (!env || !out_view || env->kind != RL_ENV_KIND_GRIDWORLD) {
        return 0;
    }
    const rl_gridworld_state_t *grid = &env->data.grid;
    out_view->width = grid->cfg.width;
    out_view->height = grid->cfg.height;
    out_view->agent_x = grid->agent_x;
    out_view->agent_y = grid->agent_y;
    out_view->goal_x = grid->goal_x;
    out_view->goal_y = grid->goal_y;
    return 1;
}

int rl_env_pendulum_view(const rl_env_t *env, rl_pendulum_view_t *out_view) {
    if (!env || !out_view || env->kind != RL_ENV_KIND_PENDULUM) {
        return 0;
    }
    rl_body_t *body = pendulum_body((rl_env_t *)env);
    if (!body) {
        return 0;
    }
    out_view->x = body->x;
    out_view->y = body->y;
    return 1;
}
