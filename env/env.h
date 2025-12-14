#ifndef RL_ENV_ENV_H
#define RL_ENV_ENV_H

typedef struct rl_env rl_env_t;

typedef enum {
    RL_ENV_KIND_GRIDWORLD = 0,
    RL_ENV_KIND_PENDULUM
} rl_env_kind_t;

typedef struct {
    int width;
    int height;
    int max_steps;
} rl_gridworld_config_t;

typedef struct {
    float length;
    float gravity;
    float time_step;
    float torque_scale;
    float damping;
    int max_steps;
} rl_pendulum_config_t;

typedef struct {
    int obs_dim;
    int action_dim;
} rl_env_spec_t;

typedef struct {
    float reward;
    int done;
} rl_env_step_result_t;

typedef struct {
    int width;
    int height;
    int agent_x;
    int agent_y;
    int goal_x;
    int goal_y;
} rl_gridworld_view_t;

typedef struct {
    float x;
    float y;
} rl_pendulum_view_t;

rl_env_t *rl_env_create_gridworld(const rl_gridworld_config_t *config);
rl_env_t *rl_env_create_pendulum(const rl_pendulum_config_t *config);
void rl_env_destroy(rl_env_t *env);
rl_env_spec_t rl_env_spec(const rl_env_t *env);
rl_env_kind_t rl_env_kind(const rl_env_t *env);
void rl_env_reset(rl_env_t *env, float *out_observation);
rl_env_step_result_t rl_env_step(rl_env_t *env, int action, float *out_observation);
int rl_env_gridworld_view(const rl_env_t *env, rl_gridworld_view_t *out_view);
int rl_env_pendulum_view(const rl_env_t *env, rl_pendulum_view_t *out_view);

#endif /* RL_ENV_ENV_H */
