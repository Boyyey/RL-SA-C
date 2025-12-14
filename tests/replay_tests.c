#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "env/env.h"
#include "replay/replay_buffer.h"

static int expect(int condition, const char *message) {
    if (!condition) {
        fprintf(stderr, "[FAIL] %s\n", message);
        return 0;
    }
    return 1;
}

static int test_replay_push_and_sample(void) {
    const size_t capacity = 8;
    const size_t state_dim = 3;
    rl_replay_buffer_t *buffer = rl_replay_buffer_create(capacity, state_dim);
    if (!expect(buffer != NULL, "buffer create")) {
        return 0;
    }
    float state[3] = {0};
    float next_state[3] = {1, 2, 3};
    for (int i = 0; i < 6; ++i) {
        state[0] = (float)i;
        next_state[0] = (float)(i + 1);
        rl_replay_buffer_push(buffer, state, i % 4, (float)i, next_state, i % 2);
    }
    if (!expect(buffer->size == 6, "buffer size after push")) {
        rl_replay_buffer_destroy(buffer);
        return 0;
    }
    float sampled_states[4 * 3] = {0};
    float sampled_next_states[4 * 3] = {0};
    float rewards[4] = {0};
    int actions[4] = {0};
    int dones[4] = {0};
    const size_t sampled = rl_replay_buffer_sample(buffer,
                                                  4,
                                                  sampled_states,
                                                  actions,
                                                  rewards,
                                                  sampled_next_states,
                                                  dones);
    if (!expect(sampled == 4, "sampled batch size")) {
        rl_replay_buffer_destroy(buffer);
        return 0;
    }
    rl_replay_buffer_destroy(buffer);
    return 1;
}

static int test_gridworld_reset(void) {
    rl_gridworld_config_t cfg = {
        .width = 5,
        .height = 5,
        .max_steps = 10,
    };
    rl_env_t *env = rl_env_create_gridworld(&cfg);
    if (!expect(env != NULL, "gridworld env create")) {
        return 0;
    }
    float obs[4] = {1, 1, 1, 1};
    rl_env_reset(env, obs);
    rl_gridworld_view_t view = {0};
    if (!expect(rl_env_gridworld_view(env, &view), "gridworld view available")) {
        rl_env_destroy(env);
        return 0;
    }
    int pass = 1;
    pass &= expect(view.agent_x == 0 && view.agent_y == 0, "agent starts at origin");
    pass &= expect(view.goal_x == cfg.width - 1 && view.goal_y == cfg.height - 1, "goal at far corner");
    pass &= expect(fabsf(obs[0]) < 1e-6f && fabsf(obs[1]) < 1e-6f, "observation normalized start");
    rl_env_destroy(env);
    return pass;
}

static int test_pendulum_length_constraint(void) {
    rl_pendulum_config_t cfg = {
        .length = 1.5f,
        .gravity = -9.8f,
        .time_step = 0.02f,
        .torque_scale = 2.0f,
        .damping = 0.01f,
        .max_steps = 10,
    };
    rl_env_t *env = rl_env_create_pendulum(&cfg);
    if (!expect(env != NULL, "pendulum env create")) {
        return 0;
    }
    float obs[2] = {0};
    float next_obs[2] = {0};
    rl_env_reset(env, obs);
    rl_pendulum_view_t view = {0};
    int pass = expect(rl_env_pendulum_view(env, &view), "pendulum view available after reset");
    float dist = sqrtf(view.x * view.x + view.y * view.y);
    pass &= expect(fabsf(dist - cfg.length) < 1e-4f, "length preserved at reset");
    for (int step = 0; step < cfg.max_steps; ++step) {
        const int action = step % 3;
        rl_env_step_result_t result = rl_env_step(env, action, next_obs);
        (void)result;
        pass &= expect(rl_env_pendulum_view(env, &view), "pendulum view available after step");
        dist = sqrtf(view.x * view.x + view.y * view.y);
        pass &= expect(fabsf(dist - cfg.length) < 1e-3f, "length preserved during sim");
        memcpy(obs, next_obs, sizeof(obs));
    }
    rl_env_destroy(env);
    return pass;
}

int main(void) {
    int pass = 1;
    pass &= test_replay_push_and_sample();
    pass &= test_gridworld_reset();
    pass &= test_pendulum_length_constraint();
    if (pass) {
        puts("[PASS] replay buffer tests");
        return EXIT_SUCCESS;
    }
    return EXIT_FAILURE;
}
