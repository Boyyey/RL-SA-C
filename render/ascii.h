#ifndef RL_RENDER_ASCII_H
#define RL_RENDER_ASCII_H

#include "env/env.h"

typedef struct rl_ascii_renderer rl_ascii_renderer_t;

rl_ascii_renderer_t *rl_ascii_renderer_create(int width, int height);
void rl_ascii_renderer_destroy(rl_ascii_renderer_t *renderer);
void rl_ascii_renderer_draw_gridworld(rl_ascii_renderer_t *renderer, const rl_env_t *env);

#endif /* RL_RENDER_ASCII_H */
