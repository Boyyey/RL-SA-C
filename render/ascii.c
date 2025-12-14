#include "ascii.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "env/env.h"

struct rl_ascii_renderer {
    int width;
    int height;
    char *buffer;
};

rl_ascii_renderer_t *rl_ascii_renderer_create(int width, int height) {
    rl_ascii_renderer_t *renderer = (rl_ascii_renderer_t *)calloc(1, sizeof(*renderer));
    if (!renderer) {
        return NULL;
    }
    renderer->width = width;
    renderer->height = height;
    renderer->buffer = (char *)calloc((size_t)(width * height + 1), sizeof(char));
    if (!renderer->buffer) {
        free(renderer);
        return NULL;
    }
    return renderer;
}

void rl_ascii_renderer_destroy(rl_ascii_renderer_t *renderer) {
    if (!renderer) {
        return;
    }
    free(renderer->buffer);
    free(renderer);
}

void rl_ascii_renderer_draw_gridworld(rl_ascii_renderer_t *renderer, const rl_env_t *env) {
    if (!renderer || !env || !renderer->buffer) {
        return;
    }
    rl_gridworld_view_t view = {0};
    if (!rl_env_gridworld_view(env, &view)) {
        puts("[render] GridWorld view unavailable.");
        return;
    }
    const int width = renderer->width;
    const int height = renderer->height;
    memset(renderer->buffer, '.', (size_t)(width * height));
    if (view.goal_x >= 0 && view.goal_x < width && view.goal_y >= 0 && view.goal_y < height) {
        renderer->buffer[view.goal_y * width + view.goal_x] = 'G';
    }
    if (view.agent_x >= 0 && view.agent_x < width && view.agent_y >= 0 && view.agent_y < height) {
        renderer->buffer[view.agent_y * width + view.agent_x] = 'A';
    }
    for (int y = 0; y < height; ++y) {
        fwrite(&renderer->buffer[y * width], sizeof(char), (size_t)width, stdout);
        putchar('\n');
    }
    putchar('\n');
}
