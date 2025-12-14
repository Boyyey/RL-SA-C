#include "world.h"

#include <stdlib.h>
#include <string.h>

rl_world_t *rl_world_create(size_t max_bodies) {
    rl_world_t *world = (rl_world_t *)calloc(1, sizeof(*world));
    if (!world) {
        return NULL;
    }
    world->bodies = (rl_body_t *)calloc(max_bodies, sizeof(rl_body_t));
    if (!world->bodies) {
        free(world);
        return NULL;
    }
    world->capacity = max_bodies;
    world->time_step = 0.02f;
    world->gravity = -9.8f;
    return world;
}

void rl_world_destroy(rl_world_t *world) {
    if (!world) {
        return;
    }
    free(world->bodies);
    free(world);
}

size_t rl_world_add_body(rl_world_t *world, const rl_body_t *body) {
    if (!world || !body || world->body_count >= world->capacity) {
        return (size_t)-1;
    }
    world->bodies[world->body_count] = *body;
    return world->body_count++;
}

void rl_world_step(rl_world_t *world) {
    if (!world || !world->bodies) {
        return;
    }
    for (size_t i = 0; i < world->body_count; ++i) {
        rl_body_t *body = &world->bodies[i];
        body->vy += world->gravity * world->time_step;
        body->x += body->vx * world->time_step;
        body->y += body->vy * world->time_step;
        if (body->y < 0.0f) {
            body->y = 0.0f;
            body->vy = 0.0f;
        }
    }
}
