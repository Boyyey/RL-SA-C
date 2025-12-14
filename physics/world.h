#ifndef RL_PHYSICS_WORLD_H
#define RL_PHYSICS_WORLD_H

#include <stddef.h>

typedef struct {
    float x;
    float y;
    float vx;
    float vy;
    float mass;
} rl_body_t;

typedef struct {
    rl_body_t *bodies;
    size_t body_count;
    size_t capacity;
    float gravity;
    float time_step;
} rl_world_t;

rl_world_t *rl_world_create(size_t max_bodies);
void rl_world_destroy(rl_world_t *world);
size_t rl_world_add_body(rl_world_t *world, const rl_body_t *body);
void rl_world_step(rl_world_t *world);

#endif /* RL_PHYSICS_WORLD_H */
