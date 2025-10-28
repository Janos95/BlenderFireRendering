#pragma once

#include <cstddef>

#include "physics_math.h"

class btDefaultCollisionConfiguration;
class btCollisionDispatcher;
class btBroadphaseInterface;
class btSequentialImpulseConstraintSolver;
class btDiscreteDynamicsWorld;
class btCollisionShape;
class btDefaultMotionState;
class btRigidBody;

namespace physics {

inline constexpr float PI_F = 3.14159265358979323846f;
inline constexpr float EPSILON = 1e-6f;
inline constexpr float CUBE_HALF_EXTENT = 0.5f;
inline constexpr float GROUND_HEIGHT = -0.5f;
inline constexpr float GRAVITY_ACCEL = -50.0f;
inline constexpr float RESTITUTION = 0.4f;
inline constexpr float LINEAR_DAMPING_COEFF = 0.004f;
inline constexpr float ANGULAR_DAMPING_COEFF = 0.0025f;
inline constexpr float FRICTION_COEFF = 0.8f;
inline constexpr float CUBE_MASS = 20.0f;

struct PhysicsWorld {
    btDefaultCollisionConfiguration* collision_configuration = nullptr;
    btCollisionDispatcher* dispatcher = nullptr;
    btBroadphaseInterface* broadphase = nullptr;
    btSequentialImpulseConstraintSolver* solver = nullptr;
    btDiscreteDynamicsWorld* world = nullptr;
    btCollisionShape* ground_shape = nullptr;
    btDefaultMotionState* ground_motion_state = nullptr;
    btRigidBody* ground_body = nullptr;
};

struct CubeBody {
    btCollisionShape* shape = nullptr;
    btDefaultMotionState* motion_state = nullptr;
    btRigidBody* rigid_body = nullptr;
    float position[3] = {0.0f, 0.0f, 0.0f};
    float orientation[4] = {1.0f, 0.0f, 0.0f, 0.0f};
    float linear_velocity[3] = {0.0f, 0.0f, 0.0f};
    float angular_velocity[3] = {0.0f, 0.0f, 0.0f};
};

void initialize_world(PhysicsWorld& world);
void shutdown_world(PhysicsWorld& world);

void create_cube(PhysicsWorld& world, CubeBody& cube);
void destroy_cube(PhysicsWorld& world, CubeBody& cube);

void reset_cube(PhysicsWorld& world, CubeBody& cube);
void step_cube(PhysicsWorld& world, CubeBody& cube, float dt);

void teleport_cube(CubeBody& cube, const float position[3], const float linear_velocity[3]);
void set_cube_linear_velocity(CubeBody& cube, const float velocity[3]);
void set_cube_angular_velocity(CubeBody& cube, const float angular_velocity[3]);
void apply_torque_impulse(CubeBody& cube, const float torque[3]);
void set_cube_pose(CubeBody& cube, const float position[3], const float orientation[4]);

inline void quaternion_to_matrix(const float q[4], float out[16]) {
    const float w = q[0];
    const float x = q[1];
    const float y = q[2];
    const float z = q[3];

    out[0] = 1.0f - 2.0f * (y * y + z * z);
    out[1] = 2.0f * (x * y + z * w);
    out[2] = 2.0f * (x * z - y * w);
    out[3] = 0.0f;

    out[4] = 2.0f * (x * y - z * w);
    out[5] = 1.0f - 2.0f * (x * x + z * z);
    out[6] = 2.0f * (y * z + x * w);
    out[7] = 0.0f;

    out[8] = 2.0f * (x * z + y * w);
    out[9] = 2.0f * (y * z - x * w);
    out[10] = 1.0f - 2.0f * (x * x + y * y);
    out[11] = 0.0f;

    out[12] = 0.0f;
    out[13] = 0.0f;
    out[14] = 0.0f;
    out[15] = 1.0f;
}

} // namespace physics
