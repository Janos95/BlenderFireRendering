#include "physics.h"

#include <btBulletDynamicsCommon.h>

namespace physics {
namespace {

void sync_cube_state(CubeBody& cube) {
    if (!cube.rigid_body) {
        return;
    }

    btTransform transform;
    cube.rigid_body->getMotionState()->getWorldTransform(transform);
    const btVector3& origin = transform.getOrigin();

    cube.position[0] = static_cast<float>(origin.getX());
    cube.position[1] = static_cast<float>(origin.getY());
    cube.position[2] = static_cast<float>(origin.getZ());

    const btQuaternion& rotation = transform.getRotation();
    cube.orientation[0] = static_cast<float>(rotation.getW());
    cube.orientation[1] = static_cast<float>(rotation.getX());
    cube.orientation[2] = static_cast<float>(rotation.getY());
    cube.orientation[3] = static_cast<float>(rotation.getZ());

    const btVector3& linear = cube.rigid_body->getLinearVelocity();
    cube.linear_velocity[0] = static_cast<float>(linear.getX());
    cube.linear_velocity[1] = static_cast<float>(linear.getY());
    cube.linear_velocity[2] = static_cast<float>(linear.getZ());

    const btVector3& angular = cube.rigid_body->getAngularVelocity();
    cube.angular_velocity[0] = static_cast<float>(angular.getX());
    cube.angular_velocity[1] = static_cast<float>(angular.getY());
    cube.angular_velocity[2] = static_cast<float>(angular.getZ());
}

btRigidBody* create_rigid_body(float mass,
                               btCollisionShape* shape,
                               const btTransform& transform,
                               btDefaultMotionState*& out_motion_state) {
    out_motion_state = new btDefaultMotionState(transform);

    btVector3 inertia(0, 0, 0);
    if (mass > 0.0f) {
        shape->calculateLocalInertia(mass, inertia);
    }

    btRigidBody::btRigidBodyConstructionInfo info(mass, out_motion_state, shape, inertia);
    btRigidBody* body = new btRigidBody(info);
    body->setActivationState(DISABLE_DEACTIVATION);
    return body;
}

} // namespace

void initialize_world(PhysicsWorld& world) {
    world.collision_configuration = new btDefaultCollisionConfiguration();
    world.dispatcher = new btCollisionDispatcher(world.collision_configuration);
    world.broadphase = new btDbvtBroadphase();
    world.solver = new btSequentialImpulseConstraintSolver();
    world.world = new btDiscreteDynamicsWorld(
        world.dispatcher,
        world.broadphase,
        world.solver,
        world.collision_configuration
    );
    world.world->setGravity(btVector3(0.0f, GRAVITY_ACCEL, 0.0f));

    // Ground plane positioned so the cube rests on top at y = 0.
    world.ground_shape = new btStaticPlaneShape(btVector3(0.0f, 1.0f, 0.0f), -GROUND_HEIGHT);
    btTransform ground_transform;
    ground_transform.setIdentity();
    ground_transform.setOrigin(btVector3(0.0f, GROUND_HEIGHT, 0.0f));

    world.ground_body = create_rigid_body(0.0f, world.ground_shape, ground_transform, world.ground_motion_state);
    world.ground_body->setFriction(FRICTION_COEFF);
    world.ground_body->setRestitution(RESTITUTION);
    world.world->addRigidBody(world.ground_body);
}

void shutdown_world(PhysicsWorld& world) {
    if (world.world && world.ground_body) {
        world.world->removeRigidBody(world.ground_body);
    }
    delete world.ground_body;
    delete world.ground_motion_state;
    delete world.ground_shape;
    world.ground_body = nullptr;
    world.ground_motion_state = nullptr;
    world.ground_shape = nullptr;

    delete world.world;
    delete world.solver;
    delete world.broadphase;
    delete world.dispatcher;
    delete world.collision_configuration;

    world.world = nullptr;
    world.solver = nullptr;
    world.broadphase = nullptr;
    world.dispatcher = nullptr;
    world.collision_configuration = nullptr;
}

void create_cube(PhysicsWorld& world, CubeBody& cube) {
    cube.shape = new btBoxShape(btVector3(CUBE_HALF_EXTENT, CUBE_HALF_EXTENT, CUBE_HALF_EXTENT));
    cube.shape->setMargin(0.0f);

    btTransform start_transform;
    start_transform.setIdentity();
    start_transform.setOrigin(btVector3(0.0f, 0.0f, 0.0f));

    cube.rigid_body = create_rigid_body(CUBE_MASS, cube.shape, start_transform, cube.motion_state);
    cube.rigid_body->setFriction(FRICTION_COEFF);
    cube.rigid_body->setRollingFriction(0.0f);
    cube.rigid_body->setSpinningFriction(0.0f);
    cube.rigid_body->setRestitution(RESTITUTION);
    cube.rigid_body->setDamping(LINEAR_DAMPING_COEFF, ANGULAR_DAMPING_COEFF);

    world.world->addRigidBody(cube.rigid_body);
    cube.rigid_body->forceActivationState(ACTIVE_TAG);
    cube.rigid_body->activate(true);

    reset_cube(world, cube);
}

void destroy_cube(PhysicsWorld& world, CubeBody& cube) {
    if (world.world && cube.rigid_body) {
        world.world->removeRigidBody(cube.rigid_body);
    }
    delete cube.rigid_body;
    delete cube.motion_state;
    delete cube.shape;
    cube.rigid_body = nullptr;
    cube.motion_state = nullptr;
    cube.shape = nullptr;
}

void reset_cube(PhysicsWorld& world, CubeBody& cube) {
    (void)world;
    btTransform reset_transform;
    reset_transform.setIdentity();
    reset_transform.setOrigin(btVector3(0.0f, 0.0f, 0.0f));

    cube.rigid_body->setWorldTransform(reset_transform);
    cube.motion_state->setWorldTransform(reset_transform);
    cube.rigid_body->setLinearVelocity(btVector3(0.0f, 0.0f, 0.0f));
    cube.rigid_body->setAngularVelocity(btVector3(0.0f, 0.0f, 0.0f));
    cube.rigid_body->clearForces();
    cube.rigid_body->activate(true);

    sync_cube_state(cube);
}

void step_cube(PhysicsWorld& world, CubeBody& cube, float dt) {
    if (!world.world || dt <= 0.0f) {
        return;
    }

    constexpr float fixed_time_step = 1.0f / 240.0f;
    const int max_sub_steps = 5;
    world.world->stepSimulation(dt, max_sub_steps, fixed_time_step);

    sync_cube_state(cube);
}

void teleport_cube(CubeBody& cube, const float position[3], const float linear_velocity[3]) {
    if (!cube.rigid_body) {
        return;
    }

    btTransform transform = cube.rigid_body->getWorldTransform();
    transform.setOrigin(btVector3(position[0], position[1], position[2]));

    cube.rigid_body->setWorldTransform(transform);
    cube.motion_state->setWorldTransform(transform);
    cube.rigid_body->setLinearVelocity(btVector3(linear_velocity[0], linear_velocity[1], linear_velocity[2]));
    cube.rigid_body->setAngularVelocity(btVector3(0.0f, 0.0f, 0.0f));
    cube.rigid_body->clearForces();
    cube.rigid_body->activate(true);

    sync_cube_state(cube);
}

void set_cube_linear_velocity(CubeBody& cube, const float velocity[3]) {
    if (!cube.rigid_body) {
        return;
    }
    cube.rigid_body->setLinearVelocity(btVector3(velocity[0], velocity[1], velocity[2]));
    cube.rigid_body->activate(true);
    sync_cube_state(cube);
}

void set_cube_angular_velocity(CubeBody& cube, const float angular_velocity[3]) {
    if (!cube.rigid_body) {
        return;
    }
    cube.rigid_body->setAngularVelocity(btVector3(angular_velocity[0], angular_velocity[1], angular_velocity[2]));
    cube.rigid_body->activate(true);
    sync_cube_state(cube);
}

void apply_torque_impulse(CubeBody& cube, const float torque[3]) {
    if (!cube.rigid_body) {
        return;
    }
    cube.rigid_body->applyTorqueImpulse(btVector3(torque[0], torque[1], torque[2]));
    cube.rigid_body->activate(true);
    sync_cube_state(cube);
}

void set_cube_pose(CubeBody& cube, const float position[3], const float orientation[4]) {
    if (!cube.rigid_body) {
        return;
    }
    btTransform transform;
    transform.setIdentity();
    transform.setOrigin(btVector3(position[0], position[1], position[2]));
    btQuaternion quat(orientation[1], orientation[2], orientation[3], orientation[0]);
    quat.normalize();
    transform.setRotation(quat);

    cube.rigid_body->setWorldTransform(transform);
    cube.motion_state->setWorldTransform(transform);
    cube.rigid_body->setLinearVelocity(btVector3(0.0f, 0.0f, 0.0f));
    cube.rigid_body->setAngularVelocity(btVector3(0.0f, 0.0f, 0.0f));
    cube.rigid_body->clearForces();
    cube.rigid_body->activate(true);

    sync_cube_state(cube);
}

} // namespace physics
