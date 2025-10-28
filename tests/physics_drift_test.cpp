#include "physics.h"

#include <algorithm>
#include <cmath>
#include <iostream>

namespace {

constexpr float kDt = 1.0f / 240.0f;
constexpr int kSteps = 240 * 20;
constexpr float kDisplacementTolerance = 5e-3f;
constexpr float kSpeedTolerance = 5e-3f;

float horizontal_length(const float v[3]) {
    return std::sqrt(v[0] * v[0] + v[2] * v[2]);
}

} // namespace

int main() {
    physics::PhysicsWorld world{};
    physics::CubeBody cube{};
    physics::initialize_world(world);
    physics::create_cube(world, cube);

    const float elevated_position[3] = {0.0f, 1.0f, 0.0f};
    const float zero_velocity[3] = {0.0f, 0.0f, 0.0f};
    physics::teleport_cube(cube, elevated_position, zero_velocity);

    float displacement_two_seconds_before = 0.0f;
    float displacement_at_end = 0.0f;
    float max_speed_recent = 0.0f;

    for (int i = 0; i < kSteps; ++i) {
        physics::step_cube(world, cube, kDt);
        if (i == kSteps - 1) {
            displacement_at_end = horizontal_length(cube.position);
        }
        if (i == kSteps - 1 - 480) {
            displacement_two_seconds_before = horizontal_length(cube.position);
        }
        if (i >= kSteps - 480) {
            max_speed_recent = std::max(max_speed_recent, horizontal_length(cube.linear_velocity));
        }
    }

    const float drift_window = std::fabs(displacement_at_end - displacement_two_seconds_before);

    physics::destroy_cube(world, cube);
    physics::shutdown_world(world);

    if (drift_window > kDisplacementTolerance || max_speed_recent > kSpeedTolerance) {
        std::cerr << "Cube drifted after settling. drift_window=" << drift_window
                  << " max_recent_speed=" << max_speed_recent << "\n";
        return 1;
    }

    return 0;
}
