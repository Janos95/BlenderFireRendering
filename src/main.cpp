#include <SDL.h>
#include <OpenGL/gl.h>
#include <OpenGL/glu.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <lodepng.h>
#define TINYEXR_IMPLEMENTATION
#include <tinyexr.h>
#include <sstream>
#include <string>
#include <vector>
#include <limits>

#include "physics.h"

namespace fs = std::filesystem;

struct InputState {
    bool mouse_left = false;
    bool mouse_right = false;
    bool mouse_middle = false;
    int mouse_x = 0;
    int mouse_y = 0;
};

constexpr int WINDOW_WIDTH = 1024;
constexpr int WINDOW_HEIGHT = 1024;
constexpr float FOV = 65.0f;
constexpr float CAMERA_DISTANCE = 8.0f;
constexpr float MOUSE_SENSITIVITY = 0.3f;
constexpr float SENSOR_WIDTH_MM = 36.0f;
constexpr float SENSOR_HEIGHT_MM = 36.0f;
constexpr float DRAG_THROW_STRENGTH = 1.3f;
constexpr float FORWARD_DRAG_FACTOR = 0.6f;
constexpr float INITIAL_CUBE_HEIGHT = 4.5f;
constexpr float INITIAL_CUBE_ROLL_DEG = 20.0f;  // rotation about X axis
constexpr float INITIAL_CUBE_YAW_DEG = 15.0f;   // rotation about Z axis
constexpr float INITIAL_CUBE_LATERAL_OFFSET = -2.0f; // shift along X to the left
constexpr float INITIAL_CUBE_FORWARD_OFFSET = 0.5f;  // slight forward offset along Z
constexpr float INITIAL_CUBE_LINEAR_VELOCITY[3] = {2.0f, 0.0f, 0.0f};
constexpr float CAMERA_AUTO_ROTATE_SPEED = 20.0f; // degrees per second

// ---------- Blender-friendly math helpers (row-major, column-vector semantics) ----------
struct Mat4 {
    float m[16];
};

inline Mat4 mat4_identity() {
    Mat4 M{};
    M.m[0] = M.m[5] = M.m[10] = M.m[15] = 1.0f;
    return M;
}

inline Mat4 mat4_mul(const Mat4& A, const Mat4& B) {
    Mat4 C{};
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) {
            float sum = 0.0f;
            for (int k = 0; k < 4; ++k) {
                sum += A.m[r * 4 + k] * B.m[k * 4 + c];
            }
            C.m[r * 4 + c] = sum;
        }
    }
    return C;
}

// +90 deg rotation about X (Y-up -> Z-up). Maps (x, y, z)_Yup -> (x, -z, y)_Zup
inline Mat4 mat4_rx90() {
    Mat4 R = mat4_identity();
    R.m[5] = 0.0f;
    R.m[6] = -1.0f;
    R.m[9] = 1.0f;
    R.m[10] = 0.0f;
    return R;
}

// OpenGL perspective (gluPerspective equivalent), row-major layout
inline Mat4 perspective_opengl_row_major(float fovy_deg, float aspect, float zn, float zf) {
    const float f = 1.0f / std::tan(fovy_deg * 0.5f * physics::PI_F / 180.0f);
    Mat4 P{};
    P.m[0] = f / aspect;
    P.m[5] = f;
    P.m[10] = (zf + zn) / (zn - zf);
    P.m[11] = -1.0f;
    P.m[14] = (2.0f * zf * zn) / (zn - zf);
    return P;
}

// Build camera->world in current Y-up world (columns = right, up, -forward; last column = eye)
inline Mat4 cam2world_yup_from_basis(const float eye[3],
                                     const float right[3],
                                     const float up_cam[3],
                                     const float forward[3]) {
    Mat4 T = mat4_identity();
    // Columns = right, up, -forward, eye; store column-wise in row-major memory
    T.m[0]  = right[0];   T.m[4]  = right[1];   T.m[8]  = right[2];
    T.m[1]  = up_cam[0];  T.m[5]  = up_cam[1];  T.m[9]  = up_cam[2];
    T.m[2]  = -forward[0];T.m[6]  = -forward[1];T.m[10] = -forward[2];

    T.m[3]  = eye[0];
    T.m[7]  = eye[1];
    T.m[11] = eye[2];
    return T;
}

[[noreturn]] void fatal(const std::string& message) {
    std::cerr << "Fatal error: " << message << std::endl;
    std::exit(EXIT_FAILURE);
}

#define ASSERT(condition, message)          \
    do {                                    \
        if (!(condition)) {                 \
            fatal(message);                 \
        }                                   \
    } while (0)

struct AppState {
    float yaw = 45.0f;
    float pitch = 30.0f;
    physics::PhysicsWorld physics{};
    physics::CubeBody cube{};
    float target[3] = {0.0f, 0.0f, 0.0f};
    InputState input{};
    bool running = true;
    int width = WINDOW_WIDTH;
    int height = WINDOW_HEIGHT;
    fs::path run_dir;
    fs::path rgb_dir;
    fs::path depth_dir;
    std::ofstream camera_matrix_file;
    std::ofstream cube_pose_file;
    std::uint64_t frame_index = 0;
    double fps_timer = 0.0;
    int fps_frame_count = 0;
    double fps_last = 0.0;
    bool dragging = false;
    bool rotating = false;
    int last_mouse_x = 0;
    int last_mouse_y = 0;
    float drag_plane_normal[3] = {0.0f, 0.0f, -1.0f};
    float drag_plane_point[3] = {0.0f, 0.0f, 0.0f};
    float last_drag_world_pos[3] = {0.0f, 0.0f, 0.0f};
    bool has_drag_last_pos = false;
};

void compute_camera_basis(const AppState& state, const float eye[3], float forward[3], float right[3], float up_cam[3]);

void write_exr(const fs::path& path, int width, int height, const std::vector<float>& depth) {
    const char* err = nullptr;
    int ret = SaveEXR(depth.data(), width, height, 1, 0, path.string().c_str(), &err);
    if (ret != TINYEXR_SUCCESS) {
        std::string message = "Failed to write depth frame " + path.string();
        if (err) {
            message += ": ";
            message += err;
            FreeEXRErrorMessage(err);
        }
        fatal(message);
    }
}

fs::path create_run_directory() {
    const fs::path dataset_root{DATASET_ROOT_PATH};
    std::error_code ec;
    fs::create_directories(dataset_root, ec);
    if (ec && !fs::exists(dataset_root)) {
        fatal("Failed to create dataset directory: " + dataset_root.string());
    }

    auto now = std::chrono::system_clock::now();
    auto now_time_t = std::chrono::system_clock::to_time_t(now);
    auto micro = std::chrono::duration_cast<std::chrono::microseconds>(now.time_since_epoch()).count() % 1000000;
    std::tm tm{};
    localtime_r(&now_time_t, &tm);

    std::ostringstream oss;
    oss << "run_" << std::put_time(&tm, "%Y%m%d_%H%M%S") << '_' << std::setw(6) << std::setfill('0') << micro;
    fs::path run_dir = dataset_root / oss.str();
    fs::create_directories(run_dir, ec);
    if (ec && !fs::exists(run_dir)) {
        fatal("Failed to create dataset run directory: " + run_dir.string());
    }
    return run_dir;
}

void write_camera_parameters(const AppState& state) {
    fs::path params_path = state.run_dir / "camera_parameters.txt";
    std::ofstream out(params_path);
    ASSERT(out.good(), "Failed to open " + params_path.string() + " for writing camera parameters");

    constexpr double PI = 3.14159265358979323846;
    double aspect = static_cast<double>(state.width) / static_cast<double>(state.height);
    double vertical_fov_deg = static_cast<double>(FOV);
    double vertical_fov_rad = vertical_fov_deg * PI / 180.0;
    double horizontal_fov_rad = 2.0 * std::atan(std::tan(vertical_fov_rad / 2.0) * aspect);
    double horizontal_fov_deg = horizontal_fov_rad * 180.0 / PI;
    double focal_length_mm = 0.5 * SENSOR_HEIGHT_MM / std::tan(vertical_fov_rad / 2.0);

    out << "# Camera parameters for Blender import\n";
    out << "resolution_width: " << state.width << "\n";
    out << "resolution_height: " << state.height << "\n";
    out << std::fixed << std::setprecision(6);
    out << "sensor_width_mm: " << SENSOR_WIDTH_MM << "\n";
    out << "sensor_height_mm: " << SENSOR_HEIGHT_MM << "\n";
    out << "vertical_fov_deg: " << vertical_fov_deg << "\n";
    out << "horizontal_fov_deg: " << horizontal_fov_deg << "\n";
    out << "focal_length_mm: " << focal_length_mm << "\n";
    out << "near_clip: 0.100000\n";
    out << "far_clip: 100.000000\n";
    out << "principal_point_px: " << (state.width * 0.5) << ' ' << (state.height * 0.5) << "\n";
}

// Build camera->world in Blender's Z-up world by left-multiplying Rx(+90deg)
inline Mat4 build_cam2world_blender(const AppState& state, const float eye[3]) {
    float forward[3];
    float right[3];
    float up_cam[3];
    compute_camera_basis(state, eye, forward, right, up_cam);
    Mat4 T_yup = cam2world_yup_from_basis(eye, right, up_cam, forward);
    Mat4 Rx = mat4_rx90();
    return mat4_mul(Rx, T_yup);
}

inline float deg_to_rad(float degrees) {
    return degrees * physics::PI_F / 180.0f;
}

inline std::array<float, 4> quaternion_from_euler(float roll_rad, float pitch_rad, float yaw_rad) {
    float cy = std::cos(yaw_rad * 0.5f);
    float sy = std::sin(yaw_rad * 0.5f);
    float cp = std::cos(pitch_rad * 0.5f);
    float sp = std::sin(pitch_rad * 0.5f);
    float cr = std::cos(roll_rad * 0.5f);
    float sr = std::sin(roll_rad * 0.5f);

    std::array<float, 4> q{};
    q[0] = cr * cp * cy + sr * sp * sy; // w
    q[1] = sr * cp * cy - cr * sp * sy; // x
    q[2] = cr * sp * cy + sr * cp * sy; // y
    q[3] = cr * cp * sy - sr * sp * cy; // z
    return q;
}

inline Mat4 build_cube2world_yup(const physics::CubeBody& cube) {
    Mat4 pose = mat4_identity();
    float rot_gl[16];
    physics::quaternion_to_matrix(cube.orientation, rot_gl); // column-major (OpenGL)

    pose.m[0]  = rot_gl[0];   pose.m[4]  = rot_gl[1];   pose.m[8]  = rot_gl[2];
    pose.m[1]  = rot_gl[4];   pose.m[5]  = rot_gl[5];   pose.m[9]  = rot_gl[6];
    pose.m[2]  = rot_gl[8];   pose.m[6]  = rot_gl[9];   pose.m[10] = rot_gl[10];

    pose.m[3]  = cube.position[0];
    pose.m[7]  = cube.position[1];
    pose.m[11] = cube.position[2];
    return pose;
}

inline Mat4 convert_yup_to_blender(const Mat4& T_yup) {
    return mat4_mul(mat4_rx90(), T_yup);
}

inline std::array<float, 4> quaternion_from_matrix_row_major(const Mat4& M) {
    std::array<float, 4> q{};
    float trace = M.m[0] + M.m[5] + M.m[10];
    if (trace > 0.0f) {
        float s = std::sqrt(trace + 1.0f) * 2.0f;
        q[0] = 0.25f * s;
        q[1] = (M.m[9] - M.m[6]) / s;
        q[2] = (M.m[2] - M.m[8]) / s;
        q[3] = (M.m[4] - M.m[1]) / s;
    } else if (M.m[0] > M.m[5] && M.m[0] > M.m[10]) {
        float s = std::sqrt(1.0f + M.m[0] - M.m[5] - M.m[10]) * 2.0f;
        q[0] = (M.m[9] - M.m[6]) / s;
        q[1] = 0.25f * s;
        q[2] = (M.m[1] + M.m[4]) / s;
        q[3] = (M.m[2] + M.m[8]) / s;
    } else if (M.m[5] > M.m[10]) {
        float s = std::sqrt(1.0f + M.m[5] - M.m[0] - M.m[10]) * 2.0f;
        q[0] = (M.m[2] - M.m[8]) / s;
        q[1] = (M.m[1] + M.m[4]) / s;
        q[2] = 0.25f * s;
        q[3] = (M.m[6] + M.m[9]) / s;
    } else {
        float s = std::sqrt(1.0f + M.m[10] - M.m[0] - M.m[5]) * 2.0f;
        q[0] = (M.m[4] - M.m[1]) / s;
        q[1] = (M.m[2] + M.m[8]) / s;
        q[2] = (M.m[6] + M.m[9]) / s;
        q[3] = 0.25f * s;
    }

    float norm = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    if (norm > 0.0f) {
        q[0] /= norm;
        q[1] /= norm;
        q[2] /= norm;
        q[3] /= norm;
    } else {
        q[0] = 1.0f;
        q[1] = q[2] = q[3] = 0.0f;
    }
    return q;
}

void apply_initial_cube_pose(AppState& state) {
    const float position[3] = {INITIAL_CUBE_LATERAL_OFFSET, INITIAL_CUBE_HEIGHT, INITIAL_CUBE_FORWARD_OFFSET};
    auto quat = quaternion_from_euler(deg_to_rad(INITIAL_CUBE_ROLL_DEG), 0.0f, deg_to_rad(INITIAL_CUBE_YAW_DEG));
    physics::set_cube_pose(state.cube, position, quat.data());
    physics::set_cube_linear_velocity(state.cube, INITIAL_CUBE_LINEAR_VELOCITY);
    physics_math::copy(state.cube.position, state.drag_plane_point);
    physics_math::copy(state.cube.position, state.last_drag_world_pos);
    state.has_drag_last_pos = false;
}

void write_blender_intrinsics(const AppState& state) {
    fs::path out_path = state.run_dir / "blender_intrinsics.json";
    std::ofstream out(out_path);
    ASSERT(out.good(), "Failed to open " + out_path.string() + " for writing Blender intrinsics");

    const double aspect = static_cast<double>(state.width) / static_cast<double>(state.height);
    const double vfov_deg = static_cast<double>(FOV);
    const double vfov = vfov_deg * 3.14159265358979323846 / 180.0;
    const double hfov = 2.0 * std::atan(std::tan(vfov * 0.5) * aspect);
    const double hfov_deg = hfov * 180.0 / 3.14159265358979323846;

    const double fx = 0.5 * state.width / std::tan(hfov * 0.5);
    const double fy = 0.5 * state.height / std::tan(vfov * 0.5);
    const double cx = 0.5 * state.width;
    const double cy = 0.5 * state.height;
    const double focal_mm = 0.5 * SENSOR_HEIGHT_MM / std::tan(vfov * 0.5);

    Mat4 P = perspective_opengl_row_major(static_cast<float>(vfov_deg),
                                          static_cast<float>(aspect),
                                          0.1f, 100.0f);

    out << std::fixed << std::setprecision(6);
    out << "{\n";
    out << "  \"version\": 1,\n";
    out << "  \"image_width\": " << state.width << ",\n";
    out << "  \"image_height\": " << state.height << ",\n";
    out << "  \"pixel_aspect\": 1.0,\n";
    out << "  \"sensor_width_mm\": " << SENSOR_WIDTH_MM << ",\n";
    out << "  \"sensor_height_mm\": " << SENSOR_HEIGHT_MM << ",\n";
    out << "  \"lens_mm\": " << focal_mm << ",\n";
    out << "  \"clip_start\": 0.1,\n";
    out << "  \"clip_end\": 100.0,\n";
    out << "  \"vertical_fov_deg\": " << vfov_deg << ",\n";
    out << "  \"horizontal_fov_deg\": " << hfov_deg << ",\n";
    out << "  \"principal_point_px\": [" << cx << ", " << cy << "],\n";
    out << "  \"K_row_major\": [" << fx << ", 0.0, " << cx << ", 0.0, " << fy << ", " << cy << ", 0.0, 0.0, 1.0],\n";
    out << "  \"projection_opengl_row_major\": [";
    for (int i = 0; i < 16; ++i) {
        out << P.m[i];
        if (i + 1 < 16) {
            out << ", ";
        }
    }
    out << "]\n";
    out << "}\n";
}

std::array<float, 16> compute_view_matrix(const float eye[3], const float center[3], const float up_vec[3]) {
    auto normalize = [](float v[3]) {
        float len = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
        if (len > 0.0f) {
            v[0] /= len;
            v[1] /= len;
            v[2] /= len;
        }
    };

    auto cross = [](const float a[3], const float b[3], float result[3]) {
        result[0] = a[1] * b[2] - a[2] * b[1];
        result[1] = a[2] * b[0] - a[0] * b[2];
        result[2] = a[0] * b[1] - a[1] * b[0];
    };

    auto dot = [](const float a[3], const float b[3]) {
        return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    };

    float f[3] = {center[0] - eye[0], center[1] - eye[1], center[2] - eye[2]};
    normalize(f);

    float up[3] = {up_vec[0], up_vec[1], up_vec[2]};
    normalize(up);

    float s[3];
    cross(f, up, s);
    normalize(s);

    float u[3];
    cross(s, f, u);

    float col_major[16] = {
        s[0], u[0], -f[0], 0.0f,
        s[1], u[1], -f[1], 0.0f,
        s[2], u[2], -f[2], 0.0f,
        -dot(s, eye), -dot(u, eye), dot(f, eye), 1.0f
    };

    std::array<float, 16> row_major{};
    for (int row = 0; row < 4; ++row) {
        for (int col = 0; col < 4; ++col) {
            row_major[row * 4 + col] = col_major[col * 4 + row];
        }
    }
    return row_major;
}

void update_camera_position(const AppState& state, float out_camera[3]);


void compute_camera_basis(const AppState& state, const float eye[3], float forward[3], float right[3], float up_cam[3]) {
    forward[0] = state.target[0] - eye[0];
    forward[1] = state.target[1] - eye[1];
    forward[2] = state.target[2] - eye[2];
    float forward_len = std::sqrt(forward[0] * forward[0] + forward[1] * forward[1] + forward[2] * forward[2]);
    ASSERT(forward_len > 0.0f, "Camera forward vector has zero length");
    forward[0] /= forward_len;
    forward[1] /= forward_len;
    forward[2] /= forward_len;

    const float world_up[3] = {0.0f, 1.0f, 0.0f};
    right[0] = forward[1] * world_up[2] - forward[2] * world_up[1];
    right[1] = forward[2] * world_up[0] - forward[0] * world_up[2];
    right[2] = forward[0] * world_up[1] - forward[1] * world_up[0];
    float right_len = std::sqrt(right[0] * right[0] + right[1] * right[1] + right[2] * right[2]);
    ASSERT(right_len > 0.0f, "Camera right vector has zero length");
    right[0] /= right_len;
    right[1] /= right_len;
    right[2] /= right_len;

    up_cam[0] = right[1] * forward[2] - right[2] * forward[1];
    up_cam[1] = right[2] * forward[0] - right[0] * forward[2];
    up_cam[2] = right[0] * forward[1] - right[1] * forward[0];
}

void compute_mouse_ray(const AppState& state, int mouse_x, int mouse_y, const float cam_pos[3], float out_dir[3]) {
    float forward[3];
    float right[3];
    float up_cam[3];
    compute_camera_basis(state, cam_pos, forward, right, up_cam);

    float aspect = static_cast<float>(state.width) / static_cast<float>(state.height);
    float tan_half_fov = std::tan(FOV * 0.5f * physics::PI_F / 180.0f);

    float ndc_x = (2.0f * static_cast<float>(mouse_x) / static_cast<float>(state.width)) - 1.0f;
    float ndc_y = 1.0f - (2.0f * static_cast<float>(mouse_y) / static_cast<float>(state.height));

    float dir_camera[3] = {
        ndc_x * aspect * tan_half_fov,
        ndc_y * tan_half_fov,
        -1.0f
    };
    float dir_length = std::sqrt(dir_camera[0] * dir_camera[0] + dir_camera[1] * dir_camera[1] + dir_camera[2] * dir_camera[2]);
    dir_camera[0] /= dir_length;
    dir_camera[1] /= dir_length;
    dir_camera[2] /= dir_length;

    out_dir[0] = dir_camera[0] * right[0] + dir_camera[1] * up_cam[0] - dir_camera[2] * forward[0];
    out_dir[1] = dir_camera[0] * right[1] + dir_camera[1] * up_cam[1] - dir_camera[2] * forward[1];
    out_dir[2] = dir_camera[0] * right[2] + dir_camera[1] * up_cam[2] - dir_camera[2] * forward[2];

    float len = std::sqrt(out_dir[0] * out_dir[0] + out_dir[1] * out_dir[1] + out_dir[2] * out_dir[2]);
    ASSERT(len > 0.0f, "Ray direction has zero length");
    out_dir[0] /= len;
    out_dir[1] /= len;
    out_dir[2] /= len;
}

bool ray_intersects_aabb(const float origin[3], const float dir[3], const float center[3], float half_extent, float& out_t) {
    float min_bounds[3] = {center[0] - half_extent, center[1] - half_extent, center[2] - half_extent};
    float max_bounds[3] = {center[0] + half_extent, center[1] + half_extent, center[2] + half_extent};

    float tmin = 0.0f;
    float tmax = std::numeric_limits<float>::max();

    for (int i = 0; i < 3; ++i) {
        if (std::abs(dir[i]) < 1e-6f) {
            if (origin[i] < min_bounds[i] || origin[i] > max_bounds[i]) {
                return false;
            }
        } else {
            float inv_d = 1.0f / dir[i];
            float t1 = (min_bounds[i] - origin[i]) * inv_d;
            float t2 = (max_bounds[i] - origin[i]) * inv_d;
            if (t1 > t2) std::swap(t1, t2);
            tmin = std::max(tmin, t1);
            tmax = std::min(tmax, t2);
            if (tmax < tmin) {
                return false;
            }
        }
    }

    out_t = tmin;
    return tmax >= 0.0f;
}

bool pick_cube(const AppState& state, int mouse_x, int mouse_y, float cam_pos[3], float hit_point[3]) {
    update_camera_position(state, cam_pos);
    float dir_world[3];
    compute_mouse_ray(state, mouse_x, mouse_y, cam_pos, dir_world);

    float t_hit = 0.0f;
    if (!ray_intersects_aabb(cam_pos, dir_world, state.cube.position, physics::CUBE_HALF_EXTENT, t_hit)) {
        return false;
    }
    hit_point[0] = cam_pos[0] + dir_world[0] * t_hit;
    hit_point[1] = cam_pos[1] + dir_world[1] * t_hit;
    hit_point[2] = cam_pos[2] + dir_world[2] * t_hit;
    return true;
}

void initialize_capture(AppState& state) {
    state.run_dir = create_run_directory();
    state.rgb_dir = state.run_dir / "rgb";
    state.depth_dir = state.run_dir / "depth";

    std::error_code ec;
    fs::create_directories(state.rgb_dir, ec);
    ASSERT(!ec || fs::exists(state.rgb_dir), "Failed to create rgb directory: " + state.rgb_dir.string());
    ec.clear();
    fs::create_directories(state.depth_dir, ec);
    ASSERT(!ec || fs::exists(state.depth_dir), "Failed to create depth directory: " + state.depth_dir.string());

    write_camera_parameters(state);
    write_blender_intrinsics(state);

    state.camera_matrix_file.open(state.run_dir / "camera_matrices.txt");
    ASSERT(state.camera_matrix_file.is_open(), "Failed to open camera_matrices.txt for writing");
    state.camera_matrix_file << "# frame_name eye_x eye_y eye_z T_cam2world_blender_row_major(16) view_yup_row_major(16)\n";
    state.camera_matrix_file << std::fixed << std::setprecision(6);

    state.cube_pose_file.open(state.run_dir / "cube_poses.txt");
    ASSERT(state.cube_pose_file.is_open(), "Failed to open cube_poses.txt for writing");
    state.cube_pose_file << "# frame_name px py pz qw qx qy qz T_cube2world_blender_row_major(16) T_cube2world_yup_row_major(16)\n";
    state.cube_pose_file << std::fixed << std::setprecision(6);
}

void simulate_physics(AppState& state, float dt) {
    if (state.dragging) {
        float cam_pos[3];
        update_camera_position(state, cam_pos);
        float ray_dir[3];
        compute_mouse_ray(state, state.input.mouse_x, state.input.mouse_y, cam_pos, ray_dir);

        float denom = physics_math::dot(state.drag_plane_normal, ray_dir);
        if (std::abs(denom) > physics::EPSILON) {
            float plane_vec[3] = {
                state.drag_plane_point[0] - cam_pos[0],
                state.drag_plane_point[1] - cam_pos[1],
                state.drag_plane_point[2] - cam_pos[2]
            };
            float t = physics_math::dot(plane_vec, state.drag_plane_normal) / denom;
            if (t > 0.0f) {
                float hit[3] = {
                    cam_pos[0] + ray_dir[0] * t,
                    cam_pos[1] + ray_dir[1] * t,
                    cam_pos[2] + ray_dir[2] * t
                };

                float forward_vec[3];
                float right_vec[3];
                float up_vec[3];
                compute_camera_basis(state, cam_pos, forward_vec, right_vec, up_vec);

                float to_plane[3] = {
                    state.drag_plane_point[0] - cam_pos[0],
                    state.drag_plane_point[1] - cam_pos[1],
                    state.drag_plane_point[2] - cam_pos[2]
                };
                float depth = physics_math::length(to_plane);
                if (depth < 0.1f) {
                    depth = 0.1f;
                }

                float pixel_to_world = 2.0f * depth * std::tan(FOV * 0.5f * physics::PI_F / 180.0f) / static_cast<float>(state.height);
                float dy_pixels = static_cast<float>(state.input.mouse_y - state.last_mouse_y);
                float forward_delta = -dy_pixels * pixel_to_world * FORWARD_DRAG_FACTOR;
                hit[0] += forward_vec[0] * forward_delta;
                hit[1] += forward_vec[1] * forward_delta;
                hit[2] += forward_vec[2] * forward_delta;

                float dt_safe = std::max(dt, 1e-4f);
                if (state.has_drag_last_pos) {
                    float new_vx = (hit[0] - state.last_drag_world_pos[0]) / dt_safe;
                    float new_vy = (hit[1] - state.last_drag_world_pos[1]) / dt_safe;
                    float new_vz = (hit[2] - state.last_drag_world_pos[2]) / dt_safe;
                    float new_velocity[3] = {
                        new_vx * DRAG_THROW_STRENGTH,
                        new_vy * DRAG_THROW_STRENGTH,
                        new_vz * DRAG_THROW_STRENGTH
                    };
                    physics::teleport_cube(state.cube, hit, new_velocity);
                } else {
                    const float zero_velocity[3] = {0.0f, 0.0f, 0.0f};
                    physics::teleport_cube(state.cube, hit, zero_velocity);
                }
                physics_math::copy(hit, state.last_drag_world_pos);
                physics_math::copy(hit, state.drag_plane_point);
                state.has_drag_last_pos = true;
            }
        }
        return;
    }

    state.has_drag_last_pos = false;
    physics::step_cube(state.physics, state.cube, dt);
}

void draw_ground_grid() {
    const int grid_extent = 20;
    const float spacing = 1.0f;
    const float size = grid_extent * spacing;

    glBegin(GL_LINES);
    for (int i = -grid_extent; i <= grid_extent; ++i) {
        if (i == 0) {
            glColor3f(0.36f, 0.62f, 0.86f);
        } else {
            glColor3f(0.28f, 0.32f, 0.38f);
        }
        float offset = i * spacing;
        glVertex3f(offset, -0.5f, -size);
        glVertex3f(offset, -0.5f, size);
        glVertex3f(-size, -0.5f, offset);
        glVertex3f(size, -0.5f, offset);
    }
    glEnd();
}

void draw_cube(const float position[3], const float orientation[4]) {
    glPushMatrix();
    glTranslatef(position[0], position[1], position[2]);
    float rot[16];
    physics::quaternion_to_matrix(orientation, rot);
    glMultMatrixf(rot);

    glBegin(GL_QUADS);

    glColor3f(0.8f, 0.1f, 0.1f);
    glVertex3f(-0.5f, -0.5f, 0.5f);
    glVertex3f(0.5f, -0.5f, 0.5f);
    glVertex3f(0.5f, 0.5f, 0.5f);
    glVertex3f(-0.5f, 0.5f, 0.5f);

    glColor3f(0.8f, 0.3f, 0.1f);
    glVertex3f(-0.5f, -0.5f, -0.5f);
    glVertex3f(-0.5f, 0.5f, -0.5f);
    glVertex3f(0.5f, 0.5f, -0.5f);
    glVertex3f(0.5f, -0.5f, -0.5f);

    glColor3f(0.1f, 0.4f, 0.8f);
    glVertex3f(-0.5f, -0.5f, -0.5f);
    glVertex3f(-0.5f, -0.5f, 0.5f);
    glVertex3f(-0.5f, 0.5f, 0.5f);
    glVertex3f(-0.5f, 0.5f, -0.5f);

    glColor3f(0.1f, 0.6f, 0.8f);
    glVertex3f(0.5f, -0.5f, -0.5f);
    glVertex3f(0.5f, 0.5f, -0.5f);
    glVertex3f(0.5f, 0.5f, 0.5f);
    glVertex3f(0.5f, -0.5f, 0.5f);

    glColor3f(0.2f, 0.8f, 0.2f);
    glVertex3f(-0.5f, 0.5f, 0.5f);
    glVertex3f(0.5f, 0.5f, 0.5f);
    glVertex3f(0.5f, 0.5f, -0.5f);
    glVertex3f(-0.5f, 0.5f, -0.5f);

    glColor3f(0.6f, 0.6f, 0.1f);
    glVertex3f(-0.5f, -0.5f, -0.5f);
    glVertex3f(0.5f, -0.5f, -0.5f);
    glVertex3f(0.5f, -0.5f, 0.5f);
    glVertex3f(-0.5f, -0.5f, 0.5f);

    glEnd();
    glPopMatrix();
}

void record_frame(AppState& state, float camera_pos[3]) {
    const int width = state.width;
    const int height = state.height;

    std::vector<unsigned char> rgba(width * height * 4);
    std::vector<float> depth_raw(width * height);
    glReadPixels(0, 0, width, height, GL_RGBA, GL_UNSIGNED_BYTE, rgba.data());
    glReadPixels(0, 0, width, height, GL_DEPTH_COMPONENT, GL_FLOAT, depth_raw.data());

    std::vector<unsigned char> flipped_rgba(width * height * 4);
    std::vector<float> depth(width * height);

    for (int y = 0; y < height; ++y) {
        int src_y = height - 1 - y;
        std::memcpy(
            &flipped_rgba[y * width * 4],
            &rgba[src_y * width * 4],
            static_cast<size_t>(width) * 4
        );
        for (int x = 0; x < width; ++x) {
            depth[y * width + x] = depth_raw[src_y * width + x];
        }
    }

    std::ostringstream color_name;
    color_name << "frame_" << std::setw(5) << std::setfill('0') << state.frame_index << ".png";
    std::ostringstream depth_name;
    depth_name << "frame_" << std::setw(5) << std::setfill('0') << state.frame_index << ".exr";

    fs::path color_path = state.rgb_dir / color_name.str();
    fs::path depth_path = state.depth_dir / depth_name.str();

    unsigned int png_error = lodepng::encode(color_path.string(), flipped_rgba, width, height);
    ASSERT(png_error == 0, std::string("Failed to write color frame ") + color_path.string() + ": " + lodepng_error_text(png_error));

    write_exr(depth_path, width, height, depth);

    const float up[3] = {0.0f, 1.0f, 0.0f};
    auto view_matrix = compute_view_matrix(camera_pos, state.target, up);
    Mat4 T_blender = build_cam2world_blender(state, camera_pos);
    Mat4 cube_yup = build_cube2world_yup(state.cube);
    Mat4 cube_blender = convert_yup_to_blender(cube_yup);
    auto cube_quat_blender = quaternion_from_matrix_row_major(cube_blender);

    state.camera_matrix_file << "frame_" << std::setw(5) << std::setfill('0') << state.frame_index << ' '
                             << camera_pos[0] << ' ' << camera_pos[1] << ' ' << camera_pos[2] << ' ';

    for (int i = 0; i < 16; ++i) {
        state.camera_matrix_file << T_blender.m[i];
        if (i + 1 < 16) {
            state.camera_matrix_file << ' ';
        }
    }
    state.camera_matrix_file << ' ';

    for (size_t i = 0; i < view_matrix.size(); ++i) {
        state.camera_matrix_file << view_matrix[i];
        if (i + 1 < view_matrix.size()) {
            state.camera_matrix_file << ' ';
        }
    }
    state.camera_matrix_file << '\n';

    state.cube_pose_file << "frame_" << std::setw(5) << std::setfill('0') << state.frame_index << ' '
                         << cube_blender.m[3] << ' ' << cube_blender.m[7] << ' ' << cube_blender.m[11] << ' '
                         << cube_quat_blender[0] << ' ' << cube_quat_blender[1] << ' ' << cube_quat_blender[2] << ' ' << cube_quat_blender[3] << ' ';

    for (int i = 0; i < 16; ++i) {
        state.cube_pose_file << cube_blender.m[i];
        if (i + 1 < 16) {
            state.cube_pose_file << ' ';
        }
    }
    state.cube_pose_file << ' ';
    for (int i = 0; i < 16; ++i) {
        state.cube_pose_file << cube_yup.m[i];
        if (i + 1 < 16) {
            state.cube_pose_file << ' ';
        }
    }
    state.cube_pose_file << '\n';

    state.camera_matrix_file.flush();
    state.cube_pose_file.flush();

    ++state.frame_index;
}

void update_camera_position(const AppState& state, float out_camera[3]) {
    float yaw_rad = state.yaw * physics::PI_F / 180.0f;
    float pitch_rad = state.pitch * physics::PI_F / 180.0f;
    const float radius = CAMERA_DISTANCE;

    out_camera[0] = state.target[0] + radius * std::cos(pitch_rad) * std::sin(yaw_rad);
    out_camera[1] = state.target[1] + radius * std::sin(pitch_rad);
    out_camera[2] = state.target[2] + radius * std::cos(pitch_rad) * std::cos(yaw_rad);
}

int main(int argc, char** argv) {
    (void)argc;
    (void)argv;

    if (SDL_Init(SDL_INIT_VIDEO | SDL_INIT_TIMER) != 0) {
        std::cerr << "Failed to initialize SDL: " << SDL_GetError() << '\n';
        return 1;
    }

    SDL_GL_SetAttribute(SDL_GL_CONTEXT_MAJOR_VERSION, 2);
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_MINOR_VERSION, 1);
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_PROFILE_MASK, SDL_GL_CONTEXT_PROFILE_COMPATIBILITY);
    SDL_GL_SetAttribute(SDL_GL_DOUBLEBUFFER, 1);
    SDL_GL_SetAttribute(SDL_GL_DEPTH_SIZE, 24);
    SDL_GL_SetAttribute(SDL_GL_MULTISAMPLEBUFFERS, 1);
    SDL_GL_SetAttribute(SDL_GL_MULTISAMPLESAMPLES, 4);

    SDL_Window* window = SDL_CreateWindow(
        "HybridFireModel - Cube Scene",
        SDL_WINDOWPOS_CENTERED,
        SDL_WINDOWPOS_CENTERED,
        WINDOW_WIDTH,
        WINDOW_HEIGHT,
        SDL_WINDOW_OPENGL
    );

    if (!window) {
        std::cerr << "Failed to create SDL window: " << SDL_GetError() << '\n';
        SDL_Quit();
        return 1;
    }

    SDL_GLContext gl_context = SDL_GL_CreateContext(window);
    if (!gl_context) {
        std::cerr << "Failed to create OpenGL context: " << SDL_GetError() << '\n';
        SDL_DestroyWindow(window);
        SDL_Quit();
        return 1;
    }

    SDL_GL_SetSwapInterval(1);
    glEnable(GL_DEPTH_TEST);
    glEnable(GL_MULTISAMPLE);
    glClearColor(0.06f, 0.08f, 0.12f, 1.0f);

    AppState state;
    state.width = WINDOW_WIDTH;
    state.height = WINDOW_HEIGHT;
    physics::initialize_world(state.physics);
    physics::create_cube(state.physics, state.cube);
    apply_initial_cube_pose(state);

    initialize_capture(state);

    auto last_counter = SDL_GetPerformanceCounter();
    const double frequency = static_cast<double>(SDL_GetPerformanceFrequency());

    while (state.running) {
        SDL_Event event;
        while (SDL_PollEvent(&event)) {
            switch (event.type) {
            case SDL_QUIT:
                state.running = false;
                break;
            case SDL_KEYDOWN:
                if (event.key.keysym.sym == SDLK_ESCAPE) {
                    state.running = false;
                } else if (event.key.keysym.sym == SDLK_r) {
                    physics::reset_cube(state.physics, state.cube);
                    apply_initial_cube_pose(state);
                }
                break;
            case SDL_MOUSEBUTTONDOWN:
            case SDL_MOUSEBUTTONUP: {
                bool pressed = event.type == SDL_MOUSEBUTTONDOWN;
                if (event.button.button == SDL_BUTTON_LEFT) {
                    bool was_dragging = state.dragging;
                    state.input.mouse_left = pressed;
                    state.input.mouse_x = event.button.x;
                    state.input.mouse_y = event.button.y;
                    if (pressed) {
                        float cam_pos[3];
                        float hit_point[3];
                        bool hit = pick_cube(state, event.button.x, event.button.y, cam_pos, hit_point);
                        if (hit) {
                            state.dragging = true;
                            state.rotating = false;
                            float forward_vec[3];
                            float right_vec[3];
                            float up_vec[3];
                            compute_camera_basis(state, cam_pos, forward_vec, right_vec, up_vec);
                            physics_math::copy(forward_vec, state.drag_plane_normal);
                            physics_math::normalize(state.drag_plane_normal);
                            physics_math::copy(hit_point, state.drag_plane_point);
                            physics_math::copy(hit_point, state.last_drag_world_pos);
                            state.has_drag_last_pos = true;
                        } else {
                            state.dragging = false;
                            state.rotating = true;
                            state.has_drag_last_pos = false;
                        }
                        state.last_mouse_x = event.button.x;
                        state.last_mouse_y = event.button.y;
                    } else {
                        state.dragging = false;
                        state.rotating = false;
                        if (was_dragging && state.has_drag_last_pos) {
                            float r[3] = {
                                state.last_drag_world_pos[0] - state.cube.position[0],
                                state.last_drag_world_pos[1] - state.cube.position[1],
                                state.last_drag_world_pos[2] - state.cube.position[2]
                            };
                            float torque_impulse[3] = {
                                r[1] * state.cube.linear_velocity[2] - r[2] * state.cube.linear_velocity[1],
                                r[2] * state.cube.linear_velocity[0] - r[0] * state.cube.linear_velocity[2],
                                r[0] * state.cube.linear_velocity[1] - r[1] * state.cube.linear_velocity[0]
                            };
                            float scaled_impulse[3] = {
                                torque_impulse[0] * 0.5f,
                                torque_impulse[1] * 0.5f,
                                torque_impulse[2] * 0.5f
                            };
                            physics::apply_torque_impulse(state.cube, scaled_impulse);
                        }
                        state.has_drag_last_pos = false;
                    }
                } else if (event.button.button == SDL_BUTTON_RIGHT) {
                    state.input.mouse_right = pressed;
                } else if (event.button.button == SDL_BUTTON_MIDDLE) {
                    state.input.mouse_middle = pressed;
                }
                break;
            }
            case SDL_MOUSEMOTION:
                state.input.mouse_x = event.motion.x;
                state.input.mouse_y = event.motion.y;
                if (state.dragging) {
                    state.last_mouse_x = event.motion.x;
                    state.last_mouse_y = event.motion.y;
                }
                if (state.rotating || state.input.mouse_right || state.input.mouse_middle) {
                    state.yaw -= event.motion.xrel * MOUSE_SENSITIVITY;
                    state.pitch = std::clamp(
                        state.pitch + event.motion.yrel * MOUSE_SENSITIVITY,
                        -89.0f,
                        89.0f
                    );
                }
                break;
            default:
                break;
            }
        }

        auto current_counter = SDL_GetPerformanceCounter();
        double dt = static_cast<double>(current_counter - last_counter) / frequency;
        last_counter = current_counter;
        float dt_f = static_cast<float>(dt);

        if (!state.dragging && !state.rotating && !state.input.mouse_right && !state.input.mouse_middle) {
            state.yaw += CAMERA_AUTO_ROTATE_SPEED * dt_f;
            if (state.yaw >= 360.0f) {
                state.yaw -= 360.0f;
            } else if (state.yaw < 0.0f) {
                state.yaw += 360.0f;
            }
        }

        simulate_physics(state, dt_f);

        state.fps_timer += dt;
        state.fps_frame_count += 1;
        if (state.fps_timer >= 0.5) {
            if (state.fps_timer > 0.0) {
                state.fps_last = static_cast<double>(state.fps_frame_count) / state.fps_timer;
                std::ostringstream title;
                title << "HybridFireModel - Cube Scene ("
                      << std::fixed << std::setprecision(1) << state.fps_last << " FPS)";
                SDL_SetWindowTitle(window, title.str().c_str());
            }
            state.fps_timer = 0.0;
            state.fps_frame_count = 0;
        }

        glViewport(0, 0, state.width, state.height);
        glMatrixMode(GL_PROJECTION);
        glLoadIdentity();
        gluPerspective(FOV, static_cast<double>(state.width) / static_cast<double>(state.height), 0.1, 100.0);

        glMatrixMode(GL_MODELVIEW);
        glLoadIdentity();

        float camera_pos[3];
        update_camera_position(state, camera_pos);
        gluLookAt(
            camera_pos[0], camera_pos[1], camera_pos[2],
            state.target[0], state.target[1], state.target[2],
            0.0, 1.0, 0.0
        );

        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
        draw_ground_grid();
        draw_cube(state.cube.position, state.cube.orientation);

        glFinish();
        record_frame(state, camera_pos);

        SDL_GL_SwapWindow(window);
    }

    physics::destroy_cube(state.physics, state.cube);
    physics::shutdown_world(state.physics);

    if (state.camera_matrix_file.is_open()) {
        state.camera_matrix_file.close();
    }
    if (state.cube_pose_file.is_open()) {
        state.cube_pose_file.close();
    }
    SDL_GL_DeleteContext(gl_context);
    SDL_DestroyWindow(window);
    SDL_Quit();

    std::cout << "Capture saved to: " << state.run_dir << "\n";
    return 0;
}
