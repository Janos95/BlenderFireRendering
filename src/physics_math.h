#pragma once

#include <cmath>

namespace physics_math {

inline float dot(const float a[3], const float b[3]) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

inline void cross(const float a[3], const float b[3], float out[3]) {
    out[0] = a[1] * b[2] - a[2] * b[1];
    out[1] = a[2] * b[0] - a[0] * b[2];
    out[2] = a[0] * b[1] - a[1] * b[0];
}

inline float length(const float v[3]) {
    return std::sqrt(dot(v, v));
}

inline void normalize(float v[3], float epsilon = 1e-6f) {
    float len = length(v);
    if (len > epsilon) {
        v[0] /= len;
        v[1] /= len;
        v[2] /= len;
    }
}

inline void add_scaled(float a[3], const float b[3], float scale) {
    a[0] += b[0] * scale;
    a[1] += b[1] * scale;
    a[2] += b[2] * scale;
}

inline void scale_copy(const float v[3], float scale, float out[3]) {
    out[0] = v[0] * scale;
    out[1] = v[1] * scale;
    out[2] = v[2] * scale;
}

inline void subtract(const float a[3], const float b[3], float out[3]) {
    out[0] = a[0] - b[0];
    out[1] = a[1] - b[1];
    out[2] = a[2] - b[2];
}

inline void copy(const float src[3], float dst[3]) {
    dst[0] = src[0];
    dst[1] = src[1];
    dst[2] = src[2];
}

inline void zero(float v[3]) {
    v[0] = 0.0f;
    v[1] = 0.0f;
    v[2] = 0.0f;
}

inline float length_squared(const float v[3]) {
    return dot(v, v);
}

} // namespace physics_math

