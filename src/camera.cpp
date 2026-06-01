#include "internal.h"

#include <algorithm>
#include <cmath>

namespace shower
{
    OrbitCamera::OrbitCamera()
        : yaw_(0.85f), pitch_(0.0f), distance_(3.0f), dragging_(false), last_x_(0.0f), last_y_(0.0f)
    {
    }

    void OrbitCamera::set_dragging(bool dragging)
    {
        dragging_ = dragging;
    }

    void OrbitCamera::handle_cursor_moved(float x, float y)
    {
        if (dragging_)
        {
            const float dx = x - last_x_;
            const float dy = y - last_y_;
            yaw_ += dx * 0.006f;
            pitch_ = std::clamp(pitch_ + dy * 0.006f, -1.35f, 1.35f);
        }

        last_x_ = x;
        last_y_ = y;
    }

    void OrbitCamera::handle_scroll(float delta)
    {
        const float zoom_factor = 1.0f - delta * 0.1f;
        distance_ = std::clamp(distance_ * zoom_factor, 1.4f, 10.0f);
    }

    void OrbitCamera::apply() const
    {
        const float target_x = 0.0f;
        const float target_y = shower::kHeight * 0.5f;
        const float target_z = 0.0f;

        const float cos_pitch = std::cos(pitch_);
        const float sin_pitch = std::sin(pitch_);
        const float cos_yaw = std::cos(yaw_);
        const float sin_yaw = std::sin(yaw_);

        const float eye_x = target_x + distance_ * cos_pitch * cos_yaw;
        const float eye_y = target_y + distance_ * sin_pitch;
        const float eye_z = target_z + distance_ * cos_pitch * sin_yaw;

        gluLookAt
        (
            eye_x,
            eye_y,
            eye_z,
            target_x,
            target_y,
            target_z,
            0.0,
            1.0,
            0.0
        );
    }
}
