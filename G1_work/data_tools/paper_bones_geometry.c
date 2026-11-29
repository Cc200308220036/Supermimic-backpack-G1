#include <mujoco/mujoco.h>
#include <string.h>

/* Distances and link origins in the flat-ground frame used by Appendix E. */
void paper_geometry(const mjModel *model, mjData *data, int count,
                    int root, int pelvis, int ground, const int *joints,
                    int foot_count, const int *feet, const double *poses,
                    const unsigned char *still, double *lowest, double *clearance) {
    for (int frame = 0; frame < count; ++frame, poses += 36) {
        memcpy(data->qpos + root, poses, 7 * sizeof(double));
        for (int j = 0; j < 29; ++j) {
            data->qpos[joints[j]] = poses[7 + j];
        }
        mj_kinematics(model, data);
        double z = data->xpos[3 * pelvis + 2];
        for (int body = 1; body < model->nbody; ++body) {
            double body_z = data->xpos[3 * body + 2];
            if (body_z < z) {
                z = body_z;
            }
        }
        lowest[frame] = z;
        clearance[frame] = 0.0;
        if (still[frame] && data->xmat[9 * pelvis + 8] >= 0.9) {
            double distance = 0.3;
            for (int i = 0; i < foot_count && distance > 0.02; ++i) {
                double d = mj_geomDistance(model, data, ground, feet[i], distance, NULL);
                if (d < distance) {
                    distance = d;
                }
            }
            clearance[frame] = distance;
        }
    }
}
