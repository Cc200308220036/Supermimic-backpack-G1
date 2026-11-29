#include <math.h>
#include <mujoco/mujoco.h>
#include <stddef.h>
#include <string.h>

/* Measure the compiled FS0 scene using the same forward-position and contact queries. */
void fs1_measure(const mjModel *model, mjData *data, int frames, int root,
                 const int *qpos_indices, const int *foot_ids, const int *foot_sides,
                 int ground, int bag, const double *poses, double *feet,
                 double *ground_depth, int *ground_frame, double *bag_depth, int *bag_frame) {
    for (int frame = 0; frame < frames; ++frame, poses += 36) {
        memcpy(data->qpos + root, poses, 7 * sizeof(double));
        for (int joint = 0; joint < 29; ++joint) {
            data->qpos[qpos_indices[joint]] = poses[7 + joint];
        }
        mj_fwdPosition(model, data);
        const double *plane = data->geom_xpos + 3 * ground;
        const double *rotation = data->geom_xmat + 9 * ground;
        double *foot = feet + 2 * frame;
        foot[0] = foot[1] = INFINITY;
        for (int i = 0; i < 14; ++i) {
            int geom = foot_ids[i];
            const double *center = data->geom_xpos + 3 * geom;
            const double *axis = data->geom_xmat + 9 * geom;
            const double *size = model->geom_size + 3 * geom;
            double height = 0, alignment = 0;
            for (int j = 0; j < 3; ++j) {
                height += (center[j] - plane[j]) * rotation[3 * j + 2];
                alignment += axis[3 * j + 2] * rotation[3 * j + 2];
            }
            int side = foot_sides[i];
            foot[side] = fmin(foot[side], height - fabs(alignment) * size[1] - size[0]);
        }
        for (int i = 0; i < data->ncon; ++i) {
            const mjContact *contact = data->contact + i;
            int a = contact->geom[0], b = contact->geom[1];
            double depth = -contact->dist;
            if (depth <= 0 || a < 0 || b < 0) {
                continue;
            }
            if (a == bag || b == bag) {
                int other = a == bag ? b : a;
                if (depth > bag_depth[other]) {
                    bag_depth[other] = depth;
                    bag_frame[other] = frame;
                }
            }
            if (a == ground || b == ground) {
                int other = a == ground ? b : a;
                int is_foot = 0;
                for (int j = 0; j < 14; ++j) {
                    is_foot |= foot_ids[j] == other;
                }
                if (!is_foot && depth > ground_depth[other]) {
                    ground_depth[other] = depth;
                    ground_frame[other] = frame;
                }
            }
        }
    }
}

