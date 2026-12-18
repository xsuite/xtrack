// copyright ############################### //
// This file is part of the Xtrack Package.  //
// Copyright (c) CERN, 2021.                 //
// ######################################### //

#ifndef XTRACK_LIMITPOLYGON_H
#define XTRACK_LIMITPOLYGON_H

#include "xtrack/headers/track.h"

#ifndef NO_LIMITPOLYGON_TRACK_LOCAL_PARTICLE

GPUFUN
void LimitPolygon_track_local_particle(LimitPolygonData el,
    LocalParticle* part0)
{
#ifdef XTRACK_TPSA_TRACK
    return;
#else

    if (LocalParticle_check_track_flag(part0, XS_FLAG_IGNORE_LOCAL_APERTURE)) {
        return;
    }

    int64_t N_edg = LimitPolygonData_len_x_vertices(el);

    // On CPU this will be used to short-circuit a positive check using
    // an inscribed circle:
    double inner_radius_sq = 0.0;

    #ifdef XO_CONTEXT_CPU
        // Compute `inner_radius_sq`
        int64_t origin_is_inside = 0;
        for (int64_t ii = 0; ii < N_edg; ii++) {
            int64_t const jj = ii == 0 ? N_edg - 1 : ii - 1;
            double const x0 = LimitPolygonData_get_x_vertices(el, ii);
            double const y0 = LimitPolygonData_get_y_vertices(el, ii);
            double const x1 = LimitPolygonData_get_x_vertices(el, jj);
            double const y1 = LimitPolygonData_get_y_vertices(el, jj);
            // Use the same ray-crossing test as for particle membership.
            if (((y0 > 0.0) != (y1 > 0.0))
                    && (0.0 < (x1 - x0) * (-y0) / (y1 - y0) + x0)) {
                origin_is_inside = !origin_is_inside;
            }
            double const dx = x1 - x0;
            double const dy = y1 - y0;
            double const seg_len_sq = dx * dx + dy * dy;
            double dist_sq;

            // Distance from the origin to this edge segment. Project the origin
            // onto the edge line, then clamp the projection to the finite segment.
            if (seg_len_sq > 0.0) {
                double t = -(x0 * dx + y0 * dy) / seg_len_sq;
                if (t < 0.0) {
                    t = 0.0;
                } else if (t > 1.0) {
                    t = 1.0;
                }
                double const x_proj = x0 + t * dx;
                double const y_proj = y0 + t * dy;
                dist_sq = x_proj * x_proj + y_proj * y_proj;
            } else {
                dist_sq = x0 * x0 + y0 * y0;
            }

            if (ii == 0 || dist_sq < inner_radius_sq) {
                inner_radius_sq = dist_sq;
            }
        }
        // The circle is inscribed only if its centre is inside the polygon.
        if (!origin_is_inside) {
            inner_radius_sq = 0.0;
        }
    #endif

    START_PER_PARTICLE_BLOCK(part0, part);
        double const x = LocalParticle_get_x(part);
        double const y = LocalParticle_get_y(part);

        if (x * x + y * y >= inner_radius_sq) {
            int64_t ii = 0;
            int64_t jj = N_edg - 1;
            int64_t is_alive = 0;
            while (ii < N_edg) {
                const double Vx_ii = LimitPolygonData_get_x_vertices(el, ii);
                const double Vx_jj = LimitPolygonData_get_x_vertices(el, jj);
                const double Vy_ii = LimitPolygonData_get_y_vertices(el, ii);
                const double Vy_jj = LimitPolygonData_get_y_vertices(el, jj);

                if (((Vy_ii > y) != (Vy_jj > y)) && (x < (Vx_jj - Vx_ii) * (y - Vy_ii) / (Vy_jj - Vy_ii) + Vx_ii)) {
                    is_alive = !is_alive;
                }
                jj = ii;
                ii++;
            }

            // I assume that if I am in the function it is because
            // the particle is alive
            if (!is_alive) {
                LocalParticle_set_state(part, XT_LOST_ON_APERTURE);
            }
        }
    END_PER_PARTICLE_BLOCK;
}
#endif

GPUKERN
void LimitPolygon_impact_point_and_normal(
    LimitPolygonData el,
    GPUGLMEM const double* x_in,
    GPUGLMEM const double* y_in,
    GPUGLMEM const double* z_in,
    GPUGLMEM const double* x_out,
    GPUGLMEM const double* y_out,
    GPUGLMEM const double* z_out,
    const int64_t n_impacts,
    GPUGLMEM double* x_inters,
    GPUGLMEM double* y_inters,
    GPUGLMEM double* z_inters,
    GPUGLMEM double* Nx_inters,
    GPUGLMEM double* Ny_inters,
    GPUGLMEM int64_t* i_found)
{

    double const tol = 1e-13;

    int64_t N_edg = LimitPolygonData_len_x_vertices(el);
    GPUGLMEM const double* Vx = LimitPolygonData_getp1_x_vertices(el, 0);
    GPUGLMEM const double* Vy = LimitPolygonData_getp1_y_vertices(el, 0);
    GPUGLMEM const double* Nx = LimitPolygonData_getp1_x_normal(el, 0);
    GPUGLMEM const double* Ny = LimitPolygonData_getp1_y_normal(el, 0);
    double resc_fac = LimitPolygonData_get_resc_fac(el);

    VECTORIZE_OVER(i_imp, n_impacts);
        double t_min_curr = 1.;
        int64_t i_found_curr = -1;
        double x_in_curr = x_in[i_imp];
        double y_in_curr = y_in[i_imp];
        double x_out_curr = x_out[i_imp];
        double y_out_curr = y_out[i_imp];

        for (int64_t ii = 0; ii < N_edg; ii++) {
            int64_t const ii_next = (ii + 1) % N_edg;
            double t_border;
            double t_ii;
            double const den = ((y_out_curr - y_in_curr) * (Vx[ii_next] - Vx[ii]) + (x_in_curr - x_out_curr) * (Vy[ii_next] - Vy[ii]));
            if (den == 0.) {
                // this is the case when the normal to the segment is perpendicular
                // to the edge; the case of overlapping the edge is not possible
                // (this would not allow Pin inside and Pout outside - a point on
                // the edge is considered outside), so the only case left is a segment
                // parallel to the edge => no intersection
                t_border = -2.;
            } else {
                t_border = ((y_out_curr - y_in_curr) * (x_in_curr - Vx[ii])
                               + (x_in_curr - x_out_curr) * (y_in_curr - Vy[ii]))
                    / den;
            }

            if (t_border >= 0. - tol && t_border <= 1. + tol) {
                t_ii = (Nx[ii] * (Vx[ii] - x_in_curr)
                           + Ny[ii] * (Vy[ii] - y_in_curr))
                    / (Nx[ii] * (x_out_curr - x_in_curr)
                        + Ny[ii] * (y_out_curr - y_in_curr));
                if (t_ii >= 0. - tol && t_ii < t_min_curr + tol) {
                    t_min_curr = t_ii;
                    i_found_curr = ii;
                }
            }
        }

        t_min_curr = resc_fac * t_min_curr;
        x_inters[i_imp] = t_min_curr * x_out_curr + (1. - t_min_curr) * x_in_curr;
        y_inters[i_imp] = t_min_curr * y_out_curr + (1. - t_min_curr) * y_in_curr;
        z_inters[i_imp] = 0;

        if (i_found_curr >= 0) {
            Nx_inters[i_imp] = Nx[i_found_curr];
            Ny_inters[i_imp] = Ny[i_found_curr];
        }
        i_found[i_imp] = i_found_curr;
    END_VECTORIZE;
#endif
}

#endif
