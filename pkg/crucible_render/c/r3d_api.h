#ifndef CRUCIBLE_R3D_API_H
#define CRUCIBLE_R3D_API_H

#include <stdint.h>
#include <stddef.h>

typedef struct R3dVertex {
    float px, py, pz;
    float nx, ny, nz;
    float u, v;
} R3dVertex;

// 128-byte aligned per-instance PBR + multi-physics state record
typedef struct R3dInstance {
    float model[16];          // Column-major 4x4 transform
    float albedo_metallic[4]; // r, g, b, metallic
    float pbr_params[4];      // roughness, clearcoat, anisotropy, pattern_scale_m
    float phys_state[4];      // temp_k, voltage_v, current_a, stress_ratio
    float meta[4];            // surface_kind_f32, signed_stress_sign, melt_fraction, flags
} R3dInstance;

// 48-byte billboard particle (fireball, smoke, spark, shockwave)
typedef struct R3dParticle {
    float px, py, pz, size_m;
    float kind_f32, age_frac, temp_k, pad;
} R3dParticle;

// Zero-restart live graphics & camera frame descriptor
typedef struct R3dFrameConfig {
    float view_proj[16];
    float inv_view_proj[16];
    float light_view_proj[16];
    float cam_pos[4];         // xyz, fov_rad
    float sun_dir[4];         // xyz (unit toward sun), intensity
    float cam_right[4];       // xyz camera basis right
    float cam_up[4];          // xyz camera basis up
    uint32_t out_width;
    uint32_t out_height;
    float render_scale;       // 0.5 .. 2.0
    uint32_t shadow_res;      // 512, 1024, 2048, 4096
    uint32_t msaa_samples;    // 1 or 4
    uint32_t procedural_detail; // 1..4 octaves
    uint32_t ssao_enabled;    // 0 or 1
    uint32_t bloom_enabled;   // 0 or 1
    float bloom_intensity;    // 0.0 .. 1.5
    float exposure;           // 0.3 .. 3.0
    float pcf_softness;       // 0.5 .. 3.0
    uint32_t overlay_mode;    // 0=PBR,1=Thermal,2=Elec,3=Stress,4=Aero,5=Blast,6=PcbXRay
    float overlay_blend;      // 0.0 .. 1.0
    float sim_time_s;
} R3dFrameConfig;

uint64_t crucible_r3d_create(void);
void     crucible_r3d_destroy(uint64_t handle);
void     crucible_r3d_clear_stl_meshes(uint64_t handle);
int32_t  crucible_r3d_upload_mesh(uint64_t handle, uint32_t mesh_slot,
                                  const R3dVertex *verts, size_t vert_count,
                                  const uint32_t *indices, size_t idx_count);
int32_t  crucible_r3d_render(uint64_t handle,
                             const R3dFrameConfig *cfg,
                             const R3dInstance *instances, size_t inst_count,
                             const uint32_t *inst_mesh_slots, size_t slot_count,
                             const R3dParticle *particles, size_t part_count,
                             uint8_t *out_rgba, size_t out_rgba_len);

#endif
