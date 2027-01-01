#include "r3d_api.h"
#include "shaders_pbr.wgsl.h"

#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <math.h>
#include <stdbool.h>

#if defined(__has_include) && __has_include(<webgpu/webgpu.h>) && __has_include(<webgpu/wgpu.h>)
#define CRUCIBLE_HAS_WGPU 1
#include <webgpu/webgpu.h>
#include <webgpu/wgpu.h>
#else
#define CRUCIBLE_HAS_WGPU 0
#endif

#if CRUCIBLE_HAS_WGPU

#define R3D_MAX_MESHES 128

typedef struct FrameUniformGpu {
    float view_proj[16];
    float inv_view_proj[16];
    float light_view_proj[16];
    float cam_pos[4];
    float sun_dir[4];
    float cam_right[4];
    float cam_up[4];
    float params0[4];
    float params1[4];
    float params2[4];
} FrameUniformGpu;

typedef struct PostUniformGpu {
    float exposure;
    float bloom_intensity;
    float inv_w;
    float inv_h;
} PostUniformGpu;

typedef struct MeshSlot {
    WGPUBuffer vbuf;
    WGPUBuffer ibuf;
    uint32_t idx_count;
} MeshSlot;

typedef struct R3dCtx {
    WGPUInstance instance;
    WGPUAdapter adapter;
    WGPUDevice device;
    WGPUQueue queue;

    WGPUShaderModule pbr_mod;
    WGPUShaderModule post_mod;
    WGPUBindGroupLayout shadow_bgl;
    WGPUPipelineLayout shadow_pl;
    WGPUBindGroupLayout main_bgl;
    WGPUPipelineLayout main_pl;
    WGPUBindGroupLayout post_bgl;
    WGPUPipelineLayout post_pl;

    WGPURenderPipeline shadow_pso;
    WGPURenderPipeline sky_pso;
    WGPURenderPipeline pbr_pso;
    WGPURenderPipeline particle_alpha_pso;
    WGPURenderPipeline particle_add_pso;
    WGPURenderPipeline post_pso;
    uint32_t pso_msaa;

    WGPUSampler shadow_samp;
    WGPUSampler linear_samp;

    WGPUBuffer frame_ubuf;
    WGPUBuffer post_ubuf;
    WGPUBuffer inst_buf;
    size_t inst_cap;
    WGPUBuffer part_buf;
    size_t part_cap;
    R3dParticle *part_tmp;
    size_t part_tmp_cap;

    // Shadow target
    WGPUTexture shadow_tex;
    WGPUTextureView shadow_view;
    uint32_t cur_shadow_res;

    // Internal HDR target (scaled by render_scale)
    WGPUTexture hdr_msaa_tex;
    WGPUTextureView hdr_msaa_view;
    WGPUTexture hdr_resolve_tex;
    WGPUTextureView hdr_resolve_view;
    WGPUTexture depth_tex;
    WGPUTextureView depth_view;
    uint32_t cur_int_w;
    uint32_t cur_int_h;
    uint32_t cur_msaa;

    // Output RGBA8 target (out_width x out_height) + staging readback buffer
    WGPUTexture out_tex;
    WGPUTextureView out_view;
    WGPUBuffer readback_buf;
    size_t readback_cap;
    uint32_t cur_out_w;
    uint32_t cur_out_h;

    WGPUBindGroup shadow_bg;
    WGPUBindGroup main_bg;
    WGPUBindGroup post_bg;
    uint32_t bg_dirty;

    MeshSlot meshes[R3D_MAX_MESHES];
} R3dCtx;

static WGPUStringView sv_cstr(const char *s) {
    WGPUStringView v = { s, s ? strlen(s) : 0 };
    return v;
}

typedef struct AdapterWait { WGPUAdapter adapter; bool done; } AdapterWait;
static void on_adapter(WGPURequestAdapterStatus st, WGPUAdapter a, WGPUStringView msg, void *u1, void *u2) {
    (void)msg; (void)u2;
    AdapterWait *w = (AdapterWait *)u1;
    if (st == WGPURequestAdapterStatus_Success) w->adapter = a;
    w->done = true;
}

typedef struct DeviceWait { WGPUDevice device; bool done; } DeviceWait;
static void on_device(WGPURequestDeviceStatus st, WGPUDevice d, WGPUStringView msg, void *u1, void *u2) {
    (void)msg; (void)u2;
    DeviceWait *w = (DeviceWait *)u1;
    if (st == WGPURequestDeviceStatus_Success) w->device = d;
    w->done = true;
}

typedef struct MapWait { WGPUMapAsyncStatus st; bool done; } MapWait;
static void on_map(WGPUMapAsyncStatus st, WGPUStringView msg, void *u1, void *u2) {
    (void)msg; (void)u2;
    MapWait *w = (MapWait *)u1;
    w->st = st;
    w->done = true;
}

static WGPUShaderModule create_wgsl_module(WGPUDevice dev, const char *code, const char *label) {
    WGPUShaderSourceWGSL src = WGPU_SHADER_SOURCE_WGSL_INIT;
    src.code = sv_cstr(code);
    WGPUShaderModuleDescriptor desc = WGPU_SHADER_MODULE_DESCRIPTOR_INIT;
    desc.label = sv_cstr(label);
    desc.nextInChain = &src.chain;
    return wgpuDeviceCreateShaderModule(dev, &desc);
}

static bool rebuild_color_pipelines(R3dCtx *ctx, uint32_t msaa) {
    if (ctx->sky_pso) { wgpuRenderPipelineRelease(ctx->sky_pso); ctx->sky_pso = NULL; }
    if (ctx->pbr_pso) { wgpuRenderPipelineRelease(ctx->pbr_pso); ctx->pbr_pso = NULL; }
    if (ctx->particle_alpha_pso) { wgpuRenderPipelineRelease(ctx->particle_alpha_pso); ctx->particle_alpha_pso = NULL; }
    if (ctx->particle_add_pso) { wgpuRenderPipelineRelease(ctx->particle_add_pso); ctx->particle_add_pso = NULL; }

    WGPUColorTargetState hdr_target = WGPU_COLOR_TARGET_STATE_INIT;
    hdr_target.format = WGPUTextureFormat_RGBA16Float;
    hdr_target.writeMask = WGPUColorWriteMask_All;

    // 1. Sky Dome pipeline (depth write disabled, depth compare <=)
    {
        WGPUFragmentState fs = WGPU_FRAGMENT_STATE_INIT;
        fs.module = ctx->pbr_mod;
        fs.entryPoint = sv_cstr("sky_fs");
        fs.targetCount = 1;
        fs.targets = &hdr_target;

        WGPUDepthStencilState ds = WGPU_DEPTH_STENCIL_STATE_INIT;
        ds.format = WGPUTextureFormat_Depth32Float;
        ds.depthWriteEnabled = WGPUOptionalBool_False;
        ds.depthCompare = WGPUCompareFunction_LessEqual;

        WGPURenderPipelineDescriptor pd = WGPU_RENDER_PIPELINE_DESCRIPTOR_INIT;
        pd.label = sv_cstr("crucible_sky_pso");
        pd.layout = ctx->main_pl;
        pd.vertex.module = ctx->pbr_mod;
        pd.vertex.entryPoint = sv_cstr("sky_vs");
        pd.primitive.topology = WGPUPrimitiveTopology_TriangleList;
        pd.primitive.cullMode = WGPUCullMode_None;
        pd.multisample.count = msaa;
        pd.multisample.mask = 0xFFFFFFFFu;
        pd.depthStencil = &ds;
        pd.fragment = &fs;
        ctx->sky_pso = wgpuDeviceCreateRenderPipeline(ctx->device, &pd);
    }

    // 2. PBR Geometry pipeline
    {
        WGPUVertexAttribute attrs[3] = {0};
        attrs[0].format = WGPUVertexFormat_Float32x3; attrs[0].offset = 0;  attrs[0].shaderLocation = 0;
        attrs[1].format = WGPUVertexFormat_Float32x3; attrs[1].offset = 12; attrs[1].shaderLocation = 1;
        attrs[2].format = WGPUVertexFormat_Float32x2; attrs[2].offset = 24; attrs[2].shaderLocation = 2;

        WGPUVertexBufferLayout vbl = WGPU_VERTEX_BUFFER_LAYOUT_INIT;
        vbl.arrayStride = sizeof(R3dVertex);
        vbl.stepMode = WGPUVertexStepMode_Vertex;
        vbl.attributeCount = 3;
        vbl.attributes = attrs;

        WGPUFragmentState fs = WGPU_FRAGMENT_STATE_INIT;
        fs.module = ctx->pbr_mod;
        fs.entryPoint = sv_cstr("pbr_fs");
        fs.targetCount = 1;
        fs.targets = &hdr_target;

        WGPUDepthStencilState ds = WGPU_DEPTH_STENCIL_STATE_INIT;
        ds.format = WGPUTextureFormat_Depth32Float;
        ds.depthWriteEnabled = WGPUOptionalBool_True;
        ds.depthCompare = WGPUCompareFunction_Less;

        WGPURenderPipelineDescriptor pd = WGPU_RENDER_PIPELINE_DESCRIPTOR_INIT;
        pd.label = sv_cstr("crucible_pbr_pso");
        pd.layout = ctx->main_pl;
        pd.vertex.module = ctx->pbr_mod;
        pd.vertex.entryPoint = sv_cstr("pbr_vs");
        pd.vertex.bufferCount = 1;
        pd.vertex.buffers = &vbl;
        pd.primitive.topology = WGPUPrimitiveTopology_TriangleList;
        pd.primitive.cullMode = WGPUCullMode_None;
        pd.multisample.count = msaa;
        pd.multisample.mask = 0xFFFFFFFFu;
        pd.depthStencil = &ds;
        pd.fragment = &fs;
        ctx->pbr_pso = wgpuDeviceCreateRenderPipeline(ctx->device, &pd);
    }

    // 3a. Alpha-blended particle pipeline (back-to-front smoke & airflow)
    {
        WGPUBlendState blend = WGPU_BLEND_STATE_INIT;
        blend.color.operation = WGPUBlendOperation_Add;
        blend.color.srcFactor = WGPUBlendFactor_SrcAlpha;
        blend.color.dstFactor = WGPUBlendFactor_OneMinusSrcAlpha;
        blend.alpha.operation = WGPUBlendOperation_Add;
        blend.alpha.srcFactor = WGPUBlendFactor_One;
        blend.alpha.dstFactor = WGPUBlendFactor_OneMinusSrcAlpha;

        WGPUColorTargetState pt_target = WGPU_COLOR_TARGET_STATE_INIT;
        pt_target.format = WGPUTextureFormat_RGBA16Float;
        pt_target.blend = &blend;
        pt_target.writeMask = WGPUColorWriteMask_All;

        WGPUFragmentState fs = WGPU_FRAGMENT_STATE_INIT;
        fs.module = ctx->pbr_mod;
        fs.entryPoint = sv_cstr("particle_alpha_fs");
        fs.targetCount = 1;
        fs.targets = &pt_target;

        WGPUDepthStencilState ds = WGPU_DEPTH_STENCIL_STATE_INIT;
        ds.format = WGPUTextureFormat_Depth32Float;
        ds.depthWriteEnabled = WGPUOptionalBool_False;
        ds.depthCompare = WGPUCompareFunction_Less;

        WGPURenderPipelineDescriptor pd = WGPU_RENDER_PIPELINE_DESCRIPTOR_INIT;
        pd.label = sv_cstr("crucible_particle_alpha_pso");
        pd.layout = ctx->main_pl;
        pd.vertex.module = ctx->pbr_mod;
        pd.vertex.entryPoint = sv_cstr("particle_vs");
        pd.primitive.topology = WGPUPrimitiveTopology_TriangleList;
        pd.primitive.cullMode = WGPUCullMode_None;
        pd.multisample.count = msaa;
        pd.multisample.mask = 0xFFFFFFFFu;
        pd.depthStencil = &ds;
        pd.fragment = &fs;
        ctx->particle_alpha_pso = wgpuDeviceCreateRenderPipeline(ctx->device, &pd);
    }

    // 3b. Additive HDR particle pipeline (fireballs, sparks, shockwaves)
    {
        WGPUBlendState blend = WGPU_BLEND_STATE_INIT;
        blend.color.operation = WGPUBlendOperation_Add;
        blend.color.srcFactor = WGPUBlendFactor_One;
        blend.color.dstFactor = WGPUBlendFactor_One;
        blend.alpha.operation = WGPUBlendOperation_Add;
        blend.alpha.srcFactor = WGPUBlendFactor_One;
        blend.alpha.dstFactor = WGPUBlendFactor_One;

        WGPUColorTargetState pt_target = WGPU_COLOR_TARGET_STATE_INIT;
        pt_target.format = WGPUTextureFormat_RGBA16Float;
        pt_target.blend = &blend;
        pt_target.writeMask = WGPUColorWriteMask_All;

        WGPUFragmentState fs = WGPU_FRAGMENT_STATE_INIT;
        fs.module = ctx->pbr_mod;
        fs.entryPoint = sv_cstr("particle_add_fs");
        fs.targetCount = 1;
        fs.targets = &pt_target;

        WGPUDepthStencilState ds = WGPU_DEPTH_STENCIL_STATE_INIT;
        ds.format = WGPUTextureFormat_Depth32Float;
        ds.depthWriteEnabled = WGPUOptionalBool_False;
        ds.depthCompare = WGPUCompareFunction_Less;

        WGPURenderPipelineDescriptor pd = WGPU_RENDER_PIPELINE_DESCRIPTOR_INIT;
        pd.label = sv_cstr("crucible_particle_add_pso");
        pd.layout = ctx->main_pl;
        pd.vertex.module = ctx->pbr_mod;
        pd.vertex.entryPoint = sv_cstr("particle_vs");
        pd.primitive.topology = WGPUPrimitiveTopology_TriangleList;
        pd.primitive.cullMode = WGPUCullMode_None;
        pd.multisample.count = msaa;
        pd.multisample.mask = 0xFFFFFFFFu;
        pd.depthStencil = &ds;
        pd.fragment = &fs;
        ctx->particle_add_pso = wgpuDeviceCreateRenderPipeline(ctx->device, &pd);
    }

    ctx->pso_msaa = msaa;
    return ctx->sky_pso && ctx->pbr_pso && ctx->particle_alpha_pso && ctx->particle_add_pso;
}

static void ensure_shadow_target(R3dCtx *ctx, uint32_t res) {
    if (res < 256) res = 256;
    if (res > 4096) res = 4096;
    if (ctx->shadow_tex && ctx->cur_shadow_res == res) return;
    if (ctx->shadow_view) { wgpuTextureViewRelease(ctx->shadow_view); ctx->shadow_view = NULL; }
    if (ctx->shadow_tex) { wgpuTextureRelease(ctx->shadow_tex); ctx->shadow_tex = NULL; }

    WGPUTextureDescriptor td = WGPU_TEXTURE_DESCRIPTOR_INIT;
    td.label = sv_cstr("crucible_shadow_tex");
    td.usage = WGPUTextureUsage_RenderAttachment | WGPUTextureUsage_TextureBinding;
    td.dimension = WGPUTextureDimension_2D;
    td.size.width = res;
    td.size.height = res;
    td.size.depthOrArrayLayers = 1;
    td.format = WGPUTextureFormat_Depth32Float;
    td.mipLevelCount = 1;
    td.sampleCount = 1;
    ctx->shadow_tex = wgpuDeviceCreateTexture(ctx->device, &td);
    ctx->shadow_view = wgpuTextureCreateView(ctx->shadow_tex, NULL);
    ctx->cur_shadow_res = res;
    ctx->bg_dirty = 1;
}

static void ensure_hdr_targets(R3dCtx *ctx, uint32_t w, uint32_t h, uint32_t msaa) {
    if (w < 16) w = 16;
    if (h < 16) h = 16;
    if (w > 4096) w = 4096;
    if (h > 4096) h = 4096;
    if (msaa != 4) msaa = 1;
    if (ctx->hdr_resolve_tex && ctx->cur_int_w == w && ctx->cur_int_h == h && ctx->cur_msaa == msaa) return;

    if (ctx->hdr_msaa_view) { wgpuTextureViewRelease(ctx->hdr_msaa_view); ctx->hdr_msaa_view = NULL; }
    if (ctx->hdr_msaa_tex) { wgpuTextureRelease(ctx->hdr_msaa_tex); ctx->hdr_msaa_tex = NULL; }
    if (ctx->hdr_resolve_view) { wgpuTextureViewRelease(ctx->hdr_resolve_view); ctx->hdr_resolve_view = NULL; }
    if (ctx->hdr_resolve_tex) { wgpuTextureRelease(ctx->hdr_resolve_tex); ctx->hdr_resolve_tex = NULL; }
    if (ctx->depth_view) { wgpuTextureViewRelease(ctx->depth_view); ctx->depth_view = NULL; }
    if (ctx->depth_tex) { wgpuTextureRelease(ctx->depth_tex); ctx->depth_tex = NULL; }

    WGPUTextureDescriptor td = WGPU_TEXTURE_DESCRIPTOR_INIT;
    td.dimension = WGPUTextureDimension_2D;
    td.size.width = w;
    td.size.height = h;
    td.size.depthOrArrayLayers = 1;
    td.mipLevelCount = 1;

    td.label = sv_cstr("crucible_hdr_resolve");
    td.format = WGPUTextureFormat_RGBA16Float;
    td.usage = WGPUTextureUsage_RenderAttachment | WGPUTextureUsage_TextureBinding;
    td.sampleCount = 1;
    ctx->hdr_resolve_tex = wgpuDeviceCreateTexture(ctx->device, &td);
    ctx->hdr_resolve_view = wgpuTextureCreateView(ctx->hdr_resolve_tex, NULL);

    if (msaa > 1) {
        td.label = sv_cstr("crucible_hdr_msaa");
        td.usage = WGPUTextureUsage_RenderAttachment;
        td.sampleCount = msaa;
        ctx->hdr_msaa_tex = wgpuDeviceCreateTexture(ctx->device, &td);
        ctx->hdr_msaa_view = wgpuTextureCreateView(ctx->hdr_msaa_tex, NULL);
    }

    td.label = sv_cstr("crucible_depth");
    td.format = WGPUTextureFormat_Depth32Float;
    td.usage = WGPUTextureUsage_RenderAttachment;
    td.sampleCount = msaa;
    ctx->depth_tex = wgpuDeviceCreateTexture(ctx->device, &td);
    ctx->depth_view = wgpuTextureCreateView(ctx->depth_tex, NULL);

    ctx->cur_int_w = w;
    ctx->cur_int_h = h;
    ctx->cur_msaa = msaa;
    ctx->bg_dirty = 1;
    if (ctx->pso_msaa != msaa) rebuild_color_pipelines(ctx, msaa);
}

static void ensure_out_target(R3dCtx *ctx, uint32_t w, uint32_t h) {
    if (w < 16) w = 16;
    if (h < 16) h = 16;
    uint32_t bpr = ((w * 4u) + 255u) & ~255u;
    size_t needed = (size_t)bpr * (size_t)h;
    if (ctx->out_tex && ctx->cur_out_w == w && ctx->cur_out_h == h && ctx->readback_cap >= needed) return;

    if (ctx->out_view) { wgpuTextureViewRelease(ctx->out_view); ctx->out_view = NULL; }
    if (ctx->out_tex) { wgpuTextureRelease(ctx->out_tex); ctx->out_tex = NULL; }
    if (ctx->readback_buf) { wgpuBufferRelease(ctx->readback_buf); ctx->readback_buf = NULL; ctx->readback_cap = 0; }

    WGPUTextureDescriptor td = WGPU_TEXTURE_DESCRIPTOR_INIT;
    td.label = sv_cstr("crucible_out_rgba");
    td.usage = WGPUTextureUsage_RenderAttachment | WGPUTextureUsage_CopySrc;
    td.dimension = WGPUTextureDimension_2D;
    td.size.width = w;
    td.size.height = h;
    td.size.depthOrArrayLayers = 1;
    td.format = WGPUTextureFormat_RGBA8Unorm;
    td.mipLevelCount = 1;
    td.sampleCount = 1;
    ctx->out_tex = wgpuDeviceCreateTexture(ctx->device, &td);
    ctx->out_view = wgpuTextureCreateView(ctx->out_tex, NULL);

    WGPUBufferDescriptor bd = WGPU_BUFFER_DESCRIPTOR_INIT;
    bd.label = sv_cstr("crucible_readback");
    bd.usage = WGPUBufferUsage_CopyDst | WGPUBufferUsage_MapRead;
    bd.size = needed;
    ctx->readback_buf = wgpuDeviceCreateBuffer(ctx->device, &bd);
    ctx->readback_cap = needed;
    ctx->cur_out_w = w;
    ctx->cur_out_h = h;
}

static bool ensure_storage_buf(WGPUDevice dev, WGPUBuffer *buf, size_t *cap, size_t needed, const char *label) {
    if (needed < 256) needed = 256;
    if (*buf && *cap >= needed) return false;
    if (*buf) wgpuBufferRelease(*buf);
    size_t alloc = needed < 4096 ? 4096 : needed * 2;
    WGPUBufferDescriptor bd = WGPU_BUFFER_DESCRIPTOR_INIT;
    bd.label = sv_cstr(label);
    bd.usage = WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst;
    bd.size = alloc;
    *buf = wgpuDeviceCreateBuffer(dev, &bd);
    *cap = alloc;
    return true;
}

uint64_t crucible_r3d_create(void) {
    R3dCtx *ctx = (R3dCtx *)calloc(1, sizeof(R3dCtx));
    if (!ctx) return 0;

    WGPUInstanceDescriptor idesc = WGPU_INSTANCE_DESCRIPTOR_INIT;
    ctx->instance = wgpuCreateInstance(&idesc);
    if (!ctx->instance) { free(ctx); return 0; }

    AdapterWait aw = {0};
    WGPURequestAdapterOptions aopt = WGPU_REQUEST_ADAPTER_OPTIONS_INIT;
    aopt.powerPreference = WGPUPowerPreference_HighPerformance;
    WGPURequestAdapterCallbackInfo acb = WGPU_REQUEST_ADAPTER_CALLBACK_INFO_INIT;
    acb.mode = WGPUCallbackMode_AllowSpontaneous;
    acb.callback = on_adapter;
    acb.userdata1 = &aw;
    wgpuInstanceRequestAdapter(ctx->instance, &aopt, acb);
    if (!aw.adapter) {
        aopt.forceFallbackAdapter = true;
        wgpuInstanceRequestAdapter(ctx->instance, &aopt, acb);
    }
    if (!aw.adapter) { crucible_r3d_destroy((uint64_t)(uintptr_t)ctx); return 0; }
    ctx->adapter = aw.adapter;

    DeviceWait dw = {0};
    WGPUDeviceDescriptor ddesc = WGPU_DEVICE_DESCRIPTOR_INIT;
    ddesc.label = sv_cstr("crucible_r3d_device");
    WGPURequestDeviceCallbackInfo dcb = WGPU_REQUEST_DEVICE_CALLBACK_INFO_INIT;
    dcb.mode = WGPUCallbackMode_AllowSpontaneous;
    dcb.callback = on_device;
    dcb.userdata1 = &dw;
    wgpuAdapterRequestDevice(ctx->adapter, &ddesc, dcb);
    if (!dw.device) { crucible_r3d_destroy((uint64_t)(uintptr_t)ctx); return 0; }
    ctx->device = dw.device;
    ctx->queue = wgpuDeviceGetQueue(ctx->device);

    ctx->pbr_mod = create_wgsl_module(ctx->device, CRUCIBLE_PBR_WGSL, "crucible_pbr_wgsl");
    ctx->post_mod = create_wgsl_module(ctx->device, CRUCIBLE_POST_WGSL, "crucible_post_wgsl");
    if (!ctx->pbr_mod || !ctx->post_mod) { crucible_r3d_destroy((uint64_t)(uintptr_t)ctx); return 0; }

    // Main bind group layout: 0=FrameUniform, 1=Instances, 2=ShadowTex, 3=ShadowSamp, 4=Particles
    WGPUBindGroupLayoutEntry entries[5];
    for (int i = 0; i < 5; i++) { entries[i] = (WGPUBindGroupLayoutEntry)WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT; }
    entries[0].binding = 0; entries[0].visibility = WGPUShaderStage_Vertex | WGPUShaderStage_Fragment; entries[0].buffer.type = WGPUBufferBindingType_Uniform;
    entries[1].binding = 1; entries[1].visibility = WGPUShaderStage_Vertex | WGPUShaderStage_Fragment; entries[1].buffer.type = WGPUBufferBindingType_ReadOnlyStorage;
    entries[2].binding = 2; entries[2].visibility = WGPUShaderStage_Fragment; entries[2].texture.sampleType = WGPUTextureSampleType_Depth; entries[2].texture.viewDimension = WGPUTextureViewDimension_2D;
    entries[3].binding = 3; entries[3].visibility = WGPUShaderStage_Fragment; entries[3].sampler.type = WGPUSamplerBindingType_Comparison;
    entries[4].binding = 4; entries[4].visibility = WGPUShaderStage_Vertex | WGPUShaderStage_Fragment; entries[4].buffer.type = WGPUBufferBindingType_ReadOnlyStorage;

    WGPUBindGroupLayoutDescriptor bgld = WGPU_BIND_GROUP_LAYOUT_DESCRIPTOR_INIT;
    bgld.entryCount = 5;
    bgld.entries = entries;
    ctx->main_bgl = wgpuDeviceCreateBindGroupLayout(ctx->device, &bgld);

    WGPUPipelineLayoutDescriptor pld = WGPU_PIPELINE_LAYOUT_DESCRIPTOR_INIT;
    pld.bindGroupLayoutCount = 1;
    pld.bindGroupLayouts = &ctx->main_bgl;
    ctx->main_pl = wgpuDeviceCreatePipelineLayout(ctx->device, &pld);

    // Shadow bind group layout: 0=FrameUniform, 1=Instances (no shadow_map read-write hazard!)
    {
        WGPUBindGroupLayoutEntry se[2];
        se[0] = (WGPUBindGroupLayoutEntry)WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT;
        se[1] = (WGPUBindGroupLayoutEntry)WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT;
        se[0].binding = 0; se[0].visibility = WGPUShaderStage_Vertex; se[0].buffer.type = WGPUBufferBindingType_Uniform;
        se[1].binding = 1; se[1].visibility = WGPUShaderStage_Vertex; se[1].buffer.type = WGPUBufferBindingType_ReadOnlyStorage;
        WGPUBindGroupLayoutDescriptor sbgld = WGPU_BIND_GROUP_LAYOUT_DESCRIPTOR_INIT;
        sbgld.entryCount = 2; sbgld.entries = se;
        ctx->shadow_bgl = wgpuDeviceCreateBindGroupLayout(ctx->device, &sbgld);
        WGPUPipelineLayoutDescriptor spld = WGPU_PIPELINE_LAYOUT_DESCRIPTOR_INIT;
        spld.bindGroupLayoutCount = 1; spld.bindGroupLayouts = &ctx->shadow_bgl;
        ctx->shadow_pl = wgpuDeviceCreatePipelineLayout(ctx->device, &spld);
    }

    // Shadow map pipeline (depth only)
    {
        WGPUVertexAttribute attrs[3] = {0};
        attrs[0].format = WGPUVertexFormat_Float32x3; attrs[0].offset = 0;  attrs[0].shaderLocation = 0;
        attrs[1].format = WGPUVertexFormat_Float32x3; attrs[1].offset = 12; attrs[1].shaderLocation = 1;
        attrs[2].format = WGPUVertexFormat_Float32x2; attrs[2].offset = 24; attrs[2].shaderLocation = 2;
        WGPUVertexBufferLayout vbl = WGPU_VERTEX_BUFFER_LAYOUT_INIT;
        vbl.arrayStride = sizeof(R3dVertex);
        vbl.stepMode = WGPUVertexStepMode_Vertex;
        vbl.attributeCount = 3;
        vbl.attributes = attrs;

        WGPUDepthStencilState ds = WGPU_DEPTH_STENCIL_STATE_INIT;
        ds.format = WGPUTextureFormat_Depth32Float;
        ds.depthWriteEnabled = WGPUOptionalBool_True;
        ds.depthCompare = WGPUCompareFunction_Less;
        ds.depthBias = 2;
        ds.depthBiasSlopeScale = 1.5f;

        WGPURenderPipelineDescriptor pd = WGPU_RENDER_PIPELINE_DESCRIPTOR_INIT;
        pd.label = sv_cstr("crucible_shadow_pso");
        pd.layout = ctx->shadow_pl;
        pd.vertex.module = ctx->pbr_mod;
        pd.vertex.entryPoint = sv_cstr("shadow_vs");
        pd.vertex.bufferCount = 1;
        pd.vertex.buffers = &vbl;
        pd.primitive.topology = WGPUPrimitiveTopology_TriangleList;
        pd.primitive.cullMode = WGPUCullMode_None;
        pd.multisample.count = 1;
        pd.multisample.mask = 0xFFFFFFFFu;
        pd.depthStencil = &ds;
        pd.fragment = NULL;
        ctx->shadow_pso = wgpuDeviceCreateRenderPipeline(ctx->device, &pd);
    }

    // Post-processing bind group layout & pipeline
    {
        WGPUBindGroupLayoutEntry pe[3];
        for (int i = 0; i < 3; i++) { pe[i] = (WGPUBindGroupLayoutEntry)WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT; }
        pe[0].binding = 0; pe[0].visibility = WGPUShaderStage_Fragment; pe[0].buffer.type = WGPUBufferBindingType_Uniform;
        pe[1].binding = 1; pe[1].visibility = WGPUShaderStage_Fragment; pe[1].texture.sampleType = WGPUTextureSampleType_Float; pe[1].texture.viewDimension = WGPUTextureViewDimension_2D;
        pe[2].binding = 2; pe[2].visibility = WGPUShaderStage_Fragment; pe[2].sampler.type = WGPUSamplerBindingType_Filtering;

        WGPUBindGroupLayoutDescriptor pbgl = WGPU_BIND_GROUP_LAYOUT_DESCRIPTOR_INIT;
        pbgl.entryCount = 3;
        pbgl.entries = pe;
        ctx->post_bgl = wgpuDeviceCreateBindGroupLayout(ctx->device, &pbgl);

        WGPUPipelineLayoutDescriptor ppl = WGPU_PIPELINE_LAYOUT_DESCRIPTOR_INIT;
        ppl.bindGroupLayoutCount = 1;
        ppl.bindGroupLayouts = &ctx->post_bgl;
        ctx->post_pl = wgpuDeviceCreatePipelineLayout(ctx->device, &ppl);

        WGPUColorTargetState out_ct = WGPU_COLOR_TARGET_STATE_INIT;
        out_ct.format = WGPUTextureFormat_RGBA8Unorm;
        out_ct.writeMask = WGPUColorWriteMask_All;

        WGPUFragmentState fs = WGPU_FRAGMENT_STATE_INIT;
        fs.module = ctx->post_mod;
        fs.entryPoint = sv_cstr("post_fs");
        fs.targetCount = 1;
        fs.targets = &out_ct;

        WGPURenderPipelineDescriptor pd = WGPU_RENDER_PIPELINE_DESCRIPTOR_INIT;
        pd.label = sv_cstr("crucible_post_pso");
        pd.layout = ctx->post_pl;
        pd.vertex.module = ctx->post_mod;
        pd.vertex.entryPoint = sv_cstr("post_vs");
        pd.primitive.topology = WGPUPrimitiveTopology_TriangleList;
        pd.multisample.count = 1;
        pd.multisample.mask = 0xFFFFFFFFu;
        pd.fragment = &fs;
        ctx->post_pso = wgpuDeviceCreateRenderPipeline(ctx->device, &pd);
    }

    // Samplers
    {
        WGPUSamplerDescriptor sd = WGPU_SAMPLER_DESCRIPTOR_INIT;
        sd.compare = WGPUCompareFunction_LessEqual;
        sd.magFilter = WGPUFilterMode_Linear;
        sd.minFilter = WGPUFilterMode_Linear;
        sd.addressModeU = WGPUAddressMode_ClampToEdge;
        sd.addressModeV = WGPUAddressMode_ClampToEdge;
        ctx->shadow_samp = wgpuDeviceCreateSampler(ctx->device, &sd);

        WGPUSamplerDescriptor ld = WGPU_SAMPLER_DESCRIPTOR_INIT;
        ld.magFilter = WGPUFilterMode_Linear;
        ld.minFilter = WGPUFilterMode_Linear;
        ld.addressModeU = WGPUAddressMode_ClampToEdge;
        ld.addressModeV = WGPUAddressMode_ClampToEdge;
        ctx->linear_samp = wgpuDeviceCreateSampler(ctx->device, &ld);
    }

    // Uniform buffers
    {
        WGPUBufferDescriptor bd = WGPU_BUFFER_DESCRIPTOR_INIT;
        bd.usage = WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst;
        bd.size = sizeof(FrameUniformGpu);
        ctx->frame_ubuf = wgpuDeviceCreateBuffer(ctx->device, &bd);
        bd.size = sizeof(PostUniformGpu);
        ctx->post_ubuf = wgpuDeviceCreateBuffer(ctx->device, &bd);
    }

    if (!rebuild_color_pipelines(ctx, 1)) {
        crucible_r3d_destroy((uint64_t)(uintptr_t)ctx);
        return 0;
    }

    return (uint64_t)(uintptr_t)ctx;
}

void crucible_r3d_destroy(uint64_t handle) {
    R3dCtx *ctx = (R3dCtx *)(uintptr_t)handle;
    if (!ctx) return;
    if (ctx->device) wgpuDevicePoll(ctx->device, true, NULL);
    for (int i = 0; i < R3D_MAX_MESHES; i++) {
        if (ctx->meshes[i].vbuf) wgpuBufferRelease(ctx->meshes[i].vbuf);
        if (ctx->meshes[i].ibuf) wgpuBufferRelease(ctx->meshes[i].ibuf);
    }
    if (ctx->post_bg) wgpuBindGroupRelease(ctx->post_bg);
    if (ctx->main_bg) wgpuBindGroupRelease(ctx->main_bg);
    if (ctx->shadow_bg) wgpuBindGroupRelease(ctx->shadow_bg);
    if (ctx->readback_buf) wgpuBufferRelease(ctx->readback_buf);
    if (ctx->out_view) wgpuTextureViewRelease(ctx->out_view);
    if (ctx->out_tex) wgpuTextureRelease(ctx->out_tex);
    if (ctx->depth_view) wgpuTextureViewRelease(ctx->depth_view);
    if (ctx->depth_tex) wgpuTextureRelease(ctx->depth_tex);
    if (ctx->hdr_msaa_view) wgpuTextureViewRelease(ctx->hdr_msaa_view);
    if (ctx->hdr_msaa_tex) wgpuTextureRelease(ctx->hdr_msaa_tex);
    if (ctx->hdr_resolve_view) wgpuTextureViewRelease(ctx->hdr_resolve_view);
    if (ctx->hdr_resolve_tex) wgpuTextureRelease(ctx->hdr_resolve_tex);
    if (ctx->shadow_view) wgpuTextureViewRelease(ctx->shadow_view);
    if (ctx->shadow_tex) wgpuTextureRelease(ctx->shadow_tex);
    if (ctx->part_buf) wgpuBufferRelease(ctx->part_buf);
    if (ctx->inst_buf) wgpuBufferRelease(ctx->inst_buf);
    if (ctx->post_ubuf) wgpuBufferRelease(ctx->post_ubuf);
    if (ctx->frame_ubuf) wgpuBufferRelease(ctx->frame_ubuf);
    if (ctx->linear_samp) wgpuSamplerRelease(ctx->linear_samp);
    if (ctx->shadow_samp) wgpuSamplerRelease(ctx->shadow_samp);
    if (ctx->post_pso) wgpuRenderPipelineRelease(ctx->post_pso);
    if (ctx->particle_add_pso) wgpuRenderPipelineRelease(ctx->particle_add_pso);
    if (ctx->particle_alpha_pso) wgpuRenderPipelineRelease(ctx->particle_alpha_pso);
    if (ctx->pbr_pso) wgpuRenderPipelineRelease(ctx->pbr_pso);
    if (ctx->sky_pso) wgpuRenderPipelineRelease(ctx->sky_pso);
    if (ctx->shadow_pso) wgpuRenderPipelineRelease(ctx->shadow_pso);
    if (ctx->post_pl) wgpuPipelineLayoutRelease(ctx->post_pl);
    if (ctx->post_bgl) wgpuBindGroupLayoutRelease(ctx->post_bgl);
    if (ctx->main_pl) wgpuPipelineLayoutRelease(ctx->main_pl);
    if (ctx->main_bgl) wgpuBindGroupLayoutRelease(ctx->main_bgl);
    if (ctx->shadow_pl) wgpuPipelineLayoutRelease(ctx->shadow_pl);
    if (ctx->shadow_bgl) wgpuBindGroupLayoutRelease(ctx->shadow_bgl);
    if (ctx->post_mod) wgpuShaderModuleRelease(ctx->post_mod);
    if (ctx->pbr_mod) wgpuShaderModuleRelease(ctx->pbr_mod);
    if (ctx->queue) wgpuQueueRelease(ctx->queue);
    if (ctx->device) wgpuDeviceRelease(ctx->device);
    if (ctx->adapter) wgpuAdapterRelease(ctx->adapter);
    if (ctx->instance) wgpuInstanceRelease(ctx->instance);
    if (ctx->part_tmp) free(ctx->part_tmp);
    free(ctx);
}

void crucible_r3d_clear_stl_meshes(uint64_t handle) {
    R3dCtx *ctx = (R3dCtx *)(uintptr_t)handle;
    if (!ctx) return;
    if (ctx->device) wgpuDevicePoll(ctx->device, true, NULL);
    for (int i = 8; i < R3D_MAX_MESHES; i++) {
        if (ctx->meshes[i].vbuf) { wgpuBufferRelease(ctx->meshes[i].vbuf); ctx->meshes[i].vbuf = NULL; }
        if (ctx->meshes[i].ibuf) { wgpuBufferRelease(ctx->meshes[i].ibuf); ctx->meshes[i].ibuf = NULL; }
        ctx->meshes[i].idx_count = 0;
    }
}

int32_t crucible_r3d_upload_mesh(uint64_t handle, uint32_t mesh_slot,
                                 const R3dVertex *verts, size_t vert_count,
                                 const uint32_t *indices, size_t idx_count) {
    R3dCtx *ctx = (R3dCtx *)(uintptr_t)handle;
    if (!ctx || mesh_slot >= R3D_MAX_MESHES || !verts || vert_count == 0 || !indices || idx_count == 0) return -1;
    MeshSlot *slot = &ctx->meshes[mesh_slot];
    if (slot->vbuf) { wgpuBufferRelease(slot->vbuf); slot->vbuf = NULL; }
    if (slot->ibuf) { wgpuBufferRelease(slot->ibuf); slot->ibuf = NULL; }

    size_t vbytes = vert_count * sizeof(R3dVertex);
    size_t ibytes = ((idx_count * sizeof(uint32_t)) + 3u) & ~3u;

    WGPUBufferDescriptor vbd = WGPU_BUFFER_DESCRIPTOR_INIT;
    vbd.usage = WGPUBufferUsage_Vertex | WGPUBufferUsage_CopyDst;
    vbd.size = vbytes;
    slot->vbuf = wgpuDeviceCreateBuffer(ctx->device, &vbd);
    wgpuQueueWriteBuffer(ctx->queue, slot->vbuf, 0, verts, vbytes);

    WGPUBufferDescriptor ibd = WGPU_BUFFER_DESCRIPTOR_INIT;
    ibd.usage = WGPUBufferUsage_Index | WGPUBufferUsage_CopyDst;
    ibd.size = ibytes;
    slot->ibuf = wgpuDeviceCreateBuffer(ctx->device, &ibd);
    wgpuQueueWriteBuffer(ctx->queue, slot->ibuf, 0, indices, idx_count * sizeof(uint32_t));
    slot->idx_count = (uint32_t)idx_count;
    return 0;
}

int32_t crucible_r3d_render(uint64_t handle,
                            const R3dFrameConfig *cfg,
                            const R3dInstance *instances, size_t inst_count,
                            const uint32_t *inst_mesh_slots, size_t slot_count,
                            const R3dParticle *particles, size_t part_count,
                            uint8_t *out_rgba, size_t out_rgba_len) {
    R3dCtx *ctx = (R3dCtx *)(uintptr_t)handle;
    if (!ctx || !cfg || !out_rgba || cfg->out_width == 0 || cfg->out_height == 0) return -1;
    if (inst_count > 0 && (!instances || !inst_mesh_slots)) return -1;
    if (part_count > 0 && !particles) return -1;

    uint32_t out_w = cfg->out_width > 4096u ? 4096u : cfg->out_width;
    uint32_t out_h = cfg->out_height > 4096u ? 4096u : cfg->out_height;
    if ((size_t)out_w * (size_t)out_h * 4u > out_rgba_len) return -2;
    if (inst_count > slot_count) inst_count = slot_count;

    float rscale = cfg->render_scale;
    if (rscale < 0.5f) rscale = 0.5f;
    if (rscale > 2.0f) rscale = 2.0f;
    uint32_t int_w = (uint32_t)(out_w * rscale + 0.5f);
    uint32_t int_h = (uint32_t)(out_h * rscale + 0.5f);
    if (int_w > 4096u) int_w = 4096u;
    if (int_h > 4096u) int_h = 4096u;
    uint32_t msaa = (cfg->msaa_samples >= 4) ? 4u : 1u;

    // Live zero-restart target management!
    ensure_shadow_target(ctx, cfg->shadow_res);
    ensure_hdr_targets(ctx, int_w, int_h, msaa);
    ensure_out_target(ctx, out_w, out_h);

    // Upload frame uniform
    FrameUniformGpu fu;
    memcpy(fu.view_proj, cfg->view_proj, sizeof(fu.view_proj));
    memcpy(fu.inv_view_proj, cfg->inv_view_proj, sizeof(fu.inv_view_proj));
    memcpy(fu.light_view_proj, cfg->light_view_proj, sizeof(fu.light_view_proj));
    memcpy(fu.cam_pos, cfg->cam_pos, sizeof(fu.cam_pos));
    memcpy(fu.sun_dir, cfg->sun_dir, sizeof(fu.sun_dir));
    memcpy(fu.cam_right, cfg->cam_right, sizeof(fu.cam_right));
    memcpy(fu.cam_up, cfg->cam_up, sizeof(fu.cam_up));
    fu.params0[0] = rscale;
    fu.params0[1] = cfg->pcf_softness;
    fu.params0[2] = cfg->exposure;
    fu.params0[3] = cfg->bloom_enabled ? cfg->bloom_intensity : 0.0f;
    fu.params1[0] = (float)cfg->procedural_detail;
    fu.params1[1] = cfg->ssao_enabled ? 1.0f : 0.0f;
    fu.params1[2] = (float)cfg->overlay_mode;
    fu.params1[3] = cfg->overlay_blend;
    fu.params2[0] = cfg->sim_time_s;
    fu.params2[1] = (float)ctx->cur_shadow_res;
    fu.params2[2] = (float)out_w;
    fu.params2[3] = (float)out_h;
    wgpuQueueWriteBuffer(ctx->queue, ctx->frame_ubuf, 0, &fu, sizeof(fu));

    PostUniformGpu pu;
    pu.exposure = cfg->exposure;
    pu.bloom_intensity = cfg->bloom_enabled ? cfg->bloom_intensity : 0.0f;
    pu.inv_w = 1.0f / (float)ctx->cur_int_w;
    pu.inv_h = 1.0f / (float)ctx->cur_int_h;
    wgpuQueueWriteBuffer(ctx->queue, ctx->post_ubuf, 0, &pu, sizeof(pu));

    // Upload instances
    size_t inst_bytes = (inst_count > 0 ? inst_count : 1) * sizeof(R3dInstance);
    bool re_inst = ensure_storage_buf(ctx->device, &ctx->inst_buf, &ctx->inst_cap, inst_bytes, "crucible_inst_buf");
    if (inst_count > 0) {
        wgpuQueueWriteBuffer(ctx->queue, ctx->inst_buf, 0, instances, inst_count * sizeof(R3dInstance));
    }

    // Partition particles into alpha bucket (smoke/airflow, sorted back-to-front) & additive HDR bucket (fire/spark/shockwave)
    size_t alpha_count = 0;
    size_t add_count = 0;
    size_t part_bytes = (part_count > 0 ? part_count : 1) * sizeof(R3dParticle);
    bool re_part = ensure_storage_buf(ctx->device, &ctx->part_buf, &ctx->part_cap, part_bytes, "crucible_part_buf");
    if (part_count > 0) {
        if (ctx->part_tmp_cap < part_count) {
            size_t new_cap = part_count < 256 ? 256 : part_count * 2;
            R3dParticle *nb = (R3dParticle *)realloc(ctx->part_tmp, new_cap * sizeof(R3dParticle));
            if (nb) { ctx->part_tmp = nb; ctx->part_tmp_cap = new_cap; }
        }
        if (ctx->part_tmp && ctx->part_tmp_cap >= part_count) {
            for (size_t i = 0; i < part_count; i++) {
                int k = (int)(particles[i].kind_f32 + 0.5f);
                if (k == 1 || k == 4) {
                    ctx->part_tmp[alpha_count++] = particles[i];
                }
            }
            // Insertion sort alpha particles back-to-front by squared distance to camera
            float cx = cfg->cam_pos[0], cy = cfg->cam_pos[1], cz = cfg->cam_pos[2];
            for (size_t i = 1; i < alpha_count; i++) {
                R3dParticle key = ctx->part_tmp[i];
                float dx = key.px - cx, dy = key.py - cy, dz = key.pz - cz;
                float kd = dx * dx + dy * dy + dz * dz;
                size_t j = i;
                while (j > 0) {
                    R3dParticle prev = ctx->part_tmp[j - 1];
                    float px = prev.px - cx, py = prev.py - cy, pz = prev.pz - cz;
                    float pd = px * px + py * py + pz * pz;
                    if (pd >= kd) break;
                    ctx->part_tmp[j] = prev;
                    j--;
                }
                ctx->part_tmp[j] = key;
            }
            for (size_t i = 0; i < part_count; i++) {
                int k = (int)(particles[i].kind_f32 + 0.5f);
                if (k != 1 && k != 4) {
                    ctx->part_tmp[alpha_count + add_count++] = particles[i];
                }
            }
            wgpuQueueWriteBuffer(ctx->queue, ctx->part_buf, 0, ctx->part_tmp, part_count * sizeof(R3dParticle));
        } else {
            wgpuQueueWriteBuffer(ctx->queue, ctx->part_buf, 0, particles, part_count * sizeof(R3dParticle));
            alpha_count = 0;
            add_count = part_count;
        }
    }

    // Rebuild cached bind groups only when targets or storage buffers changed
    if (ctx->bg_dirty || re_inst || re_part || !ctx->shadow_bg || !ctx->main_bg || !ctx->post_bg) {
        if (ctx->shadow_bg) { wgpuBindGroupRelease(ctx->shadow_bg); ctx->shadow_bg = NULL; }
        if (ctx->main_bg) { wgpuBindGroupRelease(ctx->main_bg); ctx->main_bg = NULL; }
        if (ctx->post_bg) { wgpuBindGroupRelease(ctx->post_bg); ctx->post_bg = NULL; }

        WGPUBindGroupEntry s_ent[2];
        s_ent[0] = (WGPUBindGroupEntry)WGPU_BIND_GROUP_ENTRY_INIT;
        s_ent[1] = (WGPUBindGroupEntry)WGPU_BIND_GROUP_ENTRY_INIT;
        s_ent[0].binding = 0; s_ent[0].buffer = ctx->frame_ubuf; s_ent[0].size = sizeof(FrameUniformGpu);
        s_ent[1].binding = 1; s_ent[1].buffer = ctx->inst_buf;   s_ent[1].size = ctx->inst_cap;
        WGPUBindGroupDescriptor s_bgd = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
        s_bgd.layout = ctx->shadow_bgl; s_bgd.entryCount = 2; s_bgd.entries = s_ent;
        ctx->shadow_bg = wgpuDeviceCreateBindGroup(ctx->device, &s_bgd);

        WGPUBindGroupEntry m_ent[5];
        for (int i = 0; i < 5; i++) { m_ent[i] = (WGPUBindGroupEntry)WGPU_BIND_GROUP_ENTRY_INIT; }
        m_ent[0].binding = 0; m_ent[0].buffer = ctx->frame_ubuf; m_ent[0].size = sizeof(FrameUniformGpu);
        m_ent[1].binding = 1; m_ent[1].buffer = ctx->inst_buf;   m_ent[1].size = ctx->inst_cap;
        m_ent[2].binding = 2; m_ent[2].textureView = ctx->shadow_view;
        m_ent[3].binding = 3; m_ent[3].sampler = ctx->shadow_samp;
        m_ent[4].binding = 4; m_ent[4].buffer = ctx->part_buf;   m_ent[4].size = ctx->part_cap;

        WGPUBindGroupDescriptor m_bgd = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
        m_bgd.layout = ctx->main_bgl;
        m_bgd.entryCount = 5;
        m_bgd.entries = m_ent;
        ctx->main_bg = wgpuDeviceCreateBindGroup(ctx->device, &m_bgd);

        WGPUBindGroupEntry p_ent[3];
        for (int i = 0; i < 3; i++) { p_ent[i] = (WGPUBindGroupEntry)WGPU_BIND_GROUP_ENTRY_INIT; }
        p_ent[0].binding = 0; p_ent[0].buffer = ctx->post_ubuf; p_ent[0].size = sizeof(PostUniformGpu);
        p_ent[1].binding = 1; p_ent[1].textureView = ctx->hdr_resolve_view;
        p_ent[2].binding = 2; p_ent[2].sampler = ctx->linear_samp;

        WGPUBindGroupDescriptor p_bgd = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
        p_bgd.layout = ctx->post_bgl;
        p_bgd.entryCount = 3;
        p_bgd.entries = p_ent;
        ctx->post_bg = wgpuDeviceCreateBindGroup(ctx->device, &p_bgd);

        ctx->bg_dirty = 0;
    }

    WGPUCommandEncoderDescriptor ced = WGPU_COMMAND_ENCODER_DESCRIPTOR_INIT;
    WGPUCommandEncoder enc = wgpuDeviceCreateCommandEncoder(ctx->device, &ced);

    // PASS 1: Directional Shadow Map (with consecutive mesh_slot VB/IB bind batching!)
    {
        WGPURenderPassDepthStencilAttachment dsa = WGPU_RENDER_PASS_DEPTH_STENCIL_ATTACHMENT_INIT;
        dsa.view = ctx->shadow_view;
        dsa.depthLoadOp = WGPULoadOp_Clear;
        dsa.depthStoreOp = WGPUStoreOp_Store;
        dsa.depthClearValue = 1.0f;

        WGPURenderPassDescriptor rpd = WGPU_RENDER_PASS_DESCRIPTOR_INIT;
        rpd.depthStencilAttachment = &dsa;
        WGPURenderPassEncoder rp = wgpuCommandEncoderBeginRenderPass(enc, &rpd);
        wgpuRenderPassEncoderSetPipeline(rp, ctx->shadow_pso);
        wgpuRenderPassEncoderSetBindGroup(rp, 0, ctx->shadow_bg, 0, NULL);
        uint32_t last_ms = 0xFFFFFFFFu;
        for (size_t i = 0; i < inst_count; i++) {
            uint32_t ms = inst_mesh_slots[i];
            if (ms >= R3D_MAX_MESHES || !ctx->meshes[ms].vbuf || ctx->meshes[ms].idx_count == 0) continue;
            if (ms != last_ms) {
                wgpuRenderPassEncoderSetVertexBuffer(rp, 0, ctx->meshes[ms].vbuf, 0, WGPU_WHOLE_SIZE);
                wgpuRenderPassEncoderSetIndexBuffer(rp, ctx->meshes[ms].ibuf, WGPUIndexFormat_Uint32, 0, WGPU_WHOLE_SIZE);
                last_ms = ms;
            }
            wgpuRenderPassEncoderDrawIndexed(rp, ctx->meshes[ms].idx_count, 1, 0, 0, (uint32_t)i);
        }
        wgpuRenderPassEncoderEnd(rp);
        wgpuRenderPassEncoderRelease(rp);
    }

    // PASS 2: Sky Dome + HD Procedural PBR Geometry + Split Alpha/Additive Sorted Particles
    {
        WGPURenderPassColorAttachment ca = WGPU_RENDER_PASS_COLOR_ATTACHMENT_INIT;
        if (ctx->cur_msaa > 1) {
            ca.view = ctx->hdr_msaa_view;
            ca.resolveTarget = ctx->hdr_resolve_view;
        } else {
            ca.view = ctx->hdr_resolve_view;
        }
        ca.loadOp = WGPULoadOp_Clear;
        ca.storeOp = WGPUStoreOp_Store;
        ca.clearValue.r = 0.06; ca.clearValue.g = 0.10; ca.clearValue.b = 0.16; ca.clearValue.a = 1.0;

        WGPURenderPassDepthStencilAttachment dsa = WGPU_RENDER_PASS_DEPTH_STENCIL_ATTACHMENT_INIT;
        dsa.view = ctx->depth_view;
        dsa.depthLoadOp = WGPULoadOp_Clear;
        dsa.depthStoreOp = WGPUStoreOp_Store;
        dsa.depthClearValue = 1.0f;

        WGPURenderPassDescriptor rpd = WGPU_RENDER_PASS_DESCRIPTOR_INIT;
        rpd.colorAttachmentCount = 1;
        rpd.colorAttachments = &ca;
        rpd.depthStencilAttachment = &dsa;
        WGPURenderPassEncoder rp = wgpuCommandEncoderBeginRenderPass(enc, &rpd);

        wgpuRenderPassEncoderSetBindGroup(rp, 0, ctx->main_bg, 0, NULL);

        // Sky dome
        wgpuRenderPassEncoderSetPipeline(rp, ctx->sky_pso);
        wgpuRenderPassEncoderDraw(rp, 3, 1, 0, 0);

        // 3D PBR meshes (with VB/IB bind batching!)
        wgpuRenderPassEncoderSetPipeline(rp, ctx->pbr_pso);
        uint32_t last_ms = 0xFFFFFFFFu;
        for (size_t i = 0; i < inst_count; i++) {
            uint32_t ms = inst_mesh_slots[i];
            if (ms >= R3D_MAX_MESHES || !ctx->meshes[ms].vbuf || ctx->meshes[ms].idx_count == 0) continue;
            if (ms != last_ms) {
                wgpuRenderPassEncoderSetVertexBuffer(rp, 0, ctx->meshes[ms].vbuf, 0, WGPU_WHOLE_SIZE);
                wgpuRenderPassEncoderSetIndexBuffer(rp, ctx->meshes[ms].ibuf, WGPUIndexFormat_Uint32, 0, WGPU_WHOLE_SIZE);
                last_ms = ms;
            }
            wgpuRenderPassEncoderDrawIndexed(rp, ctx->meshes[ms].idx_count, 1, 0, 0, (uint32_t)i);
        }

        // Alpha-blended particles (back-to-front sorted smoke & airflow)
        if (alpha_count > 0) {
            wgpuRenderPassEncoderSetPipeline(rp, ctx->particle_alpha_pso);
            wgpuRenderPassEncoderDraw(rp, 6, (uint32_t)alpha_count, 0, 0);
        }
        // Additive HDR particles (fireballs, sparks, Mach shockwaves)
        if (add_count > 0) {
            wgpuRenderPassEncoderSetPipeline(rp, ctx->particle_add_pso);
            wgpuRenderPassEncoderDraw(rp, 6, (uint32_t)add_count, 0, (uint32_t)alpha_count);
        }

        wgpuRenderPassEncoderEnd(rp);
        wgpuRenderPassEncoderRelease(rp);
    }

    // PASS 3: 16-tap 3-ring Gaussian Bloom + ACES Tone-Map -> RGBA8 Output
    {
        WGPURenderPassColorAttachment ca = WGPU_RENDER_PASS_COLOR_ATTACHMENT_INIT;
        ca.view = ctx->out_view;
        ca.loadOp = WGPULoadOp_Clear;
        ca.storeOp = WGPUStoreOp_Store;
        WGPURenderPassDescriptor rpd = WGPU_RENDER_PASS_DESCRIPTOR_INIT;
        rpd.colorAttachmentCount = 1;
        rpd.colorAttachments = &ca;
        WGPURenderPassEncoder rp = wgpuCommandEncoderBeginRenderPass(enc, &rpd);
        wgpuRenderPassEncoderSetPipeline(rp, ctx->post_pso);
        wgpuRenderPassEncoderSetBindGroup(rp, 0, ctx->post_bg, 0, NULL);
        wgpuRenderPassEncoderDraw(rp, 3, 1, 0, 0);
        wgpuRenderPassEncoderEnd(rp);
        wgpuRenderPassEncoderRelease(rp);
    }

    // Copy RGBA8 output texture -> readback buffer
    uint32_t bpr = ((out_w * 4u) + 255u) & ~255u;
    WGPUTexelCopyTextureInfo src_tex = WGPU_TEXEL_COPY_TEXTURE_INFO_INIT;
    src_tex.texture = ctx->out_tex;
    WGPUTexelCopyBufferInfo dst_buf = WGPU_TEXEL_COPY_BUFFER_INFO_INIT;
    dst_buf.buffer = ctx->readback_buf;
    dst_buf.layout.bytesPerRow = bpr;
    dst_buf.layout.rowsPerImage = out_h;
    WGPUExtent3D copy_sz = { out_w, out_h, 1 };
    wgpuCommandEncoderCopyTextureToBuffer(enc, &src_tex, &dst_buf, &copy_sz);

    WGPUCommandBuffer cb = wgpuCommandEncoderFinish(enc, NULL);
    wgpuQueueSubmit(ctx->queue, 1, &cb);
    wgpuCommandBufferRelease(cb);
    wgpuCommandEncoderRelease(enc);

    // Map readback buffer synchronously and unpack tight RGBA rows
    MapWait mw = {0};
    WGPUBufferMapCallbackInfo mcb = WGPU_BUFFER_MAP_CALLBACK_INFO_INIT;
    mcb.mode = WGPUCallbackMode_AllowSpontaneous;
    mcb.callback = on_map;
    mcb.userdata1 = &mw;
    wgpuBufferMapAsync(ctx->readback_buf, WGPUMapMode_Read, 0, (size_t)bpr * (size_t)out_h, mcb);
    wgpuDevicePoll(ctx->device, true, NULL);
    if (!mw.done || mw.st != WGPUMapAsyncStatus_Success) return -3;

    const uint8_t *mapped = (const uint8_t *)wgpuBufferGetConstMappedRange(ctx->readback_buf, 0, (size_t)bpr * (size_t)out_h);
    if (mapped) {
        size_t row_bytes = (size_t)out_w * 4u;
        for (uint32_t y = 0; y < out_h; y++) {
            memcpy(out_rgba + (size_t)y * row_bytes, mapped + (size_t)y * (size_t)bpr, row_bytes);
        }
    }
    wgpuBufferUnmap(ctx->readback_buf);
    return 0;
}

#else

uint64_t crucible_r3d_create(void) { return 0; }
void crucible_r3d_destroy(uint64_t handle) { (void)handle; }
void crucible_r3d_clear_stl_meshes(uint64_t handle) { (void)handle; }
int32_t crucible_r3d_upload_mesh(uint64_t handle, uint32_t mesh_slot,
                                 const R3dVertex *verts, size_t vert_count,
                                 const uint32_t *indices, size_t idx_count) {
    (void)handle; (void)mesh_slot; (void)verts; (void)vert_count; (void)indices; (void)idx_count;
    return -1;
}
int32_t crucible_r3d_render(uint64_t handle, const R3dFrameConfig *cfg,
                            const R3dInstance *instances, size_t inst_count,
                            const uint32_t *inst_mesh_slots, size_t slot_count,
                            const R3dParticle *particles, size_t part_count,
                            uint8_t *out_rgba, size_t out_rgba_len) {
    (void)handle; (void)cfg; (void)instances; (void)inst_count; (void)inst_mesh_slots; (void)slot_count;
    (void)particles; (void)part_count; (void)out_rgba; (void)out_rgba_len;
    return -1;
}

#endif
