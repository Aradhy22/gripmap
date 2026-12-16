// The hall floor: one material for every surface, driven by textures written from the sim's
// floor grid (surface weights, wetness) and by the baked floor markings and tyre marks.
// Wet floor reflects the hall through a mirrored second camera.

import bevy_pbr::render::{
    pbr_types,
    pbr_functions,
    pbr_functions::{apply_pbr_lighting, main_pass_post_lighting_processing},
    pbr_fragment::pbr_input_from_vertex_output,
    forward_io::{VertexOutput, FragmentOutput},
    mesh_view_bindings::view,
};

@if(SCREEN_SPACE_AMBIENT_OCCLUSION) import bevy_pbr::render::mesh_view_bindings::screen_space_ambient_occlusion_texture;
@if(SCREEN_SPACE_AMBIENT_OCCLUSION) import bevy_pbr::ssao::utils::ssao_multibounce;

struct FloorParams {
    // x, z size of the floor in metres, then reflection on (1) or off (0), then time.
    hall: vec4<f32>,
}

@group(constants::MATERIAL_BIND_GROUP) @binding(100) var<uniform> params: FloorParams;
@group(constants::MATERIAL_BIND_GROUP) @binding(101) var surf_tex: texture_2d<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(102) var data_sampler: sampler;
@group(constants::MATERIAL_BIND_GROUP) @binding(103) var wet_tex: texture_2d<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(104) var marks_tex: texture_2d<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(105) var rubber_tex: texture_2d<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(106) var reflect_tex: texture_2d<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(107) var reflect_sampler: sampler;
@group(constants::MATERIAL_BIND_GROUP) @binding(108) var color_tex: texture_2d_array<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(109) var normal_tex: texture_2d_array<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(110) var arm_tex: texture_2d_array<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(111) var repeat_sampler: sampler;

fn hash21(p: vec2<f32>) -> f32 {
    var q = fract(p * vec2<f32>(123.34, 456.21));
    q += dot(q, q + 45.32);
    return fract(q.x * q.y);
}

fn vnoise(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    return mix(
        mix(hash21(i), hash21(i + vec2<f32>(1.0, 0.0)), u.x),
        mix(hash21(i + vec2<f32>(0.0, 1.0)), hash21(i + vec2<f32>(1.0, 1.0)), u.x),
        u.y);
}

fn fbm(p: vec2<f32>) -> f32 {
    var v = 0.0;
    var a = 0.5;
    var q = p;
    for (var i = 0; i < 3; i++) {
        v += a * vnoise(q);
        q = q * 2.03 + vec2<f32>(17.1, 9.2);
        a *= 0.5;
    }
    return v / 0.875;
}

struct Layer {
    color: vec3<f32>,
    normal: vec3<f32>,
    ao: f32,
    rough: f32,
}

fn layer_at(index: i32, uv: vec2<f32>) -> Layer {
    var l: Layer;
    l.color = textureSample(color_tex, repeat_sampler, uv, index).rgb;
    let n = textureSample(normal_tex, repeat_sampler, uv, index).rgb * 2.0 - 1.0;
    l.normal = n;
    let arm = textureSample(arm_tex, repeat_sampler, uv, index).rgb;
    l.ao = arm.r;
    l.rough = arm.g;
    return l;
}

// Two samples at different scale and angle, mixed by slow noise, so that no pattern repeats.
fn layer_blend(index: i32, p: vec2<f32>, scale: f32) -> Layer {
    let c = 0.8;
    let s = 0.6;
    let q = vec2<f32>(c * p.x - s * p.y, s * p.x + c * p.y);
    let a = layer_at(index, p / scale);
    let b = layer_at(index, q / (scale * 0.73) + vec2<f32>(0.37, 0.11));
    let t = smoothstep(0.3, 0.7, fbm(p * 0.21));
    var l: Layer;
    l.color = mix(a.color, b.color, t);
    l.normal = mix(a.normal, b.normal, t);
    l.ao = mix(a.ao, b.ao, t);
    l.rough = mix(a.rough, b.rough, t);
    return l;
}

@fragment
fn fragment(
    in: VertexOutput,
    @builtin(front_facing) is_front: bool,
) -> FragmentOutput {
    let p = in.world_position.xz;
    let size = params.hall.xy;
    let hall_uv = vec2<f32>((p.x + 0.5 * size.x) / size.x, (p.y + 0.5 * size.y) / size.y);
    let edge_noise = (vnoise(p * 9.0) - 0.5) * 0.03;
    let weights = textureSample(surf_tex, data_sampler, hall_uv + vec2<f32>(edge_noise / size.x, edge_noise / size.y));
    let w_conc = weights.r;
    let w_pol = weights.g;
    let w_tile = weights.b;
    let w_carp = weights.a;

    // Surfaces.
    let conc = layer_blend(0, p, 2.6);
    let tile = layer_at(1, p / 1.3);
    let carp = layer_blend(2, p, 0.9);

    // Concrete: slab variation, oil stains, joints and tyre lanes.
    var conc_color = conc.color * conc.color;  // texture is srgb sampled to linear already; deepen a little
    conc_color = conc.color;
    let broad = fbm(p * 0.35);
    let mid = fbm(p * 1.7 + 3.0);
    var tone = 0.78 + 0.5 * (broad - 0.5) + 0.25 * (mid - 0.5);
    let stain = smoothstep(0.66, 0.78, fbm(p * 0.55 + 11.0));
    tone *= 1.0 - 0.38 * stain;
    let lane = exp(-pow((abs(p.y + 1.0) - 0.55) / 0.45, 2.0)) * 0.5
        + exp(-pow((abs(p.y - 0.9) - 0.0) / 0.5, 2.0)) * 0.0;
    tone *= 1.0 - 0.18 * lane * smoothstep(0.3, 0.7, fbm(vec2<f32>(p.x * 0.4, p.y * 6.0)));
    let slab = vec2<f32>(4.0, 4.0);
    let g = abs(fract((p + vec2<f32>(0.9, 0.3)) / slab + 0.5) - 0.5) * slab;
    let joint = 1.0 - smoothstep(0.003, 0.009, min(g.x, g.y));
    conc_color = conc_color * tone * (1.0 - 0.6 * joint);
    let conc_rough = clamp(conc.rough * 0.92 + 0.08 * (1.0 - stain), 0.05, 1.0);

    // Polished: the same slab, darker, smoother.
    let pol_color = conc_color * 0.82;
    let pol_rough = clamp(0.20 + 0.18 * fbm(p * 2.3) + 0.15 * stain, 0.1, 0.5);

    let tile_color = tile.color * (0.9 + 0.15 * vnoise(floor(p / 0.6) * 3.1));
    let carp_color = carp.color * 0.8;

    var albedo = w_conc * conc_color + w_pol * pol_color + w_tile * tile_color + w_carp * carp_color;
    var rough = w_conc * conc_rough + w_pol * pol_rough + w_tile * (0.2 + 0.3 * tile.rough)
        + w_carp * 0.95;
    var ao = w_conc * conc.ao + w_pol * conc.ao + w_tile * tile.ao + w_carp * carp.ao;
    var nm = w_conc * conc.normal + w_pol * conc.normal * 0.5 + w_tile * tile.normal + w_carp * carp.normal;
    nm = vec3<f32>(nm.xy, max(nm.z, 0.2));
    // Normals of slab joints.
    nm.x -= 0.0;
    var polished_amount = w_pol;

    // Floor markings, worn.
    let marks = textureSample(marks_tex, data_sampler, hall_uv);
    let wear = clamp(0.55 + 0.7 * fbm(p * 6.0) - 0.25 * lane, 0.0, 1.0);
    let paint = marks.a * wear;
    albedo = mix(albedo, marks.rgb, paint * 0.92);
    rough = mix(rough, 0.55, paint);

    // Tyre marks.
    let rubber = textureSample(rubber_tex, data_sampler, hall_uv).r;

    // Water.
    // Is there any water within the warp distance? Skip the expensive part if not.
    var near_wet = 0.0;
    for (var k = 0; k < 8; k++) {
        let ang = f32(k) * 0.785398;
        let off = vec2<f32>(cos(ang), sin(ang)) * vec2<f32>(0.7 / size.x, 0.7 / size.y);
        near_wet = max(near_wet, textureSampleLevel(wet_tex, data_sampler, hall_uv + off, 0.0).r);
    }
    near_wet = max(near_wet, textureSampleLevel(wet_tex, data_sampler, hall_uv, 0.0).r);
    var film = 0.0;
    var thick = 0.0;
    var damp = 0.0;
    var rim = 0.0;
    var n2 = 0.0;
    if (near_wet > 0.003) {
    // Warp the lookup so the outline of a puddle is ragged, not a circle.
    let warp = (vec2<f32>(fbm(p * 1.1 + 3.0), fbm(p * 1.1 + 19.0)) - 0.5) * 0.9
        + (vec2<f32>(fbm(p * 4.3), fbm(p * 4.3 + 8.0)) - 0.5) * 0.18;
    let wet_uv = vec2<f32>((p.x + warp.x + 0.5 * size.x) / size.x, (p.y + warp.y + 0.5 * size.y) / size.y);
    let w = textureSampleLevel(wet_tex, data_sampler, wet_uv, 0.0).r;
    let n1 = fbm(p * 2.4 + 5.0);
    n2 = vnoise(p * 17.0);
    let threshold = 0.32 + (n1 - 0.5) * 0.5 + (n2 - 0.5) * 0.08;
    film = smoothstep(threshold - 0.03, threshold + 0.03, w);
    film = film * (1.0 - 0.75 * smoothstep(0.05, 0.6, rubber));
    thick = smoothstep(threshold, threshold + 0.55, w);
    damp = smoothstep(0.01, 0.4, w) * (1.0 - film);
    rim = smoothstep(threshold - 0.3, threshold - 0.02, w) * (1.0 - film);

    }
    // Dry rubber marks.
    let dry_mark = smoothstep(0.05, 0.6, rubber) * (1.0 - film);
    albedo *= 1.0 - 0.8 * dry_mark;
    rough = mix(rough, 0.55, dry_mark);

    // Damp and wet ground: darker and more saturated.
    let lum = dot(albedo, vec3<f32>(0.2126, 0.7152, 0.0722));
    let saturated = mix(vec3<f32>(lum), albedo, 1.25);
    let damp_albedo = saturated * 0.72;
    let wet_albedo = saturated * mix(0.78, 0.5, thick);
    albedo = mix(albedo, damp_albedo, max(damp, rim * 0.85));
    albedo = mix(albedo, wet_albedo, film);
    rough = mix(rough, rough * 0.55, max(damp, rim * 0.7));
    rough = mix(rough, mix(0.2, 0.03, thick) + 0.03 * n2, film);
    nm = mix(nm, vec3<f32>(0.0, 0.0, 1.0), film * mix(0.8, 0.97, thick));
    polished_amount = polished_amount * (1.0 - film);

    // World normal from the tangent-space normal (OpenGL style: +x east, +y towards -z).
    let ripple = (vec2<f32>(vnoise(p * 28.0), vnoise(p * 28.0 + 7.3)) - 0.5) * 0.012 * film;
    let n_world = normalize(vec3<f32>(nm.x + ripple.x, nm.z, -nm.y + ripple.y) * vec3<f32>(1.0, 1.0, 1.0));

    var pbr_input = pbr_input_from_vertex_output(in, is_front, false);
    pbr_input.material.base_color = vec4<f32>(clamp(albedo, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
    pbr_input.material.perceptual_roughness = clamp(rough, 0.02, 1.0);
    pbr_input.material.metallic = 0.0;
    let reflective = params.hall.z;
    // Analytic specular is replaced by the planar reflection on water.
    let analytic = mix(0.5, 0.35, polished_amount) * (1.0 - film * reflective);
    pbr_input.material.reflectance = vec3<f32>(analytic);
    pbr_input.N = n_world;

    // Ambient occlusion from the texture and from SSAO.
    var diffuse_occlusion = vec3<f32>(mix(1.0, ao, 0.7));
    var specular_occlusion = 1.0;
    let NdotV = max(dot(n_world, pbr_input.V), 0.0001);
@if(SCREEN_SPACE_AMBIENT_OCCLUSION) {
    let ssao_tex_pos = vec2<i32>(in.position.xy - view.viewport.xy);
    let ssao = textureLoad(screen_space_ambient_occlusion_texture, ssao_tex_pos, 0i).r;
    let ssao_multibounce = ssao_multibounce(ssao, pbr_input.material.base_color.rgb);
    diffuse_occlusion = min(diffuse_occlusion, ssao_multibounce);
}
    pbr_input.diffuse_occlusion = diffuse_occlusion;
    pbr_input.specular_occlusion = specular_occlusion;

    var out: FragmentOutput;
    var color = apply_pbr_lighting(pbr_input);

    // Planar reflection: water mirrors the hall, polished concrete blurs it.
    let screen = in.position.xy / view.main_pass_viewport.zw;
    let fresnel = pow(1.0 - NdotV, 5.0);
    let f_water = 0.05 + (1.0 - 0.05) * fresnel;
    let f_polish = 0.04 + (1.0 - 0.04) * fresnel;
    let blur = clamp(pbr_input.material.perceptual_roughness, 0.0, 1.0);
    let radius = blur * blur * 0.12 + 0.0016;
    let offset = (n_world.xz) * 0.35 * (view.main_pass_viewport.w / view.main_pass_viewport.z + 0.0);
    var refl = vec3<f32>(0.0);
    var total = 0.0;
    let taps = select(12, 9, blur < 0.1);
    for (var i = 0; i < taps; i++) {
        let a = f32(i) * 2.39996;
        let r = sqrt((f32(i) + 0.5) / f32(taps)) * radius;
        let d = vec2<f32>(cos(a), sin(a)) * r * vec2<f32>(1.0, view.main_pass_viewport.z / view.main_pass_viewport.w);
        // Lamps are far brighter than anything else: cap them so that their edges stay soft.
        refl += min(textureSampleLevel(reflect_tex, reflect_sampler, screen + offset * 0.03 + d, 0.0).rgb, vec3<f32>(6.0));
        total += 1.0;
    }
    refl = refl / total;
    let weight = reflective * (film * (0.4 + 0.6 * thick) * f_water + polished_amount * f_polish * 0.55 * (1.0 - blur));
    color = vec4<f32>(color.rgb + refl * weight, color.a);

    out.color = main_pass_post_lighting_processing(pbr_input, color);
    return out;
}
