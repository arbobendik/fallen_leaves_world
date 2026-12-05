const PI: f32 = 3.14159265359;

const LIGHT_TYPE_POINT: u32 = 0u;
const LIGHT_TYPE_DIRECTIONAL: u32 = 1u;
const LIGHT_TYPE_SPOT: u32 = 2u;

struct LightData {
    position: vec3<f32>,
    light_type: u32,
    direction: vec3<f32>,
    intensity: f32,
    color: vec3<f32>,
    inner_cone_cos: f32,
    outer_cone_cos: f32,
    attenuation_radius: f32,
    _padding: vec2<f32>,
}

// frame uniforms (view, proj, lights)
struct FrameUniforms {
    view: mat4x4<f32>,
    proj: mat4x4<f32>,
    lights: array<LightData, 8>,
    num_lights: u32,
    ambient_intensity: f32,
    show_erosion: u32,
    latest_slot: u32,
    world_height: f32,
    water_frac: f32,
    _pad1: f32,
    _pad2: f32,
}

struct Cell {
    terrain: f32,
    water: f32,
    sediment: f32,
    hardness: f32,
    flux: array<f32, 6>,
}

@group(0) @binding(0)
var<uniform> frame: FrameUniforms;

// obj uniforms (transform, scale, color, pbr prop)
struct ObjectUniforms {
    transform: mat4x4<f32>,
    ntransform: mat3x3<f32>,
    scale: mat3x3<f32>,
    color: vec4<f32>,
    metallic: f32,
    roughness: f32,
    _pad0: vec2<f32>,
    emissive: vec4<f32>,
    has_normal_map: f32,
    has_metallic_roughness_map: f32,
    has_ao_map: f32,
    has_emissive_map: f32,
}

@group(1) @binding(0)
var<uniform> object: ObjectUniforms;

// albedo texture/ sampler
@group(2) @binding(0)
var t_diffuse: texture_2d<f32>;
@group(2) @binding(1)
var s_diffuse: sampler;

// texture maps
@group(3) @binding(0)
var t_normal: texture_2d<f32>;
@group(3) @binding(1)
var s_normal: sampler;
@group(3) @binding(2)
var t_metallic_roughness: texture_2d<f32>;
@group(3) @binding(3)
var s_metallic_roughness: sampler;
@group(3) @binding(4)
var t_ao: texture_2d<f32>;
@group(3) @binding(5)
var s_ao: sampler;
@group(3) @binding(6)
var t_emissive: texture_2d<f32>;
@group(3) @binding(7)
var s_emissive: sampler;
@group(3) @binding(8) var<storage, read> cells_a: array<Cell>;
@group(3) @binding(9) var<storage, read> cells_b: array<Cell>;
@group(3) @binding(10) var<storage, read> neighbor_ids: array<i32>;
@group(3) @binding(11) var<storage, read> cell_pos: array<f32>;

// unit sphere rise per height unit;; mean chord 0.0024 / p90 land slope 13.8 per chord, so p90 slopes light at 45 degrees
const RELIEF_SCALE: f32 = 0.000174;

fn relief_point(cell: u32) -> vec3<f32> {
    let terrain = select(cells_a[cell].terrain, cells_b[cell].terrain, frame.latest_slot == 1u);
    let p = vec3<f32>(cell_pos[cell * 3u], cell_pos[cell * 3u + 1u], cell_pos[cell * 3u + 2u]);
    return p * (1.0 + RELIEF_SCALE * terrain);
}

// newell normal of the ring lifted by terrain;; rings run ccw seen from outside, pentagons leave slot 5 at -1
fn relief_normal(cell: u32) -> vec3<f32> {
    let center = relief_point(cell);
    let count = select(6u, 5u, neighbor_ids[cell * 6u + 5u] < 0);
    var normal = vec3<f32>(0.0);
    for (var k = 0u; k < count; k++) {
        let a = relief_point(u32(neighbor_ids[cell * 6u + k])) - center;
        let b = relief_point(u32(neighbor_ids[cell * 6u + (k + 1u) % count])) - center;
        normal += cross(a, b);
    }
    return normal;
}

// vert in
struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) tex_coord: vec2<f32>,
    @location(2) normal: vec3<f32>,
}

// vertex out/ frag in
struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) tex_coord: vec2<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) world_pos: vec3<f32>,
    @location(3) vert_color: vec4<f32>,
    @location(4) view_pos: vec3<f32>,
}

// pbr brdf
// norm distrib (ggx/ trowbridge-reitz)
fn distribution_ggx(N: vec3<f32>, H: vec3<f32>, roughness: f32) -> f32 {
    let a = roughness * roughness;
    let a2 = a * a;
    let NdotH = max(dot(N, H), 0.0);
    let NdotH2 = NdotH * NdotH;

    var denom = (NdotH2 * (a2 - 1.0) + 1.0);
    denom = PI * denom * denom;

    return a2 / max(denom, 0.0001);
}

// smiths schlick-ggx
fn geometry_schlick_ggx(NdotV: f32, roughness: f32) -> f32 {
    let r = (roughness + 1.0);
    let k = (r * r) / 8.0;  // Direct lighting

    return NdotV / (NdotV * (1.0 - k) + k);
}

fn geometry_smith(N: vec3<f32>, V: vec3<f32>, L: vec3<f32>, roughness: f32) -> f32 {
    let NdotV = max(dot(N, V), 0.0);
    let NdotL = max(dot(N, L), 0.0);
    let ggx2 = geometry_schlick_ggx(NdotV, roughness);
    let ggx1 = geometry_schlick_ggx(NdotL, roughness);

    return ggx1 * ggx2;
}

// fresnel (schlick approx)
fn fresnel_schlick(cos_theta: f32, F0: vec3<f32>) -> vec3<f32> {
    return F0 + (1.0 - F0) * pow(clamp(1.0 - cos_theta, 0.0, 1.0), 5.0);
}

// attenuation
fn calculate_point_attenuation(dist: f32, radius: f32) -> f32 {
    // smooth falloff;; reaches zero at attenuation radius
    let normalized_dist = clamp(dist / radius, 0.0, 1.0);
    let attenuation = 1.0 - normalized_dist * normalized_dist;
    return attenuation * attenuation;
}

fn calculate_spot_attenuation(
    L: vec3<f32>,
    spot_direction: vec3<f32>,
    dist: f32,
    inner_cone_cos: f32,
    outer_cone_cos: f32,
    radius: f32
) -> f32 {
    // angular attenuation
    let cos_angle = dot(-L, spot_direction);
    let angular_attenuation = clamp(
        (cos_angle - outer_cone_cos) / max(inner_cone_cos - outer_cone_cos, 0.0001),
        0.0,
        1.0
    );

    // dist attenuation
    let dist_attenuation = calculate_point_attenuation(dist, radius);

    return angular_attenuation * angular_attenuation * dist_attenuation;
}

// vert shader

@vertex
fn vs_main(vertex: VertexInput) -> VertexOutput {
    var out: VertexOutput;

    let scaled_pos = object.scale * vertex.position;
    let world_pos = object.transform * vec4<f32>(scaled_pos, 1.0);

    out.clip_position = frame.proj * frame.view * world_pos;
    out.world_pos = world_pos.xyz;
    out.world_normal = normalize(object.ntransform * vertex.normal);

    let view_pos = frame.view * world_pos;
    out.view_pos = view_pos.xyz / view_pos.w;

    var height_u = vertex.tex_coord.x;
    let cell = u32(vertex.tex_coord.y);
    if (frame.show_erosion != 0u && cell < arrayLength(&cells_a)) {
        let terrain = select(
            cells_a[cell].terrain,
            cells_b[cell].terrain,
            frame.latest_slot == 1u,
        );
        height_u = clamp(terrain / max(frame.world_height, 0.0001), 0.0, 1.0);
    }
    if (cell < arrayLength(&cells_a)) {
        out.world_normal = normalize(object.ntransform * relief_normal(cell));
    }
    out.tex_coord = vec2<f32>(height_u, 0.5);
    out.vert_color = vec4<f32>(1.0, 1.0, 1.0, 1.0);

    return out;
}

fn srgb_channel(c: f32) -> f32 {
    if (c <= 0.04045) {
        return c / 12.92;
    }
    return pow((c + 0.055) / 1.055, 2.4);
}

// inverse of srgb_channel;; kiss3d picks a non srgb surface, so lit linear color is encoded here
fn srgb_encode(c: f32) -> f32 {
    if (c <= 0.0031308) {
        return c * 12.92;
    }
    return 1.055 * pow(c, 1.0 / 2.4) - 0.055;
}

fn srgb_byte(r: f32, g: f32, b: f32) -> vec3<f32> {
    let c = vec3<f32>(r, g, b) / 255.0;
    return vec3<f32>(srgb_channel(c.r), srgb_channel(c.g), srgb_channel(c.b));
}

fn lerp_byte(a: vec3<f32>, b: vec3<f32>, t: f32) -> vec3<f32> {
    return a + (b - a) * clamp(t, 0.0, 1.0);
}

fn height_ramp(height_u: f32) -> vec3<f32> {
    let u = clamp(height_u, 0.0, 1.0);
    let water = frame.water_frac;
    // stops sampled from the orbis multiplex hydraulic erosion timelapse (youtube wsUNV1B81aQ);; keep in sync with height_ramp_image
    let deep = srgb_byte(26.0, 19.0, 63.0);
    let shallow = srgb_byte(122.0, 207.0, 218.0);
    if (water >= 1.0 || u < water) {
        let t = select(1.0, min(u / max(water, 0.00001), 1.0), water > 0.0);
        return lerp_byte(deep, shallow, t);
    }
    let land = clamp((u - water) / max(1.0 - water, 0.00001), 0.0, 1.0);
    let c0 = srgb_byte(34.0, 157.0, 90.0);
    let c1 = srgb_byte(19.0, 97.0, 33.0);
    let c2 = srgb_byte(114.0, 190.0, 80.0);
    let c3 = srgb_byte(219.0, 232.0, 100.0);
    let c4 = srgb_byte(243.0, 202.0, 90.0);
    if (land < 0.22) {
        return lerp_byte(c0, c1, land / 0.22);
    }
    if (land < 0.48) {
        return lerp_byte(c1, c2, (land - 0.22) / 0.26);
    }
    if (land < 0.74) {
        return lerp_byte(c2, c3, (land - 0.48) / 0.26);
    }
    return lerp_byte(c3, c4, (land - 0.74) / 0.26);
}

// frag shader 
@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    let ramp = height_ramp(in.tex_coord.x);
    let base_color = in.vert_color * object.color;
    let albedo = ramp * base_color.rgb;
    let albedo_tex = vec4<f32>(ramp, base_color.a);

    var metallic = object.metallic;
    var roughness = object.roughness;

    if object.has_metallic_roughness_map > 0.5 {
        let mr = textureSample(t_metallic_roughness, s_metallic_roughness, in.tex_coord);
        // glTF convention == b: metallic;; g: roughness
        metallic = mr.b;
        roughness = mr.g;
    }

    // clamp roughness prevents artifacts
    roughness = clamp(roughness, 0.04, 1.0);

    var N = normalize(in.world_normal);

    if object.has_normal_map > 0.5 {
        let normal_sample = textureSample(t_normal, s_normal, in.tex_coord).rgb;
        let tangent_normal = normal_sample * 2.0 - 1.0;

        var tangent: vec3<f32>;
        let c1 = cross(N, vec3<f32>(0.0, 0.0, 1.0));
        let c2 = cross(N, vec3<f32>(0.0, 1.0, 0.0));
        if length(c1) > length(c2) {
            tangent = normalize(c1);
        } else {
            tangent = normalize(c2);
        }
        let bitangent = normalize(cross(N, tangent));
        let TBN = mat3x3<f32>(tangent, bitangent, N);
        N = normalize(TBN * tangent_normal);
    }

    let view_mat3 = mat3x3<f32>(
        frame.view[0].xyz,
        frame.view[1].xyz,
        frame.view[2].xyz
    );
    let N_view = normalize(view_mat3 * N);

    // smpl ambient occlusion
    var ao = 1.0;
    if object.has_ao_map > 0.5 {
        ao = textureSample(t_ao, s_ao, in.tex_coord).r;
    }

    // smpl emissive
    var emissive = object.emissive.rgb;
    if object.has_emissive_map > 0.5 {
        let emissive_sample = textureSample(t_emissive, s_emissive, in.tex_coord).rgb;
        emissive = emissive * emissive_sample;
    }

    // view vec in view space
    let V = normalize(-in.view_pos);
    let F0 = mix(vec3<f32>(0.04), albedo, metallic);
    var Lo = vec3<f32>(0.0);

    for (var i = 0u; i < frame.num_lights; i++) {
        let light = frame.lights[i];

        // light direction/ attenuation based on light type
        var L: vec3<f32>;
        var attenuation: f32 = 1.0;
        var light_intensity = light.intensity;

        if light.light_type == LIGHT_TYPE_POINT {
            let light_pos_view = (frame.view * vec4<f32>(light.position, 1.0)).xyz;
            let light_vec = light_pos_view - in.view_pos;
            let dist = length(light_vec);
            L = normalize(light_vec);
            attenuation = calculate_point_attenuation(dist, light.attenuation_radius);
        } else if light.light_type == LIGHT_TYPE_DIRECTIONAL {
            let light_dir_view = normalize(view_mat3 * light.direction);
            L = -light_dir_view;  
        } else {
            let light_pos_view = (frame.view * vec4<f32>(light.position, 1.0)).xyz;
            let light_dir_view = normalize(view_mat3 * light.direction);
            let light_vec = light_pos_view - in.view_pos;
            let dist = length(light_vec);
            L = normalize(light_vec);
            attenuation = calculate_spot_attenuation(
                L,
                light_dir_view,
                dist,
                light.inner_cone_cos,
                light.outer_cone_cos,
                light.attenuation_radius
            );
        }

        if attenuation <= 0.0 {
            continue;
        }

        let H = normalize(V + L);

        // cook-torrance BRDF
        let NDF = distribution_ggx(N_view, H, roughness);
        let G = geometry_smith(N_view, V, L, roughness);
        let F = fresnel_schlick(max(dot(H, V), 0.0), F0);

        // specular contrib
        let numerator = NDF * G * F;
        let denominator = 4.0 * max(dot(N_view, V), 0.0) * max(dot(N_view, L), 0.0) + 0.0001;
        let specular = numerator / denominator;

        // energy conservation:: diffuse + specular = 1
        let kS = F;
        var kD = vec3<f32>(1.0) - kS;
        kD *= 1.0 - metallic;  

        // light calc
        let NdotL_raw = dot(N_view, L);
        let NdotL = max(NdotL_raw, 0.0);

        // half lambert wrapped diffuse for softer shadows on back facing triangles
        let wrap = 0.2;
        let NdotL_wrapped = (NdotL_raw * (1.0 - wrap) + wrap);
        let diffuse_wrap = max(NdotL_wrapped, 0.0);

        // lighting + light color
        let radiance = light.color * light_intensity * attenuation;
        let diffuse_contrib = kD * albedo / PI * diffuse_wrap;
        let specular_contrib = specular * NdotL;
        Lo += (diffuse_contrib + specular_contrib) * radiance;
    }

    let ambient = vec3<f32>(frame.ambient_intensity) * albedo * ao;
    var color = ambient + Lo + emissive;
    color = vec3<f32>(srgb_encode(color.r), srgb_encode(color.g), srgb_encode(color.b));
    return vec4<f32>(color, albedo_tex.a);
}
