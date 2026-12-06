use image::{DynamicImage, ImageBuffer, Rgb};
use kiss3d::glamx::Mat4;
use kiss3d::prelude::*;
use kiss3d::resource::TextureManager;
use kiss3d::resource::vertex_index::VertexIndex;

use crate::erosion_view::ErosionDraw;
use crate::helpers;
use crate::hydro_erosion;
use crate::worldgen_pipeline::HexWorldPipelineRenderStruct;

const HEIGHT_RAMP_TEX: &str = "hex_height_ramp";
// nearest texel stays within 2 levels of the exact linear ramp
const RAMP_TEXELS: u32 = 4096;
const HEX_FAN_MAX_WS: i32 = 200;
const DETAIL_HEX_RADIUS: i32 = 150;
const DETAIL_SHELL: f32 = 1.0002;
const CHUNK_COUNT: usize = 20;
const SPIN_STEP: f32 = 0.005;
const DIST_STEP: f32 = 1.01;
const HOVER_EDGE_SHELL: f32 = 1.002;
const HOVER_TEXT_SCALE: f32 = 48.0;
// start-up lake fill passes per frame, one submit each
const START_FILL_PER_FRAME: u32 = 16;

#[derive(Default, Copy, Clone, PartialEq)]
pub enum RenderMode {
    #[default]
    PureSimplex,
    HexGlobe,
}

struct HexChunks {
    nodes: [SceneNode3d; CHUNK_COUNT],
    normals: [[f32; 3]; CHUNK_COUNT],
    detail: Option<DetailLod>,
    material: Rc<RefCell<Box<dyn Material3d>>>,
}

struct DetailLod {
    node: Option<SceneNode3d>,
    center: i32,
    seen: Vec<u32>,
    seen_gen: u32,
    order: Vec<i32>,
    dist: Vec<u16>,
}

enum ActiveView {
    Simplex,
    Hex(HexChunks),
}

struct LiveView {
    rig: SceneNode3d,
    kind: ActiveView,
    hover_cell: Option<i32>,
}

struct GlobeCamera<'a> {
    orbit: OrbitCamera3d,
    dragging: bool,
    seen_cursor: bool,
    cursor: Vec2,
    view: Rc<RefCell<LiveView>>,
    pipeline: &'a HexWorldPipelineRenderStruct,
}

impl<'a> GlobeCamera<'a> {
    fn new(
        radius: f32,
        view: Rc<RefCell<LiveView>>,
        pipeline: &'a HexWorldPipelineRenderStruct,
    ) -> Self {
        let eye_z = 3.0 * radius;
        let znear = (radius * 0.02).max(0.01);
        let zfar = (radius * 80.0).max(1000.0);
        let mut orbit = OrbitCamera3d::new_with_frustum(
            std::f32::consts::FRAC_PI_4,
            znear,
            zfar,
            Vec3::new(0.0, 0.0, eye_z),
            Vec3::ZERO,
        );
        orbit.rebind_rotate_button(None);
        orbit.rebind_drag_button(None);
        orbit.rebind_reset_key(None);
        let mut camera = Self {
            orbit,
            dragging: false,
            seen_cursor: false,
            cursor: Vec2::ZERO,
            view,
            pipeline,
        };
        camera.frame_radius(radius);
        camera
    }

    fn frame_radius(&mut self, radius: f32) {
        let eye_z = 3.0 * radius;
        self.orbit.set_min_dist(radius * 1.25);
        self.orbit.set_max_dist(radius * 40.0);
        self.orbit.set_dist(eye_z);
        self.orbit.set_at(Vec3::ZERO);
    }

    fn spin(&mut self, delta: Vec2) {
        let spin =
            Quat::from_rotation_y(delta.x * SPIN_STEP) * Quat::from_rotation_x(delta.y * SPIN_STEP);
        let mut view = self.view.borrow_mut();
        view.rig.rotate(spin);
        view.rig.set_position(Vec3::ZERO);
    }
}

impl<'a> Camera3d for GlobeCamera<'a> {
    fn handle_event(&mut self, canvas: &Canvas, event: &WindowEvent) {
        match *event {
            WindowEvent::Scroll(_, off, _) => {
                self.orbit
                    .set_dist(self.orbit.dist() * DIST_STEP.powf(off as f32));
                self.orbit.set_at(Vec3::ZERO);
            }
            WindowEvent::FramebufferSize(_, _) => {
                self.orbit.handle_event(canvas, event);
                self.orbit.set_at(Vec3::ZERO);
            }
            WindowEvent::MouseButton(MouseButton::Button1, Action::Press, _) => {
                self.dragging = true;
            }
            WindowEvent::MouseButton(MouseButton::Button1, Action::Release, _) => {
                self.dragging = false;
            }
            WindowEvent::CursorPos(x, y, _) => {
                let curr = Vec2::new(x as f32, y as f32);
                if self.dragging && self.seen_cursor {
                    self.spin(curr - self.cursor);
                }
                self.cursor = curr;
                self.seen_cursor = true;
            }
            _ => {}
        }
    }

    fn eye(&self) -> Vec3 {
        self.orbit.eye()
    }

    fn view_transform(&self) -> Pose3 {
        self.orbit.view_transform()
    }

    fn transformation(&self) -> Mat4 {
        self.orbit.transformation()
    }

    fn inverse_transformation(&self) -> Mat4 {
        self.orbit.inverse_transformation()
    }

    fn clip_planes(&self) -> (f32, f32) {
        self.orbit.clip_planes()
    }

    fn update(&mut self, canvas: &Canvas) {
        self.orbit.update(canvas);
        let eye = self.orbit.eye();
        let pick = if self.seen_cursor {
            let (w, h) = canvas.size();
            Some(self.unproject(self.cursor, Vec2::new(w as f32, h as f32)))
        } else {
            None
        };
        let mut view = self.view.borrow_mut();
        sync_view(&mut view, eye, self.pipeline, self.dragging);
        sync_hover(&mut view, pick, self.pipeline);
    }

    fn view_transform_pair(&self, pass: usize) -> (Pose3, Mat4) {
        self.orbit.view_transform_pair(pass)
    }
}

fn globe_radius(pipeline: &HexWorldPipelineRenderStruct) -> f32 {
    pipeline.ws as f32 * 0.4
}

fn add_globe_lights(scene: &mut SceneNode3d) {
    let key = Vec3::new(0.35, -1.0, 0.25);
    let color = Color::new(1.0, 1.0, 1.0, 1.0);
    scene.add_light(
        Light::directional(key)
            .with_intensity(2.2)
            .with_color(color),
    );
}

fn style_hex_node(node: &mut SceneNode3d, material: &Rc<RefCell<Box<dyn Material3d>>>) {
    node.set_color(Color::new(1.0, 1.0, 1.0, 1.0))
        .set_metallic(0.0)
        .set_roughness(0.92)
        .enable_backface_culling(true)
        .set_texture_with_name(HEIGHT_RAMP_TEX)
        .set_material(material.clone());
}

fn simplex_dots_gpu_mesh(pipeline: &HexWorldPipelineRenderStruct) -> Rc<RefCell<GpuMesh3d>> {
    let n = pipeline.n as usize;
    let noise_effect_coeff = 0.25;
    let dot_size = 0.05 / pipeline.ws as f32;
    let mut coords = Vec::with_capacity(n * 6);
    let mut faces = Vec::with_capacity(n * 8);

    for idx in pipeline.start_idx_pure_noise..=pipeline.end_idx_pure_noise {
        let i = idx as usize;
        let base = i * 3;
        let x = pipeline.cell_unit_sphere_pos[base];
        let y = pipeline.cell_unit_sphere_pos[base + 1];
        let z = pipeline.cell_unit_sphere_pos[base + 2];
        let r = 1.0 + noise_effect_coeff * pipeline.global_noise_data[i];
        let cx = x * r;
        let cy = y * r;
        let cz = z * r;
        let vert_idx_base = coords.len() as VertexIndex;
        coords.push(Vec3::new(cx + dot_size, cy, cz));
        coords.push(Vec3::new(cx - dot_size, cy, cz));
        coords.push(Vec3::new(cx, cy + dot_size, cz));
        coords.push(Vec3::new(cx, cy - dot_size, cz));
        coords.push(Vec3::new(cx, cy, cz + dot_size));
        coords.push(Vec3::new(cx, cy, cz - dot_size));
        faces.push([vert_idx_base, vert_idx_base + 2, vert_idx_base + 4]);
        faces.push([vert_idx_base, vert_idx_base + 4, vert_idx_base + 3]);
        faces.push([vert_idx_base, vert_idx_base + 3, vert_idx_base + 5]);
        faces.push([vert_idx_base, vert_idx_base + 5, vert_idx_base + 2]);
        faces.push([vert_idx_base + 1, vert_idx_base + 4, vert_idx_base + 2]);
        faces.push([vert_idx_base + 1, vert_idx_base + 2, vert_idx_base + 5]);
        faces.push([vert_idx_base + 1, vert_idx_base + 5, vert_idx_base + 3]);
        faces.push([vert_idx_base + 1, vert_idx_base + 3, vert_idx_base + 4]);
    }

    Rc::new(RefCell::new(GpuMesh3d::new(
        coords, faces, None, None, false,
    )))
}

fn spawn_pure_simplex_view(rig: &mut SceneNode3d, pipeline: &HexWorldPipelineRenderStruct) {
    let radius = globe_radius(pipeline);
    rig.add_mesh(simplex_dots_gpu_mesh(pipeline), Vec3::splat(radius))
        .set_color(Color::new(1.0, 1.0, 1.0, 1.0))
        .set_metallic(0.0)
        .set_roughness(0.92);
}

fn spawn_chunk_nodes(
    rig: &mut SceneNode3d,
    meshes: [Rc<RefCell<GpuMesh3d>>; CHUNK_COUNT],
    scale: f32,
    material: Rc<RefCell<Box<dyn Material3d>>>,
) -> HexChunks {
    let normals = helpers::ico_face_normals();
    let nodes = core::array::from_fn(|i| {
        let mut node = rig.add_mesh(meshes[i].clone(), Vec3::splat(scale));
        style_hex_node(&mut node, &material);
        node
    });
    HexChunks {
        nodes,
        normals,
        detail: None,
        material,
    }
}

// lerp in linear light, as the shader ramp did, so the srgb texels decode to the same colors
fn lerp_rgb(a: [u8; 3], b: [u8; 3], t: f32) -> [u8; 3] {
    let t = t.clamp(0.0, 1.0);
    let decode = |c: u8| {
        let c = c as f32 / 255.0;
        if c <= 0.04045 {
            c / 12.92
        } else {
            ((c + 0.055) / 1.055).powf(2.4)
        }
    };
    let encode = |c: f32| {
        let c = if c <= 0.0031308 {
            c * 12.92
        } else {
            1.055 * c.powf(1.0 / 2.4) - 0.055
        };
        (c * 255.0).round() as u8
    };
    core::array::from_fn(|i| encode(decode(a[i]) + (decode(b[i]) - decode(a[i])) * t))
}

fn sample_stops(stops: &[(f32, [u8; 3])], t: f32) -> [u8; 3] {
    let t = t.clamp(0.0, 1.0);
    let mut i = 0;
    while i + 1 < stops.len() && t > stops[i + 1].0 {
        i += 1;
    }
    let (t0, c0) = stops[i];
    let (t1, c1) = stops[i + 1];
    let span = (t1 - t0).max(1.0e-5);
    lerp_rgb(c0, c1, (t - t0) / span)
}

// palette is relative per world: land spans sea level to the highest initial cell, the sea fades
// exponentially over the depth of its shallowest tenth;; stops sampled from the orbis multiplex
// hydraulic erosion timelapse (youtube wsUNV1B81aQ)
fn height_ramp_image(pipeline: &HexWorldPipelineRenderStruct) -> DynamicImage {
    let sea = pipeline.water_lvl as f32;
    let mut heights = pipeline.global_noise_data[pipeline.n as usize..].to_vec();
    heights.sort_by(f32::total_cmp);
    let sea_glow = sea - heights[heights.partition_point(|h| *h <= sea) * 9 / 10];
    let land_span = (heights[heights.len() - 1] - sea).max(1.0e-5);
    let deep = [26u8, 19, 63];
    let shallow = [122u8, 207, 218];
    let land = [
        (0.00, [34u8, 157, 90]),
        (0.22, [19u8, 97, 33]),
        (0.48, [114u8, 190, 80]),
        (0.74, [219u8, 232, 100]),
        (1.00, [243u8, 202, 90]),
    ];
    DynamicImage::ImageRgb8(ImageBuffer::from_fn(RAMP_TEXELS, 1, |x, _| {
        let height = x as f32 / (RAMP_TEXELS - 1) as f32 * pipeline.world_height;
        let rgb = if height < sea {
            lerp_rgb(deep, shallow, ((height - sea) / sea_glow).exp())
        } else {
            sample_stops(&land, ((height - sea) / land_span).clamp(0.0, 1.0))
        };
        Rgb(rgb)
    }))
}

fn push_gpu_mesh(
    coords: Vec<Vec3>,
    faces: Vec<[VertexIndex; 3]>,
    uvs: Vec<Vec2>,
    normals: Option<Vec<Vec3>>,
) -> Rc<RefCell<GpuMesh3d>> {
    Rc::new(RefCell::new(GpuMesh3d::new(
        coords,
        faces,
        normals,
        Some(uvs),
        false,
    )))
}

fn hex_fan_chunk_meshes(
    pipeline: &HexWorldPipelineRenderStruct,
    cell_face: &[u8],
) -> [Rc<RefCell<GpuMesh3d>>; CHUNK_COUNT] {
    let n = pipeline.n as usize;
    let verts = &pipeline.hex_verts;
    let tans = &pipeline.norm_height;
    let idx = &pipeline.tri_faces_idxs;
    let mut coords = vec![Vec::new(); CHUNK_COUNT];
    let mut uvs = vec![Vec::new(); CHUNK_COUNT];
    let mut faces = vec![Vec::new(); CHUNK_COUNT];
    let mut remap = vec![-1i32; n * 7];

    for cell in 0..n {
        let chunk = cell_face[cell] as usize;
        let cnt = pipeline.neighbor_cnt[cell] as usize;
        let remap_vert = |v: u32,
                          coords: &mut [Vec<Vec3>],
                          uvs: &mut [Vec<Vec2>],
                          remap: &mut [i32]|
         -> VertexIndex {
            let v = v as usize;
            if remap[v] >= 0 {
                return remap[v] as VertexIndex;
            }
            let dst = coords[chunk].len() as i32;
            remap[v] = dst;
            let o = v * 3;
            coords[chunk].push(Vec3::new(verts[o], verts[o + 1], verts[o + 2]));
            uvs[chunk].push(Vec2::new(tans[v], (v / 7) as f32));
            dst as VertexIndex
        };
        for t in 0..cnt {
            let base = cell * 18 + t * 3;
            let a = idx[base];
            let b = idx[base + 1];
            let c = idx[base + 2];
            if a == b && b == c {
                continue;
            }
            let ia = remap_vert(a, &mut coords, &mut uvs, &mut remap);
            let ib = remap_vert(b, &mut coords, &mut uvs, &mut remap);
            let ic = remap_vert(c, &mut coords, &mut uvs, &mut remap);
            faces[chunk].push([ia, ib, ic]);
        }
        for v in cell * 7..cell * 7 + 7 {
            remap[v] = -1;
        }
    }

    core::array::from_fn(|i| {
        push_gpu_mesh(
            core::mem::take(&mut coords[i]),
            core::mem::take(&mut faces[i]),
            core::mem::take(&mut uvs[i]),
            None,
        )
    })
}

// each hex is cut into 2 triangles per neighbor from its centre, edge midpoints and corners, all points of the compact
// surface (the shader lifts each by the mean of its cells), so the fans cover the compact mesh exactly, shell above it
fn hex_fan_cells_mesh(
    pipeline: &HexWorldPipelineRenderStruct,
    cells: &[i32],
) -> Rc<RefCell<GpuMesh3d>> {
    let pos = |i: i32| {
        let o = i as usize * 3;
        let p = &pipeline.cell_unit_sphere_pos;
        Vec3::new(p[o], p[o + 1], p[o + 2])
    };
    let mut coords = Vec::with_capacity(cells.len() * 13);
    let mut uvs = Vec::with_capacity(cells.len() * 13);
    let mut faces = Vec::with_capacity(cells.len() * 12);

    for &cell in cells {
        let cnt = pipeline.neighbor_cnt[cell as usize] as usize;
        let ring = &pipeline.neighbor_ids[cell as usize * 6..cell as usize * 6 + cnt];
        let (c, base) = (pos(cell), coords.len() as u32);
        coords.push(c * DETAIL_SHELL);
        for k in 0..cnt {
            let (a, b) = (pos(ring[k]), pos(ring[(k + 1) % cnt]));
            coords.push((c + a) * 0.5 * DETAIL_SHELL);
            coords.push((c + a + b) / 3.0 * DETAIL_SHELL);
        }
        uvs.resize(coords.len(), Vec2::new(pipeline.norm_height[cell as usize * 7], cell as f32));
        for k in 0..cnt {
            let (mid, corner, next) = (base + 1 + 2 * k as u32, base + 2 + 2 * k as u32, base + 1 + 2 * ((k + 1) % cnt) as u32);
            for [i, j] in [[mid, corner], [corner, next]] {
                let outward = (coords[i as usize] - c).cross(coords[j as usize] - c).dot(c) > 0.0;
                faces.push(if outward { [base, i, j] } else { [base, j, i] });
            }
        }
    }

    push_gpu_mesh(coords, faces, uvs, None)
}

fn compact_chunk_meshes(
    pipeline: &HexWorldPipelineRenderStruct,
    cell_face: &[u8],
) -> [Rc<RefCell<GpuMesh3d>>; CHUNK_COUNT] {
    let n = pipeline.n as usize;
    let mut buckets: [Vec<[u32; 3]>; CHUNK_COUNT] = core::array::from_fn(|_| Vec::new());
    for i in 0..n {
        let cnt = pipeline.neighbor_cnt[i] as usize;
        let nb = i * 6;
        for k in 0..cnt {
            let a = pipeline.neighbor_ids[nb + k] as u32;
            let b = pipeline.neighbor_ids[nb + (k + 1) % cnt] as u32;
            if (i as u32) < a && (i as u32) < b {
                let i0 = i as u32;
                let p0 = [
                    pipeline.cell_unit_sphere_pos[i * 3],
                    pipeline.cell_unit_sphere_pos[i * 3 + 1],
                    pipeline.cell_unit_sphere_pos[i * 3 + 2],
                ];
                let p1 = [
                    pipeline.cell_unit_sphere_pos[a as usize * 3],
                    pipeline.cell_unit_sphere_pos[a as usize * 3 + 1],
                    pipeline.cell_unit_sphere_pos[a as usize * 3 + 2],
                ];
                let p2 = [
                    pipeline.cell_unit_sphere_pos[b as usize * 3],
                    pipeline.cell_unit_sphere_pos[b as usize * 3 + 1],
                    pipeline.cell_unit_sphere_pos[b as usize * 3 + 2],
                ];
                let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
                let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
                let cross = [
                    e1[1] * e2[2] - e1[2] * e2[1],
                    e1[2] * e2[0] - e1[0] * e2[2],
                    e1[0] * e2[1] - e1[1] * e2[0],
                ];
                let outward = cross[0] * p0[0] + cross[1] * p0[1] + cross[2] * p0[2];
                let tri = if outward < 0.0 {
                    [i0, b, a]
                } else {
                    [i0, a, b]
                };
                buckets[cell_face[i] as usize].push(tri);
            }
        }
    }

    core::array::from_fn(|chunk| {
        let tris = &buckets[chunk];
        let mut remap = vec![-1i32; n];
        let mut coords = Vec::with_capacity(tris.len());
        let mut uvs = Vec::with_capacity(tris.len());
        let mut faces = Vec::with_capacity(tris.len());
        for tri in tris {
            let mut out = [0 as VertexIndex; 3];
            for k in 0..3 {
                let v = tri[k] as usize;
                if remap[v] < 0 {
                    remap[v] = coords.len() as i32;
                    let o = v * 3;
                    coords.push(Vec3::new(
                        pipeline.cell_unit_sphere_pos[o],
                        pipeline.cell_unit_sphere_pos[o + 1],
                        pipeline.cell_unit_sphere_pos[o + 2],
                    ));
                    uvs.push(Vec2::new(pipeline.norm_height[v * 7], v as f32));
                }
                out[k] = remap[v] as VertexIndex;
            }
            faces.push(out);
        }
        let normals = coords.clone();
        push_gpu_mesh(coords, faces, uvs, Some(normals))
    })
}

fn empty_detail(n: usize) -> DetailLod {
    DetailLod {
        node: None,
        center: i32::MIN,
        seen: vec![0; n],
        seen_gen: 0,
        order: Vec::new(),
        dist: Vec::new(),
    }
}

fn sync_detail_lod(
    lod: &mut DetailLod,
    rig: &mut SceneNode3d,
    pipeline: &HexWorldPipelineRenderStruct,
    scale: f32,
    material: &Rc<RefCell<Box<dyn Material3d>>>,
) {
    let local = rig.inverse_rotation().mul_vec3(Vec3::Z);
    let cell = helpers::nearest_cell_idx(
        local.x,
        local.y,
        local.z,
        &pipeline.cell_unit_sphere_pos,
        pipeline.ws,
    );
    if cell == lod.center {
        return;
    }
    helpers::write_cell_disk(
        cell,
        DETAIL_HEX_RADIUS,
        &pipeline.neighbor_ids,
        &pipeline.neighbor_cnt,
        &mut lod.seen,
        &mut lod.seen_gen,
        &mut lod.order,
        &mut lod.dist,
    );
    if let Some(node) = lod.node.as_mut() {
        node.remove();
    }
    let mesh = hex_fan_cells_mesh(pipeline, &lod.order);
    let mut node = rig.add_mesh(mesh, Vec3::splat(scale));
    style_hex_node(&mut node, material);
    lod.node = Some(node);
    lod.center = cell;
}

fn spawn_hex_globe_view(
    rig: &mut SceneNode3d,
    pipeline: &HexWorldPipelineRenderStruct,
    material: Rc<RefCell<Box<dyn Material3d>>>,
) -> HexChunks {
    let radius = globe_radius(pipeline);
    TextureManager::get_global_manager(|tm| {
        tm.add_image(
            height_ramp_image(pipeline),
            HEIGHT_RAMP_TEX,
        );
    });

    let mut cell_face = vec![0u8; pipeline.n as usize];
    helpers::gen_cell_ico_face_data(&mut cell_face, pipeline.n, pipeline.ws);
    let meshes = if pipeline.ws <= HEX_FAN_MAX_WS {
        hex_fan_chunk_meshes(pipeline, &cell_face)
    } else {
        compact_chunk_meshes(pipeline, &cell_face)
    };
    let mut chunks = spawn_chunk_nodes(rig, meshes, radius, material);
    if pipeline.ws > HEX_FAN_MAX_WS {
        chunks.detail = Some(empty_detail(pipeline.n as usize));
    }
    chunks
}

fn cull_hex_chunks(chunks: &mut HexChunks, eye: Vec3, rot: Quat) {
    let eye_len = eye.length();
    let keep = -0.35 * eye_len;
    for i in 0..CHUNK_COUNT {
        let n = chunks.normals[i];
        let wn = rot.mul_vec3(Vec3::new(n[0], n[1], n[2]));
        let facing = wn.x * eye.x + wn.y * eye.y + wn.z * eye.z;
        chunks.nodes[i].set_visible(facing > keep);
    }
}

fn ray_sphere(origin: Vec3, dir: Vec3, radius: f32) -> Option<Vec3> {
    let a = dir.dot(dir);
    let b = 2.0 * origin.dot(dir);
    let c = origin.dot(origin) - radius * radius;
    let disc = b * b - 4.0 * a * c;
    if disc < 0.0 || a == 0.0 {
        return None;
    }
    let root = disc.sqrt();
    let t0 = (-b - root) / (2.0 * a);
    let t1 = (-b + root) / (2.0 * a);
    let t = if t0 >= 0.0 { t0 } else { t1 };
    if t < 0.0 {
        return None;
    }
    Some(origin + dir * t)
}

fn hovered_hex(
    view: &LiveView,
    origin: Vec3,
    dir: Vec3,
    pipeline: &HexWorldPipelineRenderStruct,
) -> Option<i32> {
    if !matches!(view.kind, ActiveView::Hex(_)) {
        return None;
    }
    let hit = ray_sphere(origin, dir, globe_radius(pipeline))?;
    let local = view.rig.inverse_rotation().mul_vec3(hit);
    Some(helpers::nearest_cell_idx(
        local.x,
        local.y,
        local.z,
        &pipeline.cell_unit_sphere_pos,
        pipeline.ws,
    ))
}

fn hex_boundary(pipeline: &HexWorldPipelineRenderStruct, cell: i32, rot: Quat) -> Polyline3d {
    let cell = cell as usize;
    let cnt = pipeline.neighbor_cnt[cell] as usize;
    let verts = &pipeline.hex_verts;
    let radius = globe_radius(pipeline) * HOVER_EDGE_SHELL;
    let mut vertices = Vec::with_capacity(cnt + 1);
    for i in 0..cnt {
        let o = (cell * 7 + 1 + i) * 3;
        let corner = Vec3::new(verts[o], verts[o + 1], verts[o + 2]) * radius;
        vertices.push(rot.mul_vec3(corner));
    }
    if let Some(first) = vertices.first().copied() {
        vertices.push(first);
    }
    Polyline3d::new(vertices)
        .with_color(RED)
        .with_width(2.0)
        .with_depth_bias(0.004)
}

fn sync_hover(
    view: &mut LiveView,
    pick: Option<(Vec3, Vec3)>,
    pipeline: &HexWorldPipelineRenderStruct,
) {
    view.hover_cell = pick.and_then(|(origin, dir)| hovered_hex(view, origin, dir, pipeline));
}

fn sync_view(
    view: &mut LiveView,
    eye: Vec3,
    pipeline: &HexWorldPipelineRenderStruct,
    dragging: bool,
) {
    let LiveView { rig, kind, .. } = view;
    if let ActiveView::Hex(chunks) = kind {
        cull_hex_chunks(chunks, eye, rig.rotation());
        if dragging {
            return;
        }
        let material = chunks.material.clone();
        if let Some(lod) = &mut chunks.detail {
            sync_detail_lod(lod, rig, pipeline, globe_radius(pipeline), &material);
        }
    }
}

fn open_view(
    scene: &mut SceneNode3d,
    mode: RenderMode,
    pipeline: &HexWorldPipelineRenderStruct,
    material: &Rc<RefCell<Box<dyn Material3d>>>,
) -> LiveView {
    add_globe_lights(scene);
    let mut rig = scene.add_group();
    rig.set_position(Vec3::ZERO);
    let kind = match mode {
        RenderMode::PureSimplex => {
            spawn_pure_simplex_view(&mut rig, pipeline);
            scene
                .add_light(Light::point(6.0).with_intensity(0.45))
                .set_position(Vec3::new(-2.0, 1.5, 2.5));
            ActiveView::Simplex
        }
        RenderMode::HexGlobe => {
            ActiveView::Hex(spawn_hex_globe_view(&mut rig, pipeline, material.clone()))
        }
    };
    LiveView {
        rig,
        kind,
        hover_cell: None,
    }
}

pub async fn render_hex_pipeline(pipeline: &HexWorldPipelineRenderStruct) {
    // kiss3d asks for default limits, whose 128 MiB storage binding is below the ws 767 cell buffer;; a hidden probe
    // window lets kiss3d pick its adapter and surface format, then the context is rebuilt on that adapter with the
    // adapter's own limits before the real window, so kiss3d's renderers and ours are built for the real format
    let probe = Window::new_hidden("globe_render").await;
    let format = probe.canvas().surface_format();
    let context = kiss3d::context::Context::get();
    let (instance, adapter) = ((*context.instance).clone(), (*context.adapter).clone());
    drop(context);
    // the last window going clears kiss3d's context and destroys its device, so the clones above are taken first
    drop(probe);
    let (device, queue) = adapter
        .request_device(&wgpu::DeviceDescriptor {
            label: Some("kiss3d device"),
            required_limits: adapter.limits(),
            ..Default::default()
        })
        .await
        .expect("Failed to create device");
    kiss3d::context::Context::init(instance, device, queue, adapter, format);
    let mut window = Window::new("globe_render").await;
    let mut erosion = hydro_erosion::create_erosion_buffers(pipeline);
    let draw = ErosionDraw::new(
        [&erosion.terrain_copy.cells[0], &erosion.terrain_copy.cells[1]],
        &erosion.neighbor_ids,
        &erosion.cell_pos,
        &erosion.state[0].terrain,
        pipeline.world_height,
        pipeline.water_lvl,
        erosion.terrain_copy.latest_slot(),
    );
    let height_material = draw.material();
    let mut erode = false;
    let mut hover_key = (i32::MIN, u32::MAX, false);
    let mut hover_height = 0.0f32;
    window.set_ambient(0.3);
    let radius = globe_radius(pipeline);
    let view = Rc::new(RefCell::new(LiveView {
        rig: SceneNode3d::empty(),
        kind: ActiveView::Simplex,
        hover_cell: None,
    }));
    let mut camera = GlobeCamera::new(radius, view.clone(), pipeline);
    let mut scene = SceneNode3d::empty();
    let mut render_mode = RenderMode::HexGlobe;
    *view.borrow_mut() = open_view(&mut scene, render_mode, pipeline, &height_material);
    let font = Font::default();

    let switch_render_mode = |curr_mode: RenderMode| {
        if curr_mode == RenderMode::PureSimplex {
            RenderMode::HexGlobe
        } else {
            RenderMode::PureSimplex
        }
    };

    while window.render_3d(&mut scene, &mut camera).await {
        for event in window.events().iter() {
            match event.value {
                WindowEvent::Key(Key::G, Action::Press, _) => {
                    render_mode = switch_render_mode(render_mode);
                    scene = SceneNode3d::empty();
                    camera.frame_radius(radius);
                    *view.borrow_mut() = open_view(&mut scene, render_mode, pipeline, &height_material);
                }
                WindowEvent::Key(Key::E, Action::Press, _) => erode = !erode,
                // steps start once the start-up lake fill is done
                WindowEvent::Key(Key::Space, Action::Press, _) if erosion.terrain_copy.fill_left == 0 => {
                    erosion.terrain_copy.step()
                }
                WindowEvent::Key(Key::H, Action::Press, _) => draw.toggle_source(),
                _ => {}
            }
        }
        // the lake surface fills over the first frames;; E and Space wait for it
        if erosion.terrain_copy.fill_start(START_FILL_PER_FRAME) {
            let (left, total) = (erosion.terrain_copy.fill_left, erosion.terrain_copy.fill_total);
            let text = format!("filling lakes: {} of {total} passes", total - left);
            window.draw_text(&text, Vec2::new(16.0, 64.0), 0.6 * HOVER_TEXT_SCALE, &font, WHITE);
        } else if erode {
            erosion.terrain_copy.step();
        }
        draw.set_latest_slot(erosion.terrain_copy.latest_slot());
        let mode = if draw.showing_erosion() { "erosion" } else { "noise" };
        let steps = format!("steps {}  {mode}", erosion.terrain_copy.steps);
        window.draw_text(&steps, Vec2::new(16.0, 16.0), HOVER_TEXT_SCALE, &font, WHITE);
        erosion.terrain_copy.poll_ledger();
        if let Some((at, l)) = erosion.terrain_copy.ledger_seen {
            // volumes in height units times mean chord squared;; closure checks the sediment, f32 sums
            let closure = (l[5] - l[1] + l[2] + l[3] + l[4]) / l[0].max(l[1]).max(f32::MIN_POSITIVE);
            let lines = [
                format!("ledger at step {at}  closure {closure:+.1e} of uplift or erosion (f32)"),
                format!("uplift {:.3e}  eroded {:.3e}  in transit {:.3e}", l[0], l[1], l[5]),
                format!("deposited land {:.3e}  sea {:.3e}  exported {:.3e}", l[2], l[3], l[4]),
            ];
            for (row, line) in lines.iter().enumerate() {
                let at = Vec2::new(16.0, 64.0 + 32.0 * row as f32);
                window.draw_text(line, at, 0.6 * HOVER_TEXT_SCALE, &font, WHITE);
            }
        }
        if let Some(cell) = view.borrow().hover_cell {
            let rot = view.borrow().rig.rotation();
            let boundary = hex_boundary(pipeline, cell, rot);
            window.draw_polyline(&boundary);
            let erosion_on = draw.showing_erosion();
            let key = (cell, erosion.terrain_copy.steps, erosion_on);
            if key != hover_key {
                hover_height = if erosion_on {
                    erosion
                        .terrain_copy
                        .read_terrain(cell as u32)
                        .unwrap_or(hover_height)
                } else {
                    pipeline.global_noise_data
                        [(pipeline.start_idx_height_adj_noise + cell) as usize]
                };
                hover_key = key;
            }
            let curr_cell_height_label = helpers::round_to(hover_height, 2).to_string();
            let label = cell.to_string();
            let advance = 0.56 * HOVER_TEXT_SCALE * label.len() as f32;
            let x = (window.width() as f32 - advance - 18.0).max(8.0);
            window.draw_text(&label, Vec2::new(x, 16.0), HOVER_TEXT_SCALE, &font, RED);
            window.draw_text(&curr_cell_height_label, Vec2::new(x, 56.0), HOVER_TEXT_SCALE, &font, GREEN);
        }
    }
}
