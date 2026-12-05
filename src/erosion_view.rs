use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::sync::Arc;

use kiss3d::camera::Camera3d;
use kiss3d::context::Context;
use kiss3d::glamx::{Mat3, Vec3};
use kiss3d::light::{LightCollection, LightType, MAX_LIGHTS};
use kiss3d::resource::vertex_index::VERTEX_INDEX_FORMAT;
use kiss3d::resource::{GpuData, GpuMesh3d, Material3d, RenderContext, Texture};
use kiss3d::scene::{InstancesBuffer3d, ObjectData3d};
use std::any::Any;

const VIEW_WGSL: &str = include_str!("shaders/erosion_view.wgsl");

#[repr(C)]
#[derive(Clone, Copy)]
struct GpuLight {
    position: [f32; 3],
    light_type: u32,
    direction: [f32; 3],
    intensity: f32,
    color: [f32; 3],
    inner_cone_cos: f32,
    outer_cone_cos: f32,
    attenuation_radius: f32,
    _padding: [f32; 2],
}

#[repr(C)]
struct FrameUniforms {
    view: [[f32; 4]; 4],
    proj: [[f32; 4]; 4],
    lights: [GpuLight; MAX_LIGHTS],
    num_lights: u32,
    ambient_intensity: f32,
    show_erosion: u32,
    latest_slot: u32,
    world_height: f32,
    water_frac: f32,
    _pad1: f32,
    _pad2: f32,
}

#[repr(C)]
struct ObjectUniforms {
    transform: [[f32; 4]; 4],
    ntransform: [[f32; 4]; 3],
    scale: [[f32; 4]; 3],
    color: [f32; 4],
    metallic: f32,
    roughness: f32,
    _pad0: [f32; 2],
    emissive: [f32; 4],
    has_normal_map: f32,
    has_metallic_roughness_map: f32,
    has_ao_map: f32,
    has_emissive_map: f32,
}

struct HeightGpuData {
    object_buffer: wgpu::Buffer,
    object_bind_group: wgpu::BindGroup,
    texture_bind_group: Option<wgpu::BindGroup>,
    texture_ptr: usize,
}

impl GpuData for HeightGpuData {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

struct ErosionHeightMaterial {
    pipeline_cull: wgpu::RenderPipeline,
    pipeline_no_cull: wgpu::RenderPipeline,
    frame_buffer: wgpu::Buffer,
    frame_bind_group: wgpu::BindGroup,
    pbr_bind_group: wgpu::BindGroup,
    texture_layout: wgpu::BindGroupLayout,
    object_layout: wgpu::BindGroupLayout,
    world_height: f32,
    water_frac: f32,
    show_erosion: Rc<Cell<u32>>,
    latest_slot: Rc<Cell<u32>>,
}

pub struct ErosionDraw {
    // one bit per cell in the detail disk, whose hex fans replace the compact mesh there
    disk: wgpu::Buffer,
    material: Rc<RefCell<Box<dyn Material3d>>>,
    show_erosion: Rc<Cell<u32>>,
    latest_slot: Rc<Cell<u32>>,
}

impl ErosionDraw {
    pub fn new(
        cells: [&wgpu::Buffer; 2],
        neighbor_ids: &wgpu::Buffer,
        cell_pos: &wgpu::Buffer,
        world_height: f32,
        water_lvl: i32,
        initial_slot: u32,
    ) -> Self {
        let show_erosion = Rc::new(Cell::new(1));
        let latest_slot = Rc::new(Cell::new(initial_slot));
        let water_frac = if world_height > 0.0 {
            (water_lvl as f32 / world_height).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let disk = Context::get().create_buffer(&wgpu::BufferDescriptor {
            label: Some("erosion_view_disk"),
            size: (cells[0].size() / 40).div_ceil(32) * 4,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let material = ErosionHeightMaterial::new(
            cells,
            neighbor_ids,
            cell_pos,
            &disk,
            world_height,
            water_frac,
            show_erosion.clone(),
            latest_slot.clone(),
        );
        Self {
            disk,
            material: Rc::new(RefCell::new(Box::new(material))),
            show_erosion,
            latest_slot,
        }
    }

    pub fn set_disk(&self, cells: &[i32]) {
        let mut bits = vec![0u32; self.disk.size() as usize / 4];
        for &c in cells {
            bits[c as usize / 32] |= 1 << (c % 32);
        }
        let bytes: Vec<u8> = bits.iter().flat_map(|b| b.to_ne_bytes()).collect();
        Context::get().queue.write_buffer(&self.disk, 0, &bytes);
    }

    pub fn material(&self) -> Rc<RefCell<Box<dyn Material3d>>> {
        self.material.clone()
    }

    pub fn toggle_source(&self) {
        self.show_erosion
            .set(u32::from(self.show_erosion.get() == 0));
    }

    pub fn set_latest_slot(&self, slot: u32) {
        self.latest_slot.set(slot);
    }

    pub fn showing_erosion(&self) -> bool {
        self.show_erosion.get() != 0
    }
}

impl ErosionHeightMaterial {
    fn new(
        cells: [&wgpu::Buffer; 2],
        neighbor_ids: &wgpu::Buffer,
        cell_pos: &wgpu::Buffer,
        disk: &wgpu::Buffer,
        world_height: f32,
        water_frac: f32,
        show_erosion: Rc<Cell<u32>>,
        latest_slot: Rc<Cell<u32>>,
    ) -> Self {
        debug_assert_eq!(std::mem::size_of::<GpuLight>(), 64);
        debug_assert_eq!(std::mem::size_of::<FrameUniforms>(), 672);
        debug_assert_eq!(std::mem::size_of::<ObjectUniforms>(), 224);
        let ctxt = Context::get();
        let frame_layout = ctxt.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("erosion_view_frame"),
            entries: &[uniform_entry(0, wgpu::ShaderStages::VERTEX_FRAGMENT, false)],
        });
        let object_layout = ctxt.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("erosion_view_object"),
            entries: &[uniform_entry(0, wgpu::ShaderStages::VERTEX_FRAGMENT, false)],
        });
        let texture_layout = ctxt.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("erosion_view_ramp"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let pbr_layout = ctxt.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("erosion_view_pbr"),
            entries: &[
                tex_entry(0),
                samp_entry(1),
                tex_entry(2),
                samp_entry(3),
                tex_entry(4),
                samp_entry(5),
                tex_entry(6),
                samp_entry(7),
                storage_entry(8),
                storage_entry(9),
                storage_entry(10),
                storage_entry(11),
                storage_entry(12),
            ],
        });
        let pipeline_layout = ctxt.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("erosion_view"),
            bind_group_layouts: &[
                Some(&frame_layout),
                Some(&object_layout),
                Some(&texture_layout),
                Some(&pbr_layout),
            ],
            immediate_size: 0,
        });
        let shader = ctxt.create_shader_module(Some("erosion_view"), VIEW_WGSL);
        let pos_attr = [wgpu::VertexAttribute {
            offset: 0,
            shader_location: 0,
            format: wgpu::VertexFormat::Float32x3,
        }];
        let uv_attr = [wgpu::VertexAttribute {
            offset: 0,
            shader_location: 1,
            format: wgpu::VertexFormat::Float32x2,
        }];
        let nrm_attr = [wgpu::VertexAttribute {
            offset: 0,
            shader_location: 2,
            format: wgpu::VertexFormat::Float32x3,
        }];
        let buffers = [
            wgpu::VertexBufferLayout {
                array_stride: 12,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &pos_attr,
            },
            wgpu::VertexBufferLayout {
                array_stride: 8,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &uv_attr,
            },
            wgpu::VertexBufferLayout {
                array_stride: 12,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &nrm_attr,
            },
        ];
        let create_pipeline = |cull: Option<wgpu::Face>, label: &str| {
            ctxt.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_main"),
                    buffers: &buffers,
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_main"),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: ctxt.surface_format,
                        blend: Some(wgpu::BlendState::REPLACE),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    strip_index_format: None,
                    front_face: wgpu::FrontFace::Ccw,
                    cull_mode: cull,
                    polygon_mode: wgpu::PolygonMode::Fill,
                    unclipped_depth: false,
                    conservative: false,
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: Context::depth_format(),
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::Less),
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState {
                    count: 1,
                    mask: !0,
                    alpha_to_coverage_enabled: false,
                },
                multiview_mask: None,
                cache: None,
            })
        };
        let frame_buffer = ctxt.create_buffer(&wgpu::BufferDescriptor {
            label: Some("erosion_view_frame"),
            size: std::mem::size_of::<FrameUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let frame_bind_group = ctxt.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("erosion_view_frame"),
            layout: &frame_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: frame_buffer.as_entire_binding(),
            }],
        });
        let normal_map = Texture::new_default_normal_map();
        let metallic_roughness_map = Texture::new_default_metallic_roughness_map();
        let ao_map = Texture::new_default_ao_map();
        let emissive_map = Texture::new_default_emissive_map();
        let pbr_bind_group = ctxt.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("erosion_view_pbr"),
            layout: &pbr_layout,
            entries: &[
                view_entry(0, &normal_map),
                sampler_entry(1, &normal_map),
                view_entry(2, &metallic_roughness_map),
                sampler_entry(3, &metallic_roughness_map),
                view_entry(4, &ao_map),
                sampler_entry(5, &ao_map),
                view_entry(6, &emissive_map),
                sampler_entry(7, &emissive_map),
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: cells[0].as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 9,
                    resource: cells[1].as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 10,
                    resource: neighbor_ids.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 11,
                    resource: cell_pos.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 12,
                    resource: disk.as_entire_binding(),
                },
            ],
        });
        Self {
            pipeline_cull: create_pipeline(Some(wgpu::Face::Back), "erosion_view_cull"),
            pipeline_no_cull: create_pipeline(None, "erosion_view"),
            frame_buffer,
            frame_bind_group,
            pbr_bind_group,
            texture_layout,
            object_layout,
            world_height,
            water_frac,
            show_erosion,
            latest_slot,
        }
    }
}

impl Material3d for ErosionHeightMaterial {
    fn create_gpu_data(&self) -> Box<dyn GpuData> {
        let ctxt = Context::get();
        let object_buffer = ctxt.create_buffer(&wgpu::BufferDescriptor {
            label: Some("erosion_view_object"),
            size: std::mem::size_of::<ObjectUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let object_bind_group = ctxt.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("erosion_view_object"),
            layout: &self.object_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: object_buffer.as_entire_binding(),
            }],
        });
        Box::new(HeightGpuData {
            object_buffer,
            object_bind_group,
            texture_bind_group: None,
            texture_ptr: 0,
        })
    }

    fn prepare(
        &mut self,
        pass: usize,
        transform: kiss3d::glamx::Pose3,
        scale: Vec3,
        camera: &mut dyn Camera3d,
        lights: &LightCollection,
        data: &ObjectData3d,
        gpu_data: &mut dyn GpuData,
        _viewport_width: u32,
        _viewport_height: u32,
    ) {
        let gpu_data = gpu_data
            .as_any_mut()
            .downcast_mut::<HeightGpuData>()
            .expect("erosion view gpu data");
        let (view, proj) = camera.view_transform_pair(pass);
        let mut gpu_lights = [GpuLight {
            position: [0.0; 3],
            light_type: 0,
            direction: [0.0, 0.0, -1.0],
            intensity: 0.0,
            color: [1.0, 1.0, 1.0],
            inner_cone_cos: 1.0,
            outer_cone_cos: 0.0,
            attenuation_radius: 100.0,
            _padding: [0.0; 2],
        }; MAX_LIGHTS];
        for (i, light) in lights.lights.iter().take(MAX_LIGHTS).enumerate() {
            let (light_type, inner_cone_cos, outer_cone_cos, attenuation_radius) = match &light
                .light_type
            {
                LightType::Point { attenuation_radius } => (0u32, 1.0, 0.0, *attenuation_radius),
                LightType::Directional(_) => (1u32, 1.0, 0.0, 0.0),
                LightType::Spot {
                    inner_cone_angle,
                    outer_cone_angle,
                    attenuation_radius,
                } => (
                    2u32,
                    inner_cone_angle.cos(),
                    outer_cone_angle.cos(),
                    *attenuation_radius,
                ),
            };
            gpu_lights[i] = GpuLight {
                position: light.world_position.into(),
                light_type,
                direction: light.world_direction.into(),
                intensity: light.intensity,
                color: light.color.into(),
                inner_cone_cos,
                outer_cone_cos,
                attenuation_radius,
                _padding: [0.0; 2],
            };
        }
        let frame = FrameUniforms {
            view: view.to_mat4().to_cols_array_2d(),
            proj: proj.to_cols_array_2d(),
            lights: gpu_lights,
            num_lights: lights.lights.len().min(MAX_LIGHTS) as u32,
            ambient_intensity: lights.ambient,
            show_erosion: self.show_erosion.get(),
            latest_slot: self.latest_slot.get(),
            world_height: self.world_height,
            water_frac: self.water_frac,
            _pad1: 0.0,
            _pad2: 0.0,
        };
        let n_cols = Mat3::from_quat(transform.rotation).to_cols_array_2d();
        let scale_cols = Mat3::from_diagonal(scale).to_cols_array_2d();
        let pad3 = |cols: [[f32; 3]; 3]| {
            [
                [cols[0][0], cols[0][1], cols[0][2], 0.0],
                [cols[1][0], cols[1][1], cols[1][2], 0.0],
                [cols[2][0], cols[2][1], cols[2][2], 0.0],
            ]
        };
        let color = data.color();
        let emissive = data.emissive();
        let object = ObjectUniforms {
            transform: transform.to_mat4().to_cols_array_2d(),
            ntransform: pad3(n_cols),
            scale: pad3(scale_cols),
            color: [color.r, color.g, color.b, color.a],
            metallic: data.metallic(),
            roughness: data.roughness(),
            _pad0: [0.0; 2],
            emissive: [emissive.r, emissive.g, emissive.b, emissive.a],
            has_normal_map: 0.0,
            has_metallic_roughness_map: 0.0,
            has_ao_map: 0.0,
            has_emissive_map: 0.0,
        };
        let ctxt = Context::get();
        ctxt.write_buffer(&self.frame_buffer, 0, pod_bytes(&frame));
        ctxt.write_buffer(&gpu_data.object_buffer, 0, pod_bytes(&object));
    }

    fn render(
        &mut self,
        _pass: usize,
        _transform: kiss3d::glamx::Pose3,
        _scale: Vec3,
        _camera: &mut dyn Camera3d,
        _lights: &LightCollection,
        data: &ObjectData3d,
        mesh: &mut GpuMesh3d,
        _instances: &mut InstancesBuffer3d,
        gpu_data: &mut dyn GpuData,
        render_pass: &mut wgpu::RenderPass<'_>,
        _context: &RenderContext,
    ) {
        if !data.surface_rendering_active() {
            return;
        }
        let gpu_data = gpu_data
            .as_any_mut()
            .downcast_mut::<HeightGpuData>()
            .expect("erosion view gpu data");
        let texture_ptr = Arc::as_ptr(data.texture()) as usize;
        if gpu_data.texture_bind_group.is_none() || gpu_data.texture_ptr != texture_ptr {
            let texture = data.texture();
            gpu_data.texture_bind_group = Some(Context::get().create_bind_group(
                &wgpu::BindGroupDescriptor {
                    label: Some("erosion_view_ramp"),
                    layout: &self.texture_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::TextureView(&texture.view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::Sampler(&texture.sampler),
                        },
                    ],
                },
            ));
            gpu_data.texture_ptr = texture_ptr;
        }

        mesh.coords().write().unwrap().load_to_gpu();
        mesh.uvs().write().unwrap().load_to_gpu();
        mesh.normals().write().unwrap().load_to_gpu();
        mesh.faces().write().unwrap().load_to_gpu();
        let coords = mesh.coords().read().unwrap();
        let uvs = mesh.uvs().read().unwrap();
        let normals = mesh.normals().read().unwrap();
        let faces = mesh.faces().read().unwrap();
        let Some(coords_buf) = coords.buffer() else {
            return;
        };
        let Some(uvs_buf) = uvs.buffer() else {
            return;
        };
        let Some(normals_buf) = normals.buffer() else {
            return;
        };
        let Some(faces_buf) = faces.buffer() else {
            return;
        };
        let pipeline = if data.backface_culling_enabled() {
            &self.pipeline_cull
        } else {
            &self.pipeline_no_cull
        };
        render_pass.set_pipeline(pipeline);
        render_pass.set_bind_group(0, &self.frame_bind_group, &[]);
        render_pass.set_bind_group(1, &gpu_data.object_bind_group, &[]);
        render_pass.set_bind_group(2, gpu_data.texture_bind_group.as_ref().unwrap(), &[]);
        render_pass.set_bind_group(3, &self.pbr_bind_group, &[]);
        render_pass.set_vertex_buffer(0, coords_buf.slice(..));
        render_pass.set_vertex_buffer(1, uvs_buf.slice(..));
        render_pass.set_vertex_buffer(2, normals_buf.slice(..));
        render_pass.set_index_buffer(faces_buf.slice(..), VERTEX_INDEX_FORMAT);
        render_pass.draw_indexed(0..mesh.num_indices(), 0, 0..1);
    }
}

fn uniform_entry(
    binding: u32,
    visibility: wgpu::ShaderStages,
    dynamic: bool,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: dynamic,
            min_binding_size: None,
        },
        count: None,
    }
}

fn tex_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn samp_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
        count: None,
    }
}

fn view_entry(binding: u32, texture: &Texture) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: wgpu::BindingResource::TextureView(&texture.view),
    }
}

fn sampler_entry(binding: u32, texture: &Texture) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: wgpu::BindingResource::Sampler(&texture.sampler),
    }
}

fn storage_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::VERTEX,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn pod_bytes<T>(value: &T) -> &[u8] {
    unsafe {
        std::slice::from_raw_parts((value as *const T).cast::<u8>(), std::mem::size_of::<T>())
    }
}
