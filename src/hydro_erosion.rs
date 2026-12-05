use kiss3d::context::Context;
use wgpu::util::DeviceExt;

#[allow(unused_imports)]
use crate::helpers::{dot_vec3, edge_tangent, read_pos_xyz, scale_vec3, sub_vec3, tangent_basis};
use crate::worldgen_pipeline::HexWorldPipelineRenderStruct;

const MISSING_SLOT: u32 = u32::MAX;
const COPY_WORKGROUP: u32 = 64;
// wgpu's default max_compute_workgroups_per_dimension
const MAX_GROUPS_X: u32 = 65535;
const COPY_TERRAIN_WGSL: &str = include_str!("shaders/copy_terrain.wgsl");

#[repr(C)]
#[derive(Clone, Copy)]
struct GpuCell {
    terrain: f32,
    water: f32,
    sediment: f32,
    hardness: f32,
    flux: [f32; 6],
}

pub struct ErosionStateBuffers {
    pub terrain: wgpu::Buffer,
    pub water: wgpu::Buffer,
    pub sediment: wgpu::Buffer,
    pub hardness: wgpu::Buffer,
    pub flux: wgpu::Buffer,
}

pub struct ErosionBuffers {
    pub neighbor_ids: wgpu::Buffer,
    pub neighbor_cnt: wgpu::Buffer,
    pub reverse_slot: wgpu::Buffer,
    pub pipe_length: wgpu::Buffer,
    pub cell_pos: wgpu::Buffer,
    pub state: [ErosionStateBuffers; 2],
    pub terrain_copy: TerrainCopy,
    // per cell: above sea level at start (the fixed land / sea split) and area in mean chords squared
    ledger_weight: Vec<(bool, f64)>,
    ledger_read: wgpu::Buffer,
    ledger_mapped: Option<std::sync::mpsc::Receiver<()>>,
}

pub struct TerrainCopy {
    pub pipeline: wgpu::ComputePipeline,
    pub gather: wgpu::ComputePipeline,
    pub bind_groups: [wgpu::BindGroup; 2],
    pub cell_count: u32,
    pub cells: [wgpu::Buffer; 2],
    pub steps: u32,
    read_slot: usize,
    readback: wgpu::Buffer,
    // kept alive for the sea-level uniform
    #[allow(dead_code)]
    sea_level: wgpu::Buffer,
}

struct ErosionHost {
    neighbor_ids: Vec<i32>,
    neighbor_cnt: Vec<u32>,
    reverse_slot: Vec<u32>,
    pipe_length: Vec<f32>,
    terrain: Vec<f32>,
    water: Vec<f32>,
    sediment: Vec<f32>,
    hardness: Vec<f32>,
    flux: Vec<f32>,
}

pub fn create_erosion_buffers(pipeline: &HexWorldPipelineRenderStruct) -> ErosionBuffers {
    let host = build_erosion_host(pipeline);
    let context = Context::get();
    let device = &context.device;
    let static_usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
    let state = [
        upload_state(device, "a", &host),
        upload_state(device, "b", &host),
    ];
    let neighbor_ids = upload(
        device,
        "erosion_neighbor_ids",
        &host.neighbor_ids,
        static_usage,
    );
    let neighbor_cnt = upload(
        device,
        "erosion_neighbor_cnt",
        &host.neighbor_cnt,
        static_usage,
    );
    let reverse_slot = upload(
        device,
        "erosion_reverse_slot",
        &host.reverse_slot,
        static_usage,
    );
    let pipe_length = upload(
        device,
        "erosion_pipe_length",
        &host.pipe_length,
        static_usage,
    );
    let cell_pos = upload(
        device,
        "erosion_cell_pos",
        &pipeline.cell_unit_sphere_pos,
        static_usage,
    );
    let cell_usage = static_usage | wgpu::BufferUsages::COPY_SRC;
    let cells = [
        upload(device, "erosion_cells_a", &pack_cells(&host), cell_usage),
        upload(device, "erosion_cells_b", &pack_cells(&host), cell_usage),
    ];
    let error_scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let terrain_copy = TerrainCopy::new(
        device,
        cells,
        &neighbor_ids,
        &pipe_length,
        &reverse_slot,
        host.terrain.len() as u32,
        pipeline.water_lvl as f32,
    );
    let ledger_read = device.create_buffer(&wgpu::BufferDescriptor { label: Some("erosion_ledger_read"), size: terrain_copy.cells[0].size(),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
    let mut buffers = ErosionBuffers {
        neighbor_ids,
        neighbor_cnt,
        reverse_slot,
        pipe_length,
        cell_pos,
        state,
        terrain_copy,
        ledger_weight: (0..host.terrain.len()).map(|c| {
            let (sum, count) = host.pipe_length[c * 6..c * 6 + 6].iter().fold((0.0, 0.0), |(s, k), &l| (s + l, k + f32::from(u8::from(l > 0.0))));
            (host.terrain[c] > pipeline.water_lvl as f32, ((sum / count) * (sum / count)) as f64)
        }).collect(),
        ledger_read,
        ledger_mapped: None,
    };
    check_terrain_copy(device, &context.queue, &buffers);
    // check writes slot 1;; the loaded terrain stays in slot 0 and that is what we draw
    buffers.terrain_copy.steps = 0;
    buffers.terrain_copy.read_slot = 0;
    if let Some(err) = block_on(error_scope.pop()) {
        panic!("erosion shader: {err}");
    }
    buffers
}

impl ErosionBuffers {
    // volumes of terrain on land, terrain at sea, sediment on land, sediment at sea, water;; a call starts the copy, later calls poll and return it once mapped
    pub fn ledger(&mut self) -> Option<[f64; 5]> {
        let context = Context::get();
        let Some(mapped) = &self.ledger_mapped else {
            let mut encoder = context.device.create_command_encoder(&Default::default());
            let cells = &self.terrain_copy.cells[self.terrain_copy.read_slot];
            encoder.copy_buffer_to_buffer(cells, 0, &self.ledger_read, 0, cells.size());
            context.queue.submit([encoder.finish()]);
            let (tx, rx) = std::sync::mpsc::channel();
            self.ledger_read.slice(..).map_async(wgpu::MapMode::Read, move |r| tx.send(r.expect("map the ledger")).unwrap());
            self.ledger_mapped = Some(rx);
            return None;
        };
        context.device.poll(wgpu::PollType::Poll).expect("poll the ledger");
        mapped.try_recv().ok()?;
        let mut sums = [0.0f64; 5];
        for (cell, &(land, area)) in self.ledger_read.slice(..).get_mapped_range().chunks_exact(40).zip(&self.ledger_weight) {
            let value = |k: usize| area * f32::from_ne_bytes(cell[k * 4..k * 4 + 4].try_into().unwrap()) as f64;
            (sums[usize::from(!land)], sums[2 + usize::from(!land)]) = (sums[usize::from(!land)] + value(0), sums[2 + usize::from(!land)] + value(2));
            sums[4] += value(1);
        }
        self.ledger_read.unmap();
        self.ledger_mapped = None;
        Some(sums)
    }
}

// shader module: compiled wgsl
// bindgroup layout: binds assignments to storage buffers and determines type of buffer (read;; read/ write)
// pipeline layout: groups bindgroup layouts
// compute pipeline: joins prev structures
impl TerrainCopy {
    fn new(
        device: &wgpu::Device,
        cells: [wgpu::Buffer; 2],
        neighbor_ids: &wgpu::Buffer,
        pipe_length: &wgpu::Buffer,
        reverse_slot: &wgpu::Buffer,
        cell_count: u32,
        sea_level: f32,
    ) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("erosion_step"),
            source: wgpu::ShaderSource::Wgsl(COPY_TERRAIN_WGSL.into()),
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("erosion_step"),
            // 0 -> src cells
            // 1 -> dst cells
            // 2 -> neighbor ids
            // 3 -> pipe lengths
            // 4 -> reverse slots
            // 5 -> sea level
            // 6 -> sediment leaving each cell, gathered by the second pass
            entries: &[
                storage_entry(0, true),
                storage_entry(1, false),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, true),
                uniform_entry(5),
                storage_entry(6, false),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("copy_terrain"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("erosion_step"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("erosion_step"),
            compilation_options: Default::default(),
            cache: None,
        });
        let gather = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("gather_sediment"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("gather_sediment"),
            compilation_options: Default::default(),
            cache: None,
        });
        let carry = upload(
            device,
            "erosion_sediment_carry",
            &vec![0.0f32; cell_count as usize * 2],
            wgpu::BufferUsages::STORAGE,
        );
        let sea_level = upload(
            device,
            "erosion_sea_level",
            &[sea_level, 0.0, 0.0, 0.0],
            wgpu::BufferUsages::UNIFORM,
        );
        let bind = |src: &wgpu::Buffer, dst: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("erosion_step"),
                layout: &layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: src.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: dst.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: neighbor_ids.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: pipe_length.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: reverse_slot.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: sea_level.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: carry.as_entire_binding(),
                    },
                ],
            })
        };
        let groups = [bind(&cells[0], &cells[1]), bind(&cells[1], &cells[0])];
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("erosion_height_readback"),
            size: std::mem::size_of::<f32>() as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            pipeline,
            gather,
            bind_groups: groups,
            cell_count,
            cells,
            steps: 0,
            read_slot: 0,
            readback,
            sea_level,
        }
    }

    pub fn read_terrain(&self, cell: u32) -> Option<f32> {
        if cell >= self.cell_count {
            return None;
        }
        let context = Context::get();
        let offset = cell as u64 * std::mem::size_of::<GpuCell>() as u64;
        let mut encoder = context
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("erosion_height_readback"),
            });
        encoder.copy_buffer_to_buffer(&self.cells[self.read_slot], offset, &self.readback, 0, 4);
        context.queue.submit([encoder.finish()]);
        let (tx, rx) = std::sync::mpsc::channel();
        self.readback
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                let _ = tx.send(result);
            });
        context
            .device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("wait for the erosion height");
        rx.recv().expect("erosion height callback").ok()?;
        let bytes = self.readback.slice(..).get_mapped_range();
        let height = f32::from_ne_bytes(bytes[0..4].try_into().unwrap());
        drop(bytes);
        self.readback.unmap();
        Some(height)
    }

    pub fn step(&mut self) {
        let context = Context::get();
        let mut encoder = context
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("erosion_step"),
            });
        self.dispatch(&mut encoder, self.read_slot);
        context.queue.submit([encoder.finish()]);
        self.read_slot ^= 1;
        self.steps += 1;
    }

    pub fn latest_slot(&self) -> u32 {
        self.read_slot as u32
    }

    fn dispatch(&self, encoder: &mut wgpu::CommandEncoder, read_slot: usize) {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("copy_terrain"),
            timestamp_writes: None,
        });
        // rows of at most MAX_GROUPS_X workgroups;; the shader rebuilds the cell index from both axes
        let groups = self.cell_count.div_ceil(COPY_WORKGROUP);
        let rows = groups.div_ceil(MAX_GROUPS_X);
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bind_groups[read_slot], &[]);
        pass.dispatch_workgroups(groups.div_ceil(rows), rows, 1);
        pass.set_pipeline(&self.gather);
        pass.dispatch_workgroups(groups.div_ceil(rows), rows, 1);
    }
}

fn uniform_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn check_terrain_copy(device: &wgpu::Device, queue: &wgpu::Queue, buffers: &ErosionBuffers) {
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("erosion_step_readback"),
        size: std::mem::size_of::<GpuCell>() as u64,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("erosion_step"),
    });
    buffers.terrain_copy.dispatch(&mut encoder, 0);
    encoder.copy_buffer_to_buffer(
        &buffers.terrain_copy.cells[1],
        0,
        &staging,
        0,
        std::mem::size_of::<GpuCell>() as u64,
    );
    queue.submit([encoder.finish()]);

    let (tx, rx) = std::sync::mpsc::channel();
    staging
        .slice(..)
        .map_async(wgpu::MapMode::Read, move |result| {
            let _ = tx.send(result);
        });
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("wait for the erosion step");
    rx.recv()
        .expect("erosion readback callback")
        .expect("map erosion readback");
    let bytes = staging.slice(..).get_mapped_range();
    for value in bytes.chunks_exact(4).take(4) {
        let got = f32::from_ne_bytes(value.try_into().unwrap());
        if !got.is_finite() {
            panic!("erosion step wrote a non-finite cell value {got}");
        }
    }
    drop(bytes);
    staging.unmap();
}

fn block_on<F: std::future::Future>(future: F) -> F::Output {
    use std::pin::pin;
    use std::task::{Context, Poll, RawWaker, RawWakerVTable, Waker};
    fn raw() -> RawWaker {
        fn clone(_: *const ()) -> RawWaker {
            raw()
        }
        fn noop(_: *const ()) {}
        static VTABLE: RawWakerVTable = RawWakerVTable::new(clone, noop, noop, noop);
        RawWaker::new(std::ptr::null(), &VTABLE)
    }
    let waker = unsafe { Waker::from_raw(raw()) };
    let mut context = Context::from_waker(&waker);
    let mut future = pin!(future);
    loop {
        match future.as_mut().poll(&mut context) {
            Poll::Ready(value) => return value,
            Poll::Pending => std::thread::yield_now(),
        }
    }
}

fn pack_cells(host: &ErosionHost) -> Vec<GpuCell> {
    debug_assert_eq!(std::mem::size_of::<GpuCell>(), 40);
    let n = host.terrain.len();
    let mut cells = Vec::with_capacity(n);
    for idx in 0..n {
        let mut flux = [0.0; 6];
        flux.copy_from_slice(&host.flux[idx * 6..idx * 6 + 6]);
        cells.push(GpuCell {
            terrain: host.terrain[idx],
            water: host.water[idx],
            sediment: host.sediment[idx],
            hardness: host.hardness[idx],
            flux,
        });
    }
    cells
}

fn upload_state(device: &wgpu::Device, which: &str, host: &ErosionHost) -> ErosionStateBuffers {
    let usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
    let terrain_usage = usage | wgpu::BufferUsages::COPY_SRC;
    ErosionStateBuffers {
        terrain: upload(
            device,
            &format!("erosion_terrain_{which}"),
            &host.terrain,
            terrain_usage,
        ),
        water: upload(
            device,
            &format!("erosion_water_{which}"),
            &host.water,
            usage,
        ),
        sediment: upload(
            device,
            &format!("erosion_sediment_{which}"),
            &host.sediment,
            usage,
        ),
        hardness: upload(
            device,
            &format!("erosion_hardness_{which}"),
            &host.hardness,
            usage,
        ),
        flux: upload(device, &format!("erosion_flux_{which}"), &host.flux, usage),
    }
}

fn upload<T: Copy>(
    device: &wgpu::Device,
    label: &str,
    values: &[T],
    usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: pod_bytes(values),
        usage,
    })
}

fn pod_bytes<T: Copy>(values: &[T]) -> &[u8] {
    unsafe {
        std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), std::mem::size_of_val(values))
    }
}

fn build_erosion_host(pipeline: &HexWorldPipelineRenderStruct) -> ErosionHost {
    let n = pipeline.n as usize;
    let height_idx = pipeline.start_idx_height_adj_noise as usize;
    debug_assert_eq!(pipeline.neighbor_ids.len(), n * 6);
    debug_assert_eq!(pipeline.neighbor_cnt.len(), n);
    debug_assert_eq!(pipeline.cell_unit_sphere_pos.len(), n * 3);
    debug_assert!(pipeline.global_noise_data.len() >= height_idx + n);

    let mut reverse_slot = vec![MISSING_SLOT; n * 6];
    let mut pipe_length = vec![0.0; n * 6];
    for curr_idx in 0..n {
        let cnt = pipeline.neighbor_cnt[curr_idx] as usize;
        let center = read_pos_xyz(&pipeline.cell_unit_sphere_pos, curr_idx as i32);
        let (tx, ty) = tangent_basis(center);
        for slot in 0..cnt {
            let nb = pipeline.neighbor_ids[curr_idx * 6 + slot];
            if nb < 0 {
                continue;
            }
            let nb = nb as usize;
            let back = (0..pipeline.neighbor_cnt[nb] as usize)
                .find(|s| pipeline.neighbor_ids[nb * 6 + s] == curr_idx as i32);
            let Some(back) = back else {
                continue;
            };
            let neighbor = read_pos_xyz(&pipeline.cell_unit_sphere_pos, nb as i32);
            let (length, _) = edge_tangent(center, neighbor, tx, ty);
            let target_idx = curr_idx * 6 + slot;
            reverse_slot[target_idx] = back as u32;
            pipe_length[target_idx] = length;
        }
    }
    // store chords in cell edges;; 1 is the mean spacing, matching the A=1 g=1 stand-ins
    let mut chord_sum = 0.0f64;
    let mut chord_count = 0u32;
    for length in &pipe_length {
        if *length > 0.0 {
            chord_sum += *length as f64;
            chord_count += 1;
        }
    }
    if chord_count > 0 {
        let mean_chord = (chord_sum / chord_count as f64) as f32;
        for length in &mut pipe_length {
            if *length > 0.0 {
                *length /= mean_chord;
            }
        }
    }

    let mut terrain = vec![0.0; n];
    let water = vec![0.0; n];
    for curr_idx in 0..n {
        terrain[curr_idx] = pipeline.global_noise_data[height_idx + curr_idx];
    }

    ErosionHost {
        neighbor_ids: pipeline.neighbor_ids.clone(),
        neighbor_cnt: pipeline.neighbor_cnt.iter().map(|c| *c as u32).collect(),
        reverse_slot,
        pipe_length,
        terrain,
        water,
        sediment: vec![0.0; n],
        hardness: vec![1.0; n],
        flux: vec![0.0; n * 6],
    }
}
