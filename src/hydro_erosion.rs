use kiss3d::context::Context;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use wgpu::util::DeviceExt;

#[allow(unused_imports)]
use crate::helpers::{dot_vec3, edge_tangent, read_pos_xyz, scale_vec3, sub_vec3, tangent_basis};
use crate::worldgen_pipeline::HexWorldPipelineRenderStruct;

const MISSING_SLOT: u32 = u32::MAX;
const COPY_WORKGROUP: u32 = 64;
// wgpu's default max_compute_workgroups_per_dimension
const MAX_GROUPS_X: u32 = 65535;
// uplift per step at the top start cell (world height 500), a quarter of f87f70b's 12.5 like K_DT;;
// f87f70b's slope cap per chord at world height 1, ws 1
// 0: no uplift, the noise relief is all the rock there is
const TOP_UPLIFT: f32 = 0.0;
// lake surface passes per step (one ring each);; start-up runs 2 ws passes, a basin being at most about ws rings across
const SURFACE_PASSES: u32 = 8;
const SLOPE_CAP: f32 = 28.87;
// calibration from worker 2's oracle pictures: critical stream power sqrt(a) * s, a in mean chord^2 and s per chord;;
// ws-independent because the same ground has s per chord ~ chord and sqrt(a) ~ 1 / chord
const THETA_C: f32 = 22.0;
// sea bed slope 1/1000 in height units per radian of chord (radius 6371 km, 20 m per height unit)
const SHELF_SLOPE: f32 = 318.55;
// calibration: the slope (per chord at world height 1, ws 1) at which a river just carries the load of f87f70b's
// uplift at this step size (REF_TOP_UPLIFT at the top);; capacity = mean of that load per land cell / that slope
const S_FULL: f32 = 17.0;
const REF_TOP_UPLIFT: f32 = 3.125;
// steps between ledger copies for the HUD
const LEDGER_EVERY: u32 = 30;
const STREAM_EROSION_WGSL: &str = include_str!("shaders/stream_erosion.wgsl");

#[repr(C)]
#[derive(Clone, Copy)]
struct GpuCell {
    terrain: f32,
    water: f32,
    sediment: f32,
    uplift: f32,
    flux: [f32; 6],
}

pub struct ErosionStateBuffers {
    pub terrain: wgpu::Buffer,
    pub water: wgpu::Buffer,
    pub sediment: wgpu::Buffer,
    pub uplift: wgpu::Buffer,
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
}

pub struct TerrainCopy {
    pub weights: wgpu::ComputePipeline,
    pub erode: wgpu::ComputePipeline,
    pub sediment: wgpu::ComputePipeline,
    pub fold: wgpu::ComputePipeline,
    pub lift: wgpu::ComputePipeline,
    pub fill: [wgpu::ComputePipeline; 2],
    // lake surface W, two halves per cell (see stream_erosion.wgsl)
    pub surface: wgpu::Buffer,
    // totals of uplift, eroded, kept on land, kept at sea, exported, transit change;; Kahan terms at 8..13
    pub ledger: wgpu::Buffer,
    // the last totals that arrived and the step they belong to;; the copy in flight
    pub ledger_seen: Option<(u32, [f32; 6])>,
    ledger_asked: Option<u32>,
    ledger_ready: Arc<AtomicBool>,
    ledger_staging: wgpu::Buffer,
    pub bind_groups: [wgpu::BindGroup; 2],
    pub cell_count: u32,
    pub cells: [wgpu::Buffer; 2],
    pub steps: u32,
    // start-up lake fill passes still to run and in all;; steps wait until none are left
    pub fill_left: u32,
    pub fill_total: u32,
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
    uplift: Vec<f32>,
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
    let packed = pack_cells(&host);
    let cells = [
        upload(device, "erosion_cells_a", &packed, cell_usage),
        upload(device, "erosion_cells_b", &packed, cell_usage),
    ];
    let error_scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let terrain_copy = TerrainCopy::new(
        device,
        cells,
        &neighbor_ids,
        &pipe_length,
        &reverse_slot,
        host.terrain.len() as u32,
        [
            pipeline.water_lvl as f32,
            SLOPE_CAP * pipeline.world_height / pipeline.ws as f32,
            host.uplift.iter().cloned().fold(0.0, f32::max),
            THETA_C,
            // mean chord of the unit sphere, sqrt(4 pi / n) radians
            SHELF_SLOPE * (4.0 * std::f32::consts::PI / host.terrain.len() as f32).sqrt(),
            capacity(&host, pipeline),
        ],
    );
    let mut buffers = ErosionBuffers {
        neighbor_ids,
        neighbor_cnt,
        reverse_slot,
        pipe_length,
        cell_pos,
        state,
        terrain_copy,
    };
    check_terrain_copy(device, &context.queue, &buffers);
    // the check stepped both slots;; both get the loaded terrain back and slot 0 is what we draw
    for cells in &buffers.terrain_copy.cells {
        context.queue.write_buffer(cells, 0, pod_bytes(&packed));
    }
    context
        .queue
        .write_buffer(&buffers.terrain_copy.ledger, 0, pod_bytes(&[0.0f32; 16]));
    buffers.terrain_copy.steps = 0;
    buffers.terrain_copy.read_slot = 0;
    // the lake surface starts at the bed at sea and above everything on land, then fills down to the spills
    // a shelf (sea - 1 - 1e-3 <= h <= sea) starts at sea level, so the passes only bring it down from its outlets
    let sea = pipeline.water_lvl as f32;
    let start: Vec<f32> = host
        .terrain
        .iter()
        .flat_map(|&h| [if h > sea { 1.0e9 } else if h >= sea - 1.0 - 1.0e-3 { sea } else { h }; 2])
        .collect();
    context.queue.write_buffer(&buffers.terrain_copy.surface, 0, pod_bytes(&start));
    // filled over the first frames by fill_start, not in one blocking submit;; worker 2's oracle converged in 258 passes
    // at ws 579, so ws / 2 passes
    buffers.terrain_copy.fill_left = (pipeline.ws as u32 / 2).next_multiple_of(2);
    buffers.terrain_copy.fill_total = buffers.terrain_copy.fill_left;
    if let Some(err) = block_on(error_scope.pop()) {
        panic!("erosion shader: {err}");
    }
    buffers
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
        levels: [f32; 6],
    ) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("erosion_step"),
            source: wgpu::ShaderSource::Wgsl(STREAM_EROSION_WGSL.into()),
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("erosion_step"),
            // 0 -> src cells
            // 1 -> dst cells
            // 2 -> neighbor ids
            // 3 -> pipe lengths
            // 4 -> reverse slots
            // 5 -> sea level, slope cap
            // 6 -> volume each cell eroded and took as uplift this step;; 7 -> ledger per workgroup;; 8 -> totals
            entries: &[
                storage_entry(0, true),
                storage_entry(1, false),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, true),
                uniform_entry(5),
                storage_entry(6, false),
                storage_entry(7, false),
                storage_entry(8, false),
                storage_entry(9, false),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("stream_erosion"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let entry = |name: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(name),
                layout: Some(&pipeline_layout),
                module: &shader,
                entry_point: Some(name),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let (weights, erode, sediment) = (entry("weights"), entry("erode"), entry("sediment"));
        let fold = entry("fold");
        let (lift, fill) = (entry("lift"), [entry("fill_xy"), entry("fill_yx")]);
        let surface = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("erosion_lake_surface"),
            size: cell_count as u64 * 8,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let partials = vec![0.0f32; cell_count.div_ceil(COPY_WORKGROUP) as usize * 6];
        let usage = wgpu::BufferUsages::STORAGE;
        let partials = upload(device, "erosion_partials", &partials, usage);
        let copy = wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST;
        let ledger = upload(device, "erosion_ledger", &[0.0f32; 16], usage | copy);
        let carry = upload(
            device,
            "erosion_sediment_carry",
            &vec![0.0f32; cell_count as usize * 2],
            wgpu::BufferUsages::STORAGE,
        );
        let sea_level = upload(
            device,
            "erosion_sea_level",
            &levels,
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
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: partials.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 8,
                        resource: ledger.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 9,
                        resource: surface.as_entire_binding(),
                    },
                ],
            })
        };
        let groups = [bind(&cells[0], &cells[1]), bind(&cells[1], &cells[0])];
        let ledger_staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("erosion_ledger_staging"),
            size: 24,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("erosion_height_readback"),
            size: std::mem::size_of::<f32>() as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            weights,
            erode,
            sediment,
            fold,
            lift,
            fill,
            surface,
            ledger,
            ledger_seen: None,
            ledger_asked: None,
            ledger_ready: Arc::new(AtomicBool::new(false)),
            ledger_staging,
            bind_groups: groups,
            cell_count,
            cells,
            steps: 0,
            fill_left: 0,
            fill_total: 0,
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

    // up to passes of the start-up lake fill in one submit;; true while some are left
    pub fn fill_start(&mut self, passes: u32) -> bool {
        let n = passes.min(self.fill_left).next_multiple_of(2).min(self.fill_left);
        if n > 0 {
            let context = Context::get();
            let mut encoder = context.device.create_command_encoder(&Default::default());
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_bind_group(0, &self.bind_groups[self.read_slot], &[]);
            self.fill_surface(&mut pass, n);
            drop(pass);
            context.queue.submit([encoder.finish()]);
            self.fill_left -= n;
        }
        self.fill_left > 0
    }

    pub fn step(&mut self) {
        if self.fill_left > 0 {
            return;
        }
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

    // every LEDGER_EVERY steps the totals are copied and mapped;; never waits, the HUD keeps the last that arrived
    pub fn poll_ledger(&mut self) {
        let context = Context::get();
        if let Some(at) = self.ledger_asked {
            let _ = context.device.poll(wgpu::PollType::Poll);
            if !self.ledger_ready.swap(false, Ordering::AcqRel) {
                return;
            }
            let bytes = self.ledger_staging.slice(..).get_mapped_range();
            let mut totals = [0.0f32; 6];
            for (total, b) in totals.iter_mut().zip(bytes.chunks_exact(4)) {
                *total = f32::from_ne_bytes(b.try_into().unwrap());
            }
            drop(bytes);
            self.ledger_staging.unmap();
            self.ledger_seen = Some((at, totals));
            self.ledger_asked = None;
        } else if self.steps % LEDGER_EVERY == 0
            && self.ledger_seen.is_none_or(|s| s.0 != self.steps)
        {
            let mut encoder = context.device.create_command_encoder(&Default::default());
            encoder.copy_buffer_to_buffer(&self.ledger, 0, &self.ledger_staging, 0, 24);
            context.queue.submit([encoder.finish()]);
            let ready = self.ledger_ready.clone();
            self.ledger_staging
                .slice(..)
                .map_async(wgpu::MapMode::Read, move |r| {
                    ready.store(r.is_ok(), Ordering::Release)
                });
            self.ledger_asked = Some(self.steps);
        }
    }

    pub fn latest_slot(&self) -> u32 {
        self.read_slot as u32
    }

    // an even number of fill passes, x to y and back, so the surface ends in x;; the bind group is already set
    fn fill_surface(&self, pass: &mut wgpu::ComputePass, passes: u32) {
        let groups = self.cell_count.div_ceil(COPY_WORKGROUP);
        let rows = groups.div_ceil(MAX_GROUPS_X);
        for k in 0..passes.next_multiple_of(2) {
            pass.set_pipeline(&self.fill[k as usize % 2]);
            pass.dispatch_workgroups(groups.div_ceil(rows), rows, 1);
        }
    }

    fn dispatch(&self, encoder: &mut wgpu::CommandEncoder, read_slot: usize) {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("stream_erosion"),
            timestamp_writes: None,
        });
        // rows of at most MAX_GROUPS_X workgroups;; the shader rebuilds the cell index from both axes
        let groups = self.cell_count.div_ceil(COPY_WORKGROUP);
        let rows = groups.div_ceil(MAX_GROUPS_X);
        pass.set_pipeline(&self.lift);
        pass.set_bind_group(0, &self.bind_groups[read_slot], &[]);
        pass.dispatch_workgroups(groups.div_ceil(rows), rows, 1);
        self.fill_surface(&mut pass, SURFACE_PASSES);
        // weights read slot r and write the other, erode reads them back into slot r, sediment writes the other again
        pass.set_pipeline(&self.weights);
        pass.set_bind_group(0, &self.bind_groups[read_slot], &[]);
        pass.dispatch_workgroups(groups.div_ceil(rows), rows, 1);
        pass.set_pipeline(&self.erode);
        pass.set_bind_group(0, &self.bind_groups[read_slot ^ 1], &[]);
        pass.dispatch_workgroups(groups.div_ceil(rows), rows, 1);
        pass.set_pipeline(&self.sediment);
        pass.set_bind_group(0, &self.bind_groups[read_slot], &[]);
        pass.dispatch_workgroups(groups.div_ceil(rows), rows, 1);
        pass.set_pipeline(&self.fold);
        pass.dispatch_workgroups(1, 1, 1);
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
            uplift: host.uplift[idx],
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
        uplift: upload(
            device,
            &format!("erosion_uplift_{which}"),
            &host.uplift,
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

// the mean reference uplift load per land cell area and step over the full-capacity slope at this ws
fn capacity(host: &ErosionHost, pipeline: &HexWorldPipelineRenderStruct) -> f32 {
    let sea = pipeline.water_lvl as f32;
    let top = host.terrain.iter().cloned().fold(sea, f32::max);
    let land: Vec<f32> = host.terrain.iter().filter(|h| **h > sea).map(|h| (h - sea) / (top - sea)).collect();
    let load = REF_TOP_UPLIFT * pipeline.world_height / 500.0 * land.iter().sum::<f32>() / land.len() as f32;
    load / (S_FULL * pipeline.world_height / pipeline.ws as f32)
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
    // uplift per step on start land as f87f70b: TOP_UPLIFT at the highest cell, scaled by height above sea
    let sea = pipeline.water_lvl as f32;
    let top = terrain.iter().cloned().fold(sea, f32::max);
    let lift = TOP_UPLIFT * pipeline.world_height / 500.0 / (top - sea);
    let uplift = terrain.iter().map(|h| lift * (h - sea).max(0.0)).collect();

    ErosionHost {
        neighbor_ids: pipeline.neighbor_ids.clone(),
        neighbor_cnt: pipeline.neighbor_cnt.iter().map(|c| *c as u32).collect(),
        reverse_slot,
        pipe_length,
        terrain,
        water,
        sediment: vec![0.0; n],
        uplift,
        flux: vec![0.0; n * 6],
    }
}
