// one thread per cell;; workgroup 64 = COPY_WORKGROUP;; same bindings as copy_terrain.wgsl
// cell = height h, drainage area a (water slot), sediment in transit (sediment slot), uplift per step u (hardness slot), weights w[6] (flux slot)
// weights: w_i = s_i^4 / sum s_k^4 over lower neighbours, s_i = (h - h_i) / chord_i (multiple flow direction, p = 4, Schott 2023)
// chord 1 is the mean spacing;; -1 neighbor slot is empty

struct Cell {
    terrain: f32,
    water: f32,
    sediment: f32,
    hardness: f32,
    flux: array<f32, 6>,
}

struct Levels {
    sea_level: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
}

@group(0) @binding(0) var<storage, read> src_cells: array<Cell>;
@group(0) @binding(1) var<storage, read_write> dst_cells: array<Cell>;
@group(0) @binding(2) var<storage, read> neighbor_ids: array<i32>;
@group(0) @binding(3) var<storage, read> pipe_length: array<f32>;
@group(0) @binding(4) var<storage, read> reverse_slot: array<u32>;
@group(0) @binding(5) var<uniform> levels: Levels;
@group(0) @binding(6) var<storage, read_write> carry: array<vec2<f32>>;

fn cell_index(id: vec3<u32>, groups: vec3<u32>) -> u32 {
    return id.x + id.y * groups.x * 64u;
}

@compute @workgroup_size(64)
fn weights(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let cell = cell_index(id, groups);
    if (cell >= arrayLength(&src_cells)) {
        return;
    }
    var out = src_cells[cell];
    var sum = 0.0;
    for (var slot = 0u; slot < 6u; slot++) {
        let nb = neighbor_ids[cell * 6u + slot];
        out.flux[slot] = 0.0;
        if (nb >= 0) {
            let s = (out.terrain - src_cells[u32(nb)].terrain) / pipe_length[cell * 6u + slot];
            if (s > 0.0) {
                out.flux[slot] = (s * s) * (s * s);
                sum += out.flux[slot];
            }
        }
    }
    for (var slot = 0u; slot < 6u; slot++) {
        out.flux[slot] = select(0.0, out.flux[slot] / sum, sum > 0.0);
    }
    dst_cells[cell] = out;
}
