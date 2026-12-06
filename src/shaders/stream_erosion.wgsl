// one thread per cell;; workgroup 64 = COPY_WORKGROUP;; same bindings as copy_terrain.wgsl
// cell = height h, drainage area a (water slot), sediment in transit (sediment slot), uplift per step u (hardness slot), weights w[6] (flux slot)
// a step is the passes weights (src -> dst), erode (dst -> src) and sediment (src -> dst)
// weights: w_i = s_i^4 / sum s_k^4 over lower neighbours, s_i = (h - h_i) / chord_i (multiple flow direction, p = 4, Schott 2023)
// erode: a = cell area + the neighbours' a times their weight toward this cell (drainage moves one ring per step)
//   h' = (h + u + f * hr) / (1 + f), f = K_DT * sqrt(a) / cr, hr and cr the weighted receiver height and chord (stream power
//   m 1/2 n 1, implicit in the cell, receivers from the step start, f87f70b's K_DT and uplift), clamped to sea level, the
//   receivers less the slope cap and the uplifted height;; only on start land still land;; eroded volume goes to carry
// sediment: the load (a volume) moves one ring per step along the weights with the eroded volume added where it was eroded
//   land keeps none of it (deposition is G = 0 for now) unless the cell has no lower neighbour, where it fills up to 1e-3
//   above the lowest neighbour;; sea beds fill up to 1 below sea level and a sea bed with no lower neighbour exports the rest
// chord 1 is the mean spacing;; cell area = sqrt(3)/2 * mean chord^2;; -1 neighbor slot is empty

const K_DT: f32 = 0.375;
const HEX_AREA: f32 = 0.866025403784;

struct Cell {
    terrain: f32,
    water: f32,
    sediment: f32,
    hardness: f32,
    flux: array<f32, 6>,
}

// sea level;; slope cap in height per chord
struct Levels {
    sea_level: f32,
    slope_cap: f32,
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

fn cell_area(cell: u32) -> f32 {
    var chords = vec2<f32>(0.0);
    for (var slot = 0u; slot < 6u; slot++) {
        if (neighbor_ids[cell * 6u + slot] >= 0) {
            chords += vec2<f32>(pipe_length[cell * 6u + slot], 1.0);
        }
    }
    let mean = chords.x / chords.y;
    return HEX_AREA * mean * mean;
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

@compute @workgroup_size(64)
fn erode(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let cell = cell_index(id, groups);
    if (cell >= arrayLength(&src_cells)) {
        return;
    }
    var out = src_cells[cell];
    let sea = levels.sea_level;
    let land = out.terrain > sea;
    let area = cell_area(cell);
    var inflow = 0.0;
    // weighted receiver height, weighted receiver chord, weight sum
    var recv = vec3<f32>(0.0);
    for (var slot = 0u; slot < 6u; slot++) {
        let nb = neighbor_ids[cell * 6u + slot];
        if (nb >= 0) {
            let other = src_cells[u32(nb)];
            inflow += other.flux[reverse_slot[cell * 6u + slot]] * other.water;
            let w = out.flux[slot];
            recv += select(vec3<f32>(0.0), w * vec3<f32>(max(other.terrain, sea), pipe_length[cell * 6u + slot], 1.0), w > 0.0);
        }
    }
    out.water = select(0.0, area + inflow, land);
    let lifted = out.terrain + out.hardness;
    var eroded = lifted;
    if (out.hardness > 0.0 && land && recv.z > 0.0) {
        let f = K_DT * sqrt(max(out.water, area)) / recv.y;
        eroded = min(max(min((lifted + f * recv.x) / (1.0 + f), recv.x + levels.slope_cap * recv.y), sea), lifted);
    }
    out.terrain = eroded;
    carry[cell] = vec2<f32>((lifted - eroded) * area, 0.0);
    dst_cells[cell] = out;
}

@compute @workgroup_size(64)
fn sediment(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let cell = cell_index(id, groups);
    if (cell >= arrayLength(&src_cells)) {
        return;
    }
    var out = src_cells[cell];
    let sea = levels.sea_level;
    let area = cell_area(cell);
    var load = carry[cell].x;
    var sent = 0.0;
    var lowest = 3.4e38;
    for (var slot = 0u; slot < 6u; slot++) {
        let nb = neighbor_ids[cell * 6u + slot];
        if (nb >= 0) {
            let other = src_cells[u32(nb)];
            load += other.flux[reverse_slot[cell * 6u + slot]] * other.sediment;
            sent += out.flux[slot];
            lowest = min(lowest, other.terrain);
        }
    }
    load += out.sediment * (1.0 - sent);
    var room = 0.0;
    if (out.terrain > sea && sent == 0.0) {
        room = max(lowest + 1.0e-3 - out.terrain, 0.0);
    } else if (out.terrain <= sea) {
        room = max(sea - 1.0 - out.terrain, 0.0);
    }
    let raised = out.terrain + min(load, room * area) / area;
    let kept = (raised - out.terrain) * area;
    let exported = select(0.0, load - kept, out.terrain <= sea && sent == 0.0 && load > room * area);
    out.terrain = raised;
    out.sediment = load - kept - exported;
    carry[cell] = vec2<f32>(0.0, exported);
    dst_cells[cell] = out;
}
