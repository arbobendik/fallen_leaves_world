// one thread per cell;; workgroup 64 = COPY_WORKGROUP
// group 0: 0 reads cells;; 1 writes cells;; 2 reads neighbor ids;; 3 reads chords;; 4 reads reverse slots;; 6 carries leaving sediment to gather_sediment, the second pass
// cell = terrain b, water d, sediment s, hardness R, flux f[6]
// edge = neighbor id, chord l_i
// the back slot is whichever of the neighbor's edges names this cell
// -1 neighbor slot is empty
// thermal reads source terrain;; erosion delta is applied on top of that
// incoming flux is recomputed from the neighbor's source pipes, after that neighbor's K

// math yap::
// check slop doc for propper math notation
// water_step = d1 = d + time_step * rain_rate * rain_scale
// time_step = Δt = 0.02;; rain_rate = r;; rain_scale = K_r;; paper table
// height_delta = Δh^i = (b + d1) - (b_i + d1_i);; terrain = b;; chord = l_i in cell edges, 1 is the mean spacing
// every neighbor gets a pipe;; flux follows each drop so a channel is as wide as its floor
// flux = f = outflow_scale * max(0, f + time_step * pipe_cross_section * gravity * height_delta / chord)
// pipe_cross_section = A = 20;; gravity = g = 9.81;; paper table
// outflow_scale = K = min(1, d1 * cell_area / (time_step * flux_sum));; 1 when nothing flows
// cell_area = A_cell = hex_area_factor * mean_chord^2;; hex_area_factor = sqrt(3)/2
// volume_delta = ΔV = time_step * (incoming_sum - outgoing_sum)
// water_after_flow = d2 = max(0, d1 + volume_delta / cell_area)
// throughput = Q = (incoming_sum + outgoing_sum) / 2;; a scalar, so flow split over a ridge still counts
// sin_tilt = sin α = steepest |b - b_i| / sqrt((b - b_i)^2 + l_i^2)
// shallow_factor = l_max(d1);; 0 when d <= 0 or d >= depth_limit;; else (depth_limit - d) / depth_limit
// depth_limit = K_dmax = 10;; carry_scale = K_c = 1;; paper table;; deep water deposits
// capacity = C = K_c * sin α * DISCHARGE_K * sqrt(Q) * l_max(d1);; 0 at or below sea_level so the groove stops at the coast
// dissolve Δm = min(d1, b - sea_level, time_step * hardness * dissolve_rate * (C - s));; dissolve_rate = K_s = 0.5
// deposit Δm = time_step * deposit_rate * (s - C);; deposit_rate = K_d = 1;; clamped to s and d2;; below sea_level also to sea_level - SHELF_DEPTH - b
// hardness softens only on deposit: max(hardness_floor, R - time_step * soften_rate * dissolve_rate * (s - C))
// hardness_floor = R_min;; soften_rate = K_h = 5
// leave = min(1, flux_sum * time_step / (d1 * cell_area));; the sediment goes with the water that leaves
// water_final = d3 * (1 - evaporate_rate * time_step);; evaporate_rate = K_e = 0.015
// H = max (b - b_i);; talus when (b - b_i) / l_i > NOISE_TALUS * (hardness * talus_coeff + talus_bias) / (talus_coeff + talus_bias)
// talus_coeff = K_a = 0.8;; talus_bias = K_i = 0.1;; thermal_rate = K_t = 0.15
// moved height = time_step * thermal_rate * hardness * H / 2;; cell area cancels the paper volume
// share = moved * (b - b_i) / sum;; only neighbors past the talus

const time_step: f32 = 0.02;
const rain_rate: f32 = 0.012;
const rain_scale: f32 = 1.0;
const pipe_cross_section: f32 = 20.0;
const gravity: f32 = 9.81;
const hex_area_factor: f32 = 0.866025403784;
const carry_scale: f32 = 1.0;
// chosen from ws 500, 1000 step renders: 0.79 left channels too thin, 2.4 wore the crests down
const DISCHARGE_K: f32 = 1.4;
const depth_limit: f32 = 10.0;
const dissolve_rate: f32 = 0.5;
const deposit_rate: f32 = 1.0;
const soften_rate: f32 = 5.0;
const hardness_floor: f32 = 0.1;
const evaporate_rate: f32 = 0.015;
const talus_coeff: f32 = 0.8;
const talus_bias: f32 = 0.1;
// paper talus 0.9 assumes slopes near 1 per cell;; ws 500 noise land drop per chord is p50 4.8, p75 8.6, p90 13.8
// fresh rock slumps only past the noise p90, so the noise keeps its slopes and only walls cut by erosion fall;; slopes scale with ws
const NOISE_TALUS: f32 = 13.8;
const thermal_rate: f32 = 0.15;
// waves keep sediment out of the top of the sea;; the ramp draws any b < sea_level as sea, 1 keeps filled shelf clear of 200 and f32 noise
const SHELF_DEPTH: f32 = 1.0;

struct Cell {
    terrain: f32,
    water: f32,
    sediment: f32,
    hardness: f32,
    flux: array<f32, 6>,
}

struct Edge {
    neighbor: i32,
    chord: f32,
}

struct Pipes {
    flux: array<f32, 6>,
    flux_sum: f32,
    cell_area: f32,
    edge_count: u32,
    mean_chord: f32,
}

struct LocalStep {
    terrain: f32,
    water: f32,
    sediment: f32,
    hardness: f32,
    mean_chord: f32,
    outflow_fraction: f32,
    flux: array<f32, 6>,
    flux_sum: f32,
}

struct Slump {
    shed: f32,
    share: array<f32, 6>,
    area: f32,
}

@group(0) @binding(0) var<storage, read> src_cells: array<Cell>;
@group(0) @binding(1) var<storage, read_write> dst_cells: array<Cell>;
@group(0) @binding(2) var<storage, read> neighbor_ids: array<i32>;
@group(0) @binding(3) var<storage, read> pipe_length: array<f32>;
@group(0) @binding(4) var<storage, read> reverse_slot: array<u32>;
@group(0) @binding(6) var<storage, read_write> carry: array<vec2<f32>>;

struct Levels {
    sea_level: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
}

@group(0) @binding(5) var<uniform> levels: Levels;

fn edge_at(index: u32) -> Edge {
    var edge: Edge;
    edge.neighbor = neighbor_ids[index];
    edge.chord = pipe_length[index];
    return edge;
}

fn water_after_rain(water: f32) -> f32 {
    return water + time_step * rain_rate * rain_scale;
}

fn pipes_of(cell: u32) -> Pipes {
    var out: Pipes;
    let slot_base = cell * 6u;
    let terrain = src_cells[cell].terrain;
    let water_step = water_after_rain(src_cells[cell].water);
    var chord_sum = 0.0;
    var edge_count = 0u;
    var unscaled_sum = 0.0;
    for (var slot = 0u; slot < 6u; slot++) {
        out.flux[slot] = 0.0;
        let edge = edge_at(slot_base + slot);
        if (edge.neighbor < 0 || edge.chord <= 0.0) {
            continue;
        }
        chord_sum += edge.chord;
        edge_count++;
        let neighbor = u32(edge.neighbor);
        let neighbor_water_step = water_after_rain(src_cells[neighbor].water);
        let height_delta = (terrain + water_step) - (src_cells[neighbor].terrain + neighbor_water_step);
        out.flux[slot] = max(
            0.0,
            src_cells[cell].flux[slot] + time_step * pipe_cross_section * gravity * height_delta / edge.chord,
        );
        unscaled_sum += out.flux[slot];
    }

    var cell_area = 0.0;
    var mean_chord = 0.0;
    if (edge_count > 0u) {
        mean_chord = chord_sum / f32(edge_count);
        cell_area = hex_area_factor * mean_chord * mean_chord;
    }
    var outflow_scale = 1.0;
    if (unscaled_sum > 0.0 && cell_area > 0.0) {
        outflow_scale = min(1.0, water_step * cell_area / (time_step * unscaled_sum));
    }
    for (var slot = 0u; slot < 6u; slot++) {
        out.flux[slot] = out.flux[slot] * outflow_scale;
    }
    out.flux_sum = unscaled_sum * outflow_scale;
    out.cell_area = cell_area;
    out.edge_count = edge_count;
    out.mean_chord = mean_chord;
    return out;
}

fn incoming_flux(cell: u32, slot: u32) -> f32 {
    let edge = edge_at(cell * 6u + slot);
    if (edge.neighbor < 0 || edge.chord <= 0.0) {
        return 0.0;
    }
    let neighbor = u32(edge.neighbor);
    let neighbor_pipes = pipes_of(neighbor);
    return neighbor_pipes.flux[reverse_slot[cell * 6u + slot]];
}

fn sin_tilt(cell: u32) -> f32 {
    var tilt = 0.0;
    let terrain = src_cells[cell].terrain;
    for (var slot = 0u; slot < 6u; slot++) {
        let edge = edge_at(cell * 6u + slot);
        if (edge.neighbor < 0 || edge.chord <= 0.0) {
            continue;
        }
        let drop = terrain - src_cells[u32(edge.neighbor)].terrain;
        let hyp = sqrt(drop * drop + edge.chord * edge.chord);
        if (hyp > 0.0) {
            tilt = max(tilt, abs(drop) / hyp);
        }
    }
    return tilt;
}

fn shallow_factor(depth: f32) -> f32 {
    if (depth <= 0.0 || depth >= depth_limit) {
        return 0.0;
    }
    return (depth_limit - depth) / depth_limit;
}

fn local_step(cell: u32) -> LocalStep {
    var step: LocalStep;
    let pipes = pipes_of(cell);
    let water_step = water_after_rain(src_cells[cell].water);
    var incoming_sum = 0.0;
    for (var slot = 0u; slot < 6u; slot++) {
        incoming_sum += incoming_flux(cell, slot);
    }
    var water_after_flow = water_step;
    if (pipes.cell_area > 0.0) {
        let volume_delta = time_step * (incoming_sum - pipes.flux_sum);
        water_after_flow = max(0.0, water_step + volume_delta / pipes.cell_area);
    }

    var capacity = carry_scale * sin_tilt(cell) * DISCHARGE_K * sqrt(0.5 * (incoming_sum + pipes.flux_sum)) * shallow_factor(water_step);
    if (src_cells[cell].terrain <= levels.sea_level) {
        capacity = 0.0;
    }
    var outflow_fraction = 0.0;
    let water_volume = water_step * pipes.cell_area;
    if (water_volume > 0.0) {
        outflow_fraction = min(1.0, pipes.flux_sum * time_step / water_volume);
    }

    let sediment = src_cells[cell].sediment;
    var terrain_step = src_cells[cell].terrain;
    var sediment_step = sediment;
    var water_final = water_after_flow;
    var hardness_step = src_cells[cell].hardness;
    if (sediment_step < capacity) {
        let dissolve = min(
            min(water_step, terrain_step - levels.sea_level),
            time_step * hardness_step * dissolve_rate * (capacity - sediment_step),
        );
        terrain_step -= dissolve;
        sediment_step += dissolve;
        water_final += dissolve;
    } else if (sediment_step > capacity) {
        var deposit = time_step * deposit_rate * (sediment_step - capacity);
        deposit = min(deposit, min(sediment_step, water_final));
        if (terrain_step <= levels.sea_level) {
            deposit = min(deposit, max(0.0, levels.sea_level - SHELF_DEPTH - terrain_step));
        }
        terrain_step += deposit;
        sediment_step -= deposit;
        water_final -= deposit;
        hardness_step = max(
            hardness_floor,
            hardness_step - time_step * soften_rate * dissolve_rate * (sediment - capacity),
        );
    }
    water_final = max(0.0, water_final * (1.0 - evaporate_rate * time_step));

    step.terrain = terrain_step;
    step.water = water_final;
    step.sediment = sediment_step;
    step.hardness = hardness_step;
    step.mean_chord = pipes.mean_chord;
    step.outflow_fraction = outflow_fraction;
    step.flux = pipes.flux;
    step.flux_sum = pipes.flux_sum;
    return step;
}

fn leave_fraction(step: LocalStep) -> f32 {
    return step.outflow_fraction;
}

fn slump_of(cell: u32) -> Slump {
    var out: Slump;
    let terrain = src_cells[cell].terrain;
    let hardness = src_cells[cell].hardness;
    let talus = NOISE_TALUS * (hardness * talus_coeff + talus_bias) / (talus_coeff + talus_bias);
    var lowest_drop = 0.0;
    var drop_sum = 0.0;
    var chords = vec2<f32>(0.0);
    for (var slot = 0u; slot < 6u; slot++) {
        let edge = edge_at(cell * 6u + slot);
        if (edge.neighbor < 0 || edge.chord <= 0.0) {
            out.share[slot] = 0.0;
            continue;
        }
        chords += vec2<f32>(edge.chord, 1.0);
        let drop = terrain - src_cells[u32(edge.neighbor)].terrain;
        if (drop <= 0.0 || drop / edge.chord <= talus) {
            out.share[slot] = 0.0;
            continue;
        }
        out.share[slot] = drop;
        drop_sum += drop;
        lowest_drop = max(lowest_drop, drop);
    }
    var moved = 0.0;
    if (drop_sum > 0.0) {
        moved = time_step * thermal_rate * hardness * lowest_drop * 0.5;
        for (var slot = 0u; slot < 6u; slot++) {
            out.share[slot] = moved * out.share[slot] / drop_sum;
        }
    }
    out.shed = moved;
    out.area = hex_area_factor * (chords.x / chords.y) * (chords.x / chords.y);
    return out;
}

fn thermal_delta(cell: u32) -> f32 {
    let mine = slump_of(cell);
    var net = -mine.shed;
    for (var slot = 0u; slot < 6u; slot++) {
        let edge = edge_at(cell * 6u + slot);
        if (edge.neighbor < 0) {
            continue;
        }
        let neighbor_slump = slump_of(u32(edge.neighbor));
        net += neighbor_slump.share[reverse_slot[cell * 6u + slot]] * neighbor_slump.area / mine.area;
    }
    return net;
}

@compute @workgroup_size(64)
fn erosion_step(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let cell = id.x + id.y * groups.x * 64u;
    if (cell >= arrayLength(&src_cells)) {
        return;
    }
    let step = local_step(cell);
    var out: Cell;
    out.terrain = step.terrain + thermal_delta(cell);
    out.water = step.water;
    out.sediment = (1.0 - leave_fraction(step)) * step.sediment;
    out.hardness = step.hardness;
    out.flux = step.flux;
    dst_cells[cell] = out;
    // leaving sediment as a volume, so the receivers only divide by their own area
    let area = hex_area_factor * step.mean_chord * step.mean_chord;
    carry[cell] = select(vec2<f32>(0.0, 1.0), vec2<f32>(leave_fraction(step) * step.sediment * area, step.flux_sum), leave_fraction(step) > 0.0);
}

@compute @workgroup_size(64)
fn gather_sediment(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let cell = id.x + id.y * groups.x * 64u;
    if (cell >= arrayLength(&dst_cells)) {
        return;
    }
    var gathered = 0.0;
    var chords = vec2<f32>(0.0);
    for (var slot = 0u; slot < 6u; slot++) {
        let edge = edge_at(cell * 6u + slot);
        if (edge.neighbor < 0) {
            continue;
        }
        chords += vec2<f32>(edge.chord, f32(edge.chord > 0.0));
        let neighbor = u32(edge.neighbor);
        let leaving = carry[neighbor];
        gathered += leaving.x * dst_cells[neighbor].flux[reverse_slot[cell * 6u + slot]] / leaving.y;
    }
    dst_cells[cell].sediment += gathered / (hex_area_factor * (chords.x / chords.y) * (chords.x / chords.y));
}
