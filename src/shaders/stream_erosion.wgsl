// one thread per cell;; workgroup 64 = COPY_WORKGROUP
// cell = height h, drainage area a (water slot), sediment in transit (sediment slot), uplift per step u, weights w[6] (flux slot)
// a step is the passes weights (src -> dst), erode (dst -> src) and sediment (src -> dst)
// weights: w_i = s_i^4 / sum s_k^4 over lower neighbours, s_i = (h - h_i) / chord_i (multiple flow direction, p = 4, Schott 2023)
// erode: a = cell area + the neighbours' a times their weight toward this cell (drainage moves one ring per step)
//   h' = (h + u + f * hr) / (1 + f), f = K_DT * sqrt(a) / cr, hr and cr the weighted receiver height and chord (stream power
//   m 1/2 n 1, implicit in the cell, receivers from the step start, f87f70b's K_DT and uplift / 4), clamped to sea level, the
//   receivers less the slope cap and the uplifted height;; on every land cell;; eroded volume goes to carry
// sediment: the load (a volume) moves one ring per step along the weights with the eroded volume added where it was eroded
//   land keeps none of it (deposition is G = 0 for now) unless the cell has no lower neighbour, where it fills up to 1e-3
//   above the lowest neighbour;; at sea it settles up to the shelf slope above the lowest neighbour, at most 1 below sea level
//   except in a lagoon closed by land (3 or more land neighbours), and nothing is exported
// lakes: weights and drainage follow the lake surface W, erode stops under standing water, settle fills a lake to W
// ledger: sediment sums settle's 6 values (uplift the bed took, eroded, kept on land, kept at sea, kept in lakes and pits,
//   transit change) per workgroup into partials, fold adds them to the totals (Kahan, compensation 8..13)
// chord 1 is the mean spacing;; cell area = sqrt(3)/2 * mean chord^2;; -1 neighbor slot is empty

// a quarter of f87f70b's 0.375 per step;; the critical stream power, not the rate, keeps the land while watched
const K_DT: f32 = 0.09375;
const HEX_AREA: f32 = 0.866025403784;

struct Cell {
    terrain: f32,
    water: f32,
    sediment: f32,
    uplift: f32,
    flux: array<f32, 6>,
}

// sea level;; slope cap in height per chord
struct Levels {
    sea_level: f32,
    slope_cap: f32,
    top_uplift: f32,
    // critical stream power: no detachment while sqrt(a) * s stays under it (Tucker and Bras 2000)
    theta_c: f32,
    // sea bed slope per chord a settling load builds, 1/1000 physically
    shelf_slope: f32,
    // transport capacity per drainage area and unit slope: a river carries capacity * a * s
    capacity: f32,
}

@group(0) @binding(0) var<storage, read> src_cells: array<Cell>;
@group(0) @binding(1) var<storage, read_write> dst_cells: array<Cell>;
@group(0) @binding(2) var<storage, read> neighbor_ids: array<i32>;
@group(0) @binding(3) var<storage, read> pipe_length: array<f32>;
@group(0) @binding(4) var<storage, read> reverse_slot: array<u32>;
@group(0) @binding(5) var<uniform> levels: Levels;
@group(0) @binding(6) var<storage, read_write> carry: array<vec2<f32>>;
@group(0) @binding(7) var<storage, read_write> partials: array<array<f32, 6>>;
@group(0) @binding(8) var<storage, read_write> ledger: array<f32, 16>;
// lake surface W (Planchon-Darboux 2002) in two halves, x the current one after a step's passes
@group(0) @binding(9) var<storage, read_write> surface: array<vec2<f32>>;
const PD_EPS: f32 = 1.0e-3;

var<workgroup> sums: array<array<f32, 6>, 64>;

fn reduce_rows(lid: u32) {
    for (var stride = 32u; stride > 0u; stride >>= 1u) {
        workgroupBarrier();
        if (lid < stride) {
            for (var k = 0u; k < 6u; k++) {
                sums[lid][k] += sums[lid + stride][k];
            }
        }
    }
    workgroupBarrier();
}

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
            let s = (surface[cell].x - surface[u32(nb)].x) / pipe_length[cell * 6u + slot];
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
            recv += select(vec3<f32>(0.0), w * vec3<f32>(max(surface[u32(nb)].x, sea), pipe_length[cell * 6u + slot], 1.0), w > 0.0);
        }
    }
    out.water = select(0.0, area + inflow, land);
    let lifted = out.terrain + out.uplift;
    var eroded = lifted;
    // no erosion under standing water
    if (land && recv.z > 0.0 && surface[cell].x <= lifted) {
        let f = K_DT * sqrt(max(out.water, area)) / recv.y;
        // toward the graded height theta_c / sqrt(a) per chord above the receivers, never up
        let graded = recv.x + levels.theta_c / sqrt(max(out.water, area)) * recv.y;
        eroded = min(max(min((lifted + f * graded) / (1.0 + f), recv.x + levels.slope_cap * recv.y), sea), lifted);
    }
    out.terrain = eroded;
    carry[cell] = vec2<f32>((lifted - eroded) * area, (lifted - src_cells[cell].terrain) * area);
    dst_cells[cell] = out;
}

@compute @workgroup_size(64)
fn sediment(
    @builtin(global_invocation_id) id: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
) {
    let cell = cell_index(id, groups);
    sums[lid] = array<f32, 6>();
    if (cell < arrayLength(&src_cells)) {
        sums[lid] = settle(cell);
    }
    reduce_rows(lid);
    if (lid == 0u && wid.x + wid.y * groups.x < arrayLength(&partials)) {
        partials[wid.x + wid.y * groups.x] = sums[0];
    }
}

@compute @workgroup_size(64)
fn fold(@builtin(local_invocation_index) lid: u32) {
    sums[lid] = array<f32, 6>();
    for (var group = lid; group < arrayLength(&partials); group += 64u) {
        for (var k = 0u; k < 6u; k++) {
            sums[lid][k] += partials[group][k];
        }
    }
    reduce_rows(lid);
    if (lid < 6u) {
        let y = sums[0][lid] - ledger[8u + lid];
        let total = ledger[lid] + y;
        ledger[8u + lid] = (total - ledger[lid]) - y;
        ledger[lid] = total;
    }
}

// uplift, eroded, kept on land, kept at sea, kept in lakes and pits, transit change
fn settle(cell: u32) -> array<f32, 6> {
    var out = src_cells[cell];
    let sea = levels.sea_level;
    let area = cell_area(cell);
    var load = carry[cell].x;
    var sent = 0.0;
    var lowest = 3.4e38;
    var donor = 3.4e38;
    var slope = 0.0;
    var land_nb = 0u;
    for (var slot = 0u; slot < 6u; slot++) {
        let nb = neighbor_ids[cell * 6u + slot];
        if (nb >= 0) {
            let other = src_cells[u32(nb)];
            let w_in = other.flux[reverse_slot[cell * 6u + slot]];
            load += w_in * other.sediment;
            sent += out.flux[slot];
            lowest = min(lowest, other.terrain);
            donor = select(donor, min(donor, other.terrain), w_in > 0.0);
            slope += out.flux[slot] * max(out.terrain - other.terrain, 0.0) / pipe_length[cell * 6u + slot];
            land_nb += select(0u, 1u, other.terrain > sea);
        }
    }
    load += out.sediment * (1.0 - sent);
    var room = 0.0;
    var excess = load;
    // fills of land pits and lakes, counted apart from the river deposits
    var lake = false;
    if (out.terrain <= sea) {
        // at sea the load settles where it arrives, up to the shelf slope above the lowest neighbour, never above 1 under sea
        // level unless the cell sends nothing and has 3 or more land neighbours: a lagoon closed by land fills on into land,
        // a pit on the shelf does not become a one-cell island
        room = max(min(lowest + levels.shelf_slope, select(sea - 1.0, 3.4e38, sent == 0.0 && land_nb >= 3u)) - out.terrain, 0.0);
    } else if (sent == 0.0) {
        // a land pit fills to its spill, or to the lake surface when it lies in a lake
        room = max(max(surface[cell].x, lowest + 1.0e-3) - out.terrain, 0.0);
        lake = true;
    } else {
        // a lake (no erosion there this step) fills with sediment up to its surface
        room = select(0.0, max(surface[cell].x - out.terrain, 0.0), carry[cell].x <= 0.0);
        lake = room > 0.0;
        if (room <= 0.0) {
            // a river keeps the load over its capacity, up to 1e-3 under the lowest cell draining into it
            excess = max(load - levels.capacity * max(out.water, area) * slope, 0.0);
            room = select(0.0, max(donor - 1.0e-3 - out.terrain, 0.0), donor < 3.4e38);
        }
    }
    let raised = out.terrain + min(excess, room * area) / area;
    let kept = (raised - out.terrain) * area;
    let land = out.terrain > sea;
    let before = out.sediment;
    out.terrain = raised;
    // nothing leaves the world: what a cell cannot take stays in transit on it
    out.sediment = load - kept;
    dst_cells[cell] = out;
    let e = carry[cell];
    let river = select(0.0, kept, land && !lake);
    return array<f32, 6>(e.y, e.x, river, select(kept, 0.0, land), select(0.0, kept, lake), out.sediment - before);
}

// lift raises W by the cell's uplift, a lake (W above the bed) by the top uplift so it never falls under a spill rising faster;;
// fill_xy and fill_yx then move W one ring per pass between the halves: W' = max(h + u, min(W, min_nb W + PD_EPS)) on land
@compute @workgroup_size(64)
fn lift(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let cell = cell_index(id, groups);
    if (cell >= arrayLength(&src_cells)) {
        return;
    }
    let c = src_cells[cell];
    let w = surface[cell].x;
    let up = select(c.uplift, levels.top_uplift, c.uplift > 0.0 && w > c.terrain + 1.0e-4);
    surface[cell].x = select(max(w + up, c.terrain + c.uplift), max(w, c.terrain), c.terrain <= levels.sea_level);
}

// at sea the surface routes the load across a filled shelf: beds deeper than 1 under sea level are its outlets, a shelf cell takes
// its lowest sea neighbour + PD_EPS both up and down, never above sea level, so a shelf closed off from deep water stays flat
fn fill(cell: u32, from_y: bool) -> f32 {
    let c = src_cells[cell];
    let sea = c.terrain <= levels.sea_level;
    if (c.terrain < levels.sea_level - 1.0 - 1.0e-3) {
        return c.terrain;
    }
    var w = select(select(surface[cell].x, surface[cell].y, from_y), 3.4e38, sea);
    for (var slot = 0u; slot < 6u; slot++) {
        let nb = neighbor_ids[cell * 6u + slot];
        if (nb >= 0 && (!sea || src_cells[u32(nb)].terrain <= levels.sea_level)) {
            w = min(w, select(surface[u32(nb)].x, surface[u32(nb)].y, from_y) + PD_EPS);
        }
    }
    return select(max(c.terrain + c.uplift, w), select(clamp(w, c.terrain, levels.sea_level), c.terrain, w > 3.0e38), sea);
}

@compute @workgroup_size(64)
fn fill_xy(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let cell = cell_index(id, groups);
    if (cell < arrayLength(&src_cells)) {
        surface[cell].y = fill(cell, false);
    }
}

@compute @workgroup_size(64)
fn fill_yx(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let cell = cell_index(id, groups);
    if (cell < arrayLength(&src_cells)) {
        surface[cell].x = fill(cell, true);
    }
}
