// stream power pass (cordonnier et al. 2016) that shapes the terrain the gpu erosion starts from
// drainage tree by priority flood from the coast (barnes 2014): a land cell drains to the neighbor that first
// reached it, so pits spill through their pass;; then root to leaf the implicit update
// h = (h + uplift + f * h_receiver) / (1 + f), f = K_DT * sqrt(area) / chord;; m = 0.5, n = 1, so units cancel
use std::cmp::Reverse;
use std::collections::BinaryHeap;

// k * dt = 1.5e-6 / y * 2.5e5 y;; sets how fast the tree settles, not its shape
const K_DT: f32 = 0.375;
// u * dt at the highest cell = 5e-4 m / y * 2.5e5 y = 125 m at 10 m per height unit, world_height 500
const UPLIFT_PER_ITER: f32 = 12.5;
// tan 30 deg * 500 m chord / 10 m per height unit at ws 500 and world_height 500
const SLOPE_CAP: f32 = 28.87;
// the prototype settles within about 100 iterations
const STREAM_POWER_ITERS: usize = 100;
// receivers settle early: reroute every iteration for the first 10, then every 10th
const REROUTE_ALWAYS: usize = 10;
const REROUTE_EVERY: usize = 10;
// sqrt(3) / 2, a hex cell's area in mean chords squared
const HEX_AREA: f32 = 0.866025403784;

pub fn shape_terrain(
    terrain: &mut [f32],
    neighbor_ids: &[i32],
    reverse_slot: &[u32],
    pipe_length: &[f32],
    sea_level: f32,
    world_height: f32,
    ws: i32,
) {
    let n = terrain.len();
    let sea: Vec<bool> = terrain.iter().map(|&h| h <= sea_level).collect();
    let top = terrain.iter().cloned().fold(sea_level, f32::max);
    let lift = UPLIFT_PER_ITER * world_height / 500.0 / (top - sea_level);
    let uplift: Vec<f32> = terrain
        .iter()
        .map(|&h| lift * (h - sea_level).max(0.0))
        .collect();
    let slope_cap = SLOPE_CAP * world_height / 500.0 * 500.0 / ws as f32;
    let mut order = Vec::with_capacity(n);
    let mut recv_slot = vec![0u32; n];
    let mut area = vec![1.0f32; n];
    for iter in 0..STREAM_POWER_ITERS {
        if iter < REROUTE_ALWAYS || iter % REROUTE_EVERY == 0 {
            let mut seen = sea.clone();
            let mut heap = BinaryHeap::new();
            let key = |h: f32| ((h - sea_level).max(0.0) as f64 * 1e4) as u64;
            order.clear();
            for c in (0..n).filter(|&c| !sea[c]) {
                for slot in (0..6).filter(|&s| neighbor_ids[c * 6 + s] >= 0) {
                    if sea[neighbor_ids[c * 6 + slot] as usize] && !seen[c] {
                        seen[c] = true;
                        recv_slot[c] = slot as u32;
                        heap.push(Reverse((key(terrain[c]), c)));
                    }
                }
            }
            while let Some(Reverse((level, c))) = heap.pop() {
                order.push(c);
                for slot in (0..6).filter(|&s| neighbor_ids[c * 6 + s] >= 0) {
                    let nb = neighbor_ids[c * 6 + slot] as usize;
                    if !seen[nb] {
                        seen[nb] = true;
                        recv_slot[nb] = reverse_slot[c * 6 + slot];
                        heap.push(Reverse((level.max(key(terrain[nb])), nb)));
                    }
                }
            }
            area.iter_mut().for_each(|a| *a = 1.0);
            for &c in order.iter().rev() {
                let r = neighbor_ids[c * 6 + recv_slot[c] as usize] as usize;
                if !sea[r] {
                    area[r] += area[c];
                }
            }
        }
        for &c in &order {
            let edge = c * 6 + recv_slot[c] as usize;
            let chord = pipe_length[edge];
            let receiver = terrain[neighbor_ids[edge] as usize].max(sea_level);
            let f = K_DT * (HEX_AREA * area[c]).sqrt() / chord;
            let lifted = (terrain[c] + uplift[c] + f * receiver) / (1.0 + f);
            terrain[c] = lifted.min(receiver + slope_cap * chord).max(sea_level);
        }
    }
}
