// stream power pass (cordonnier et al. 2016), the first stage of the erosion the user runs, one iteration per step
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
pub const STREAM_POWER_ITERS: usize = 100;
// receivers settle early: reroute every iteration for the first 10, then every 10th
const REROUTE_ALWAYS: usize = 10;
const REROUTE_EVERY: usize = 10;
// sqrt(3) / 2, a hex cell's area in mean chords squared
const HEX_AREA: f32 = 0.866025403784;

pub struct StreamPower {
    sea_level: f32,
    sea: Vec<bool>,
    uplift: Vec<f32>,
    slope_cap: f32,
    order: Vec<usize>,
    recv_slot: Vec<u32>,
    area: Vec<f32>,
    // eroded volume in transit down the receiver tree, in height units times mean chords squared;; stamp marks a deposit's walk at sea
    pub sediment: Vec<f64>,
    stamp: Vec<u32>,
    walk: u32,
    pub iter: usize,
}

impl StreamPower {
    pub fn new(terrain: &[f32], sea_level: f32, world_height: f32, ws: i32) -> Self {
        let n = terrain.len();
        let top = terrain.iter().cloned().fold(sea_level, f32::max);
        let lift = UPLIFT_PER_ITER * world_height / 500.0 / (top - sea_level);
        Self {
            sea_level,
            sea: terrain.iter().map(|&h| h <= sea_level).collect(),
            uplift: terrain
                .iter()
                .map(|&h| lift * (h - sea_level).max(0.0))
                .collect(),
            slope_cap: SLOPE_CAP * world_height / 500.0 * 500.0 / ws as f32,
            order: Vec::with_capacity(n),
            recv_slot: vec![0u32; n],
            area: vec![1.0f32; n],
            sediment: vec![0.0; n],
            stamp: vec![0; n],
            walk: 0,
            iter: 0,
        }
    }

    pub fn done(&self) -> bool {
        self.iter >= STREAM_POWER_ITERS
    }

    pub fn step(
        &mut self,
        terrain: &mut [f32],
        neighbor_ids: &[i32],
        reverse_slot: &[u32],
        pipe_length: &[f32],
    ) {
        let n = terrain.len();
        let (sea_level, slope_cap) = (self.sea_level, self.slope_cap);
        let (sea, uplift) = (&self.sea, &self.uplift);
        let (order, recv_slot, area) = (&mut self.order, &mut self.recv_slot, &mut self.area);
        if self.iter < REROUTE_ALWAYS || self.iter % REROUTE_EVERY == 0 {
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
        // a cell's area from its own chords, as the erosion shader's cell_area
        let cell_area = |c: usize| {
            let chords = pipe_length[c * 6..c * 6 + 6].iter().filter(|l| **l > 0.0);
            let mean = chords.clone().sum::<f32>() / chords.count() as f32;
            (HEX_AREA * mean * mean) as f64
        };
        let sediment = &mut self.sediment;
        for &c in order.iter() {
            let edge = c * 6 + recv_slot[c] as usize;
            let chord = pipe_length[edge];
            let receiver = terrain[neighbor_ids[edge] as usize].max(sea_level);
            let f = K_DT * (HEX_AREA * area[c]).sqrt() / chord;
            let lifted = (terrain[c] + uplift[c] + f * receiver) / (1.0 + f);
            let before = terrain[c] + uplift[c];
            terrain[c] = lifted.min(receiver + slope_cap * chord).max(sea_level);
            sediment[c] += (before - terrain[c]).max(0.0) as f64 * cell_area(c);
        }
        // summits to coast: each cell hands its load to its receiver;; at sea the receiving cell's bed rises up to sea level and the
        // rest walks on to its lowest sea neighbour not yet visited by this load (a fill rule, not a transport law);; at a dead end
        // the rest stays in transit on that last cell, so no sea bed ever rises past sea level and the land update sees what it saw before
        let (stamp, walk) = (&mut self.stamp, &mut self.walk);
        for &c in order.iter().rev() {
            let edge = c * 6 + recv_slot[c] as usize;
            let (mut load, mut at) = (std::mem::take(&mut sediment[c]), neighbor_ids[edge] as usize);
            if !sea[at] {
                sediment[at] += load;
                continue;
            }
            *walk += 1;
            stamp[at] = *walk;
            loop {
                let fill = (load / cell_area(at)).min(((sea_level - terrain[at]).max(0.0)) as f64);
                terrain[at] += fill as f32;
                load -= fill * cell_area(at);
                let next = (0..6).map(|s| neighbor_ids[at * 6 + s]).filter(|&nb| nb >= 0 && sea[nb as usize] && stamp[nb as usize] != *walk);
                match next.min_by(|&a, &b| terrain[a as usize].total_cmp(&terrain[b as usize])) {
                    Some(nb) if load > 0.0 => (at, stamp[nb as usize]) = (nb as usize, *walk),
                    _ => break,
                }
            }
            sediment[at] += load;
        }
        self.iter += 1;
    }
}
