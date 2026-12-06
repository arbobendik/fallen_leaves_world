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
// the prototype settles within about 100 iterations;; the pass ends earlier once at most SETTLED_SHARE of land moved more than 1 unit in a step
pub const STREAM_POWER_ITERS: usize = 100;
const SETTLED_SHARE: f32 = 0.01;
// receivers settle early: reroute every iteration for the first 10, then every 10th
const REROUTE_ALWAYS: usize = 10;
const REROUTE_EVERY: usize = 10;
// sediment fills the sea bed up to 1 unit below sea level, as the erosion step's shelf rule: the coastline stays where the noise put it
const SHELF_DEPTH: f32 = 1.0;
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
    // eroded volume in transit down the receiver tree, in height units times mean chords squared
    pub sediment: Vec<f64>,
    // each cell's area from its own chords, as the erosion shader's cell_area
    cell_area: Vec<f64>,
    // sea cells sediment can reach from the coast over beds that never rise, in breadth-first order from the coast (rank)
    sea_order: Vec<usize>,
    rank: Vec<u32>,
    pub exported: f64,
    // cumulative uplift in, eroded, deposited at sea, pit lift (rock the implicit update adds where a cell rises above h + uplift toward a
    // higher receiver);; sediment still in transit after the last step;; the start's above-sea land volume (mean-cell areas) as their unit
    pub ledger: [f64; 4],
    pub in_transit: f64,
    // share of land cells whose height changed by more than 1 unit in the last step
    pub moving: f32,
    pub land_volume: f64,
    pub iter: usize,
}

impl StreamPower {
    pub fn new(terrain: &[f32], sea_level: f32, world_height: f32, ws: i32, pipe_length: &[f32]) -> Self {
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
            cell_area: (0..n)
                .map(|c| {
                    let chords = pipe_length[c * 6..c * 6 + 6].iter().filter(|l| **l > 0.0);
                    let mean = chords.clone().sum::<f32>() / chords.count() as f32;
                    (HEX_AREA * mean * mean) as f64
                })
                .collect(),
            sea_order: Vec::with_capacity(n),
            rank: vec![u32::MAX; n],
            exported: 0.0,
            ledger: [0.0; 4],
            in_transit: 0.0,
            moving: 1.0,
            land_volume: terrain.iter().map(|&h| (h - sea_level).max(0.0) as f64 * HEX_AREA as f64).sum(),
            iter: 0,
        }
    }

    pub fn done(&self) -> bool {
        self.iter >= STREAM_POWER_ITERS || self.moving <= SETTLED_SHARE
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
            let (sea_order, rank) = (&mut self.sea_order, &mut self.rank);
            sea_order.iter().for_each(|&c| rank[c] = u32::MAX);
            sea_order.clear();
            for c in order.iter().map(|&l| neighbor_ids[l * 6 + recv_slot[l] as usize] as usize).filter(|&c| sea[c]) {
                if rank[c] == u32::MAX {
                    rank[c] = sea_order.len() as u32;
                    sea_order.push(c);
                }
            }
            let mut k = 0;
            while k < sea_order.len() {
                let c = sea_order[k];
                for nb in (0..6).map(|s| neighbor_ids[c * 6 + s]).filter(|&nb| nb >= 0 && sea[nb as usize] && terrain[nb as usize] <= terrain[c]) {
                    if rank[nb as usize] == u32::MAX {
                        rank[nb as usize] = sea_order.len() as u32;
                        sea_order.push(nb as usize);
                    }
                }
                k += 1;
            }
            area.iter_mut().for_each(|a| *a = 1.0);
            for &c in order.iter().rev() {
                let r = neighbor_ids[c * 6 + recv_slot[c] as usize] as usize;
                if !sea[r] {
                    area[r] += area[c];
                }
            }
        }
        let cell_area = |c: usize| self.cell_area[c];
        let sediment = &mut self.sediment;
        let mut moved = 0.0f32;
        for &c in order.iter() {
            let edge = c * 6 + recv_slot[c] as usize;
            let chord = pipe_length[edge];
            let receiver = terrain[neighbor_ids[edge] as usize].max(sea_level);
            let f = K_DT * (HEX_AREA * area[c]).sqrt() / chord;
            let lifted = (terrain[c] + uplift[c] + f * receiver) / (1.0 + f);
            let before = terrain[c] + uplift[c];
            let old = terrain[c];
            terrain[c] = lifted.min(receiver + slope_cap * chord).max(sea_level);
            moved += f32::from(u8::from((terrain[c] - old).abs() > 1.0));
            let eroded = (before - terrain[c]).max(0.0) as f64 * cell_area(c);
            sediment[c] += eroded;
            self.ledger[0] += uplift[c] as f64 * cell_area(c);
            self.ledger[1] += eroded;
            self.ledger[3] += (terrain[c] - before).max(0.0) as f64 * cell_area(c);
        }
        // summits to coast, then sea cells outward from the coast: a land cell hands its load to its receiver;; a sea cell fills its bed up to
        // SHELF_DEPTH below sea level and spills the rest seaward over neighbours whose bed is not higher, by bed drop, flats evenly
        // (a geometric spill, not a transport law);; a cell with nowhere to spill exports what it cannot hold (the ocean cannot take what uplift feeds in)
        let rank = &self.rank;
        for &c in order.iter().rev() {
            let r = neighbor_ids[c * 6 + recv_slot[c] as usize] as usize;
            sediment[r] += std::mem::take(&mut sediment[c]);
        }
        for &c in self.sea_order.iter() {
            let fill = (sediment[c] / cell_area(c)).min((sea_level - SHELF_DEPTH - terrain[c]).max(0.0) as f64);
            terrain[c] += fill as f32;
            self.ledger[2] += fill * cell_area(c);
            let rest = std::mem::take(&mut sediment[c]) - fill * cell_area(c);
            let seaward = (0..6).map(|s| neighbor_ids[c * 6 + s])
                .filter(|&nb| nb >= 0 && rank[nb as usize] != u32::MAX && rank[nb as usize] > rank[c] && terrain[nb as usize] <= terrain[c]);
            let weight = |nb: i32| (terrain[c] - terrain[nb as usize]) as f64 + 1e-3;
            let total: f64 = seaward.clone().map(weight).sum();
            if total == 0.0 {
                self.exported += rest;
            }
            for nb in seaward.filter(|_| total > 0.0) {
                sediment[nb as usize] += rest * weight(nb) / total;
            }
        }
        self.in_transit = sediment.iter().sum();
        self.moving = moved / order.len() as f32;
        self.iter += 1;
    }
}
