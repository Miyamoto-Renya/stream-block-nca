//! Transformer layer-chain topology parser and exact 1D Neumann depth Laplacian engine
//! (SPEC.md §5.5).

use std::collections::BTreeMap;

use crate::types::ParamKind;

/// Known transformer container segment names that precede a numeric layer index.
const LAYER_CONTAINERS: &[&str] = &[
    "layers",
    "layer",
    "h",
    "blocks",
    "block",
    "trf_blocks",
    "decoder_layers",
    "encoder_layers",
    "transformer_layers",
];

/// Parsed `(layer_idx, group_key)` extracted from a parameter name.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParsedLayer {
    pub layer_idx: usize,
    pub group_key: String,
}

/// Parse a parameter name into `(layer_idx, group_key)` per SPEC.md §5.5.
///
/// Examples:
/// - `"model.layers.0.mlp.down_proj.weight"` -> `Some(ParsedLayer { layer_idx: 0, group_key: "model.layers.*.mlp.down_proj.weight" })`
/// - `"transformer.h.5.mlp.c_fc.weight"` -> `Some(ParsedLayer { layer_idx: 5, group_key: "transformer.h.*.mlp.c_fc.weight" })`
/// - `"lm_head.weight"` -> `None`
pub fn parse_layer_key(name: &str) -> Option<ParsedLayer> {
    let segs: Vec<&str> = name.split('.').collect();
    if segs.is_empty() {
        return None;
    }

    // Rule 1: container token followed immediately by an all-digit layer index.
    for i in 0..segs.len().saturating_sub(1) {
        if LAYER_CONTAINERS.contains(&segs[i]) {
            if let Some(idx) = parse_ascii_usize(segs[i + 1]) {
                let mut replaced = segs.clone();
                replaced[i + 1] = "*";
                return Some(ParsedLayer {
                    layer_idx: idx,
                    group_key: replaced.join("."),
                });
            }
        }
    }

    // Rule 2: token prefixed with "layer" or "block" followed directly by ASCII digits (e.g., "layer0").
    for (i, &seg) in segs.iter().enumerate() {
        for prefix in ["layer", "block"] {
            if let Some(rest) = seg.strip_prefix(prefix) {
                if let Some(idx) = parse_ascii_usize(rest) {
                    let placeholder = format!("{prefix}*");
                    let mut parts: Vec<String> = segs.iter().map(|s| (*s).to_string()).collect();
                    parts[i] = placeholder;
                    return Some(ParsedLayer {
                        layer_idx: idx,
                        group_key: parts.join("."),
                    });
                }
            }
        }
    }

    // Rule 3: generic standalone numeric segment when there are at least 2 segments.
    if segs.len() >= 2 {
        for (i, &seg) in segs.iter().enumerate() {
            if let Some(idx) = parse_ascii_usize(seg) {
                let mut replaced = segs.clone();
                replaced[i] = "*";
                return Some(ParsedLayer {
                    layer_idx: idx,
                    group_key: replaced.join("."),
                });
            }
        }
    }

    None
}

#[inline]
fn parse_ascii_usize(s: &str) -> Option<usize> {
    if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    s.parse::<usize>().ok()
}

/// Ordered depth chain of `Core2D` parameter slots sharing the same module group.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DepthChain {
    pub group_key: String,
    pub slots: Vec<usize>,
}

/// Flat 1D Neumann stencil lookup table ready for zero-branch GPU `sbn_depth_laplacian` upload.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DepthStencilTable {
    pub slot_cur: Vec<i32>,
    pub slot_prev: Vec<i32>,
    pub slot_next: Vec<i32>,
}

impl DepthStencilTable {
    #[inline]
    pub fn len(&self) -> usize {
        self.slot_cur.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.slot_cur.is_empty()
    }
}

/// Maintains inter-layer depth-chain topology across registered `Core2D` parameters.
#[derive(Clone, Debug, Default)]
pub struct Topology {
    /// Deterministic map: `group_key -> Vec<(layer_idx, slot)>`.
    groups: BTreeMap<String, Vec<(usize, usize)>>,
}

impl Topology {
    pub fn new() -> Self {
        Self::default()
    }

    /// Register a parameter into the topology. Only `ParamKind::Core2D` parameters with a
    /// parsed layer index join depth chains.
    pub fn add_param(&mut self, slot: usize, name: &str, kind: ParamKind) -> Option<ParsedLayer> {
        if kind != ParamKind::Core2D {
            return None;
        }
        let parsed = parse_layer_key(name)?;
        let entry = self.groups.entry(parsed.group_key.clone()).or_default();
        entry.push((parsed.layer_idx, slot));
        entry.sort_unstable();
        Some(parsed)
    }

    /// Return all active depth chains with length `>= 2`.
    pub fn chains(&self) -> Vec<DepthChain> {
        self.groups
            .iter()
            .filter(|(_, members)| members.len() >= 2)
            .map(|(group_key, members)| DepthChain {
                group_key: group_key.clone(),
                slots: members.iter().map(|&(_, slot)| slot).collect(),
            })
            .collect()
    }

    /// Build the flat `(slot_cur, slot_prev, slot_next)` table for GPU `sbn_depth_laplacian`.
    pub fn build_stencil_table(&self) -> DepthStencilTable {
        let mut table = DepthStencilTable::default();
        for members in self.groups.values() {
            let l = members.len();
            if l < 2 {
                continue;
            }
            for pos in 0..l {
                let cur = members[pos].1 as i32;
                let prev = members[pos.saturating_sub(1)].1 as i32;
                let next = members[(pos + 1).min(l - 1)].1 as i32;
                table.slot_cur.push(cur);
                table.slot_prev.push(prev);
                table.slot_next.push(next);
            }
        }
        table
    }

    /// Compute the exact 1D reflective Neumann depth Laplacian for `e` and `gamma_bar`
    /// into `de_out` and `dg_out` (SPEC.md §5.5).
    pub fn compute_depth_laplacian(
        &self,
        e: &[f32],
        e_init: &[i32],
        gamma_bar: &[f32],
        de_out: &mut [f32],
        dg_out: &mut [f32],
    ) {
        debug_assert_eq!(e.len(), e_init.len());
        debug_assert_eq!(e.len(), gamma_bar.len());
        debug_assert_eq!(e.len(), de_out.len());
        debug_assert_eq!(e.len(), dg_out.len());

        de_out.fill(0.0);
        dg_out.fill(0.0);

        for members in self.groups.values() {
            let l = members.len();
            if l < 2 {
                continue;
            }
            for pos in 0..l {
                let cur = members[pos].1;
                if e_init[cur] == 0 {
                    de_out[cur] = 0.0;
                    dg_out[cur] = 0.0;
                    continue;
                }
                let prev = members[pos.saturating_sub(1)].1;
                let next = members[(pos + 1).min(l - 1)].1;

                let e_c = e[cur];
                let g_c = gamma_bar[cur];

                let e_l = if e_init[prev] != 0 { e[prev] } else { e_c };
                let e_r = if e_init[next] != 0 { e[next] } else { e_c };
                let g_l = if e_init[prev] != 0 {
                    gamma_bar[prev]
                } else {
                    g_c
                };
                let g_r = if e_init[next] != 0 {
                    gamma_bar[next]
                } else {
                    g_c
                };

                de_out[cur] = 0.5_f32 * (e_l + e_r) - e_c;
                dg_out[cur] = 0.5_f32 * (g_l + g_r) - g_c;
            }
        }
    }
}
