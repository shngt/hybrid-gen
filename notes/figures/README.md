# Qualitative figures (Horizon)

Rendered by `crossdecode_reimpl/visual_decode_story.py` (style of `visual_decode.py`). Checkpoints: `shp_v2_sdf1` (SDF-only)
vs `joint_nvf_v1` (joint: SDF head + point head), both ep 999, one seed each. Meshes: marching cubes 128³, all components
kept. Point head: SDF-seeded projection (grid points with |sdf| < 0.07, two displacement steps), as in `visual_decode.py`.
Titles: per-shape near-surface occupancy IoU from `gain_nocross.py`; "sheet frac" = fraction of surface samples whose SDF
label is outside on both sides (δ = 0.0025, `data_prep/no_crossing_frac.py`).

Shapes are selected by rule, not by eye: the chair is the val chair whose joint-minus-SDF gain is closest to the chair mean;
cap and bathtub are the two val shapes per category with the highest sheet fraction.

| file | shape | what it shows |
|---|---|---|
| chair_sdf_vs_joint.png | chair, sheet frac 0.00 | typical chair: both SDF meshes near-identical (IoU 0.888 vs 0.897) |
| cap1_sdf_vs_joint_vs_pointhead.png | cap, sheet frac 0.99 | open single-sided surface: neither SDF head produces a surface (only fragments); the point head recovers the full shape |
| cap2_sdf_vs_joint_vs_pointhead.png | cap, sheet frac 0.73 | SDF meshes keep only the visor; the point head recovers the crown |
| bathtub1_sdf_vs_joint_vs_pointhead.png | bathtub, sheet frac 1.00 | same as cap1 |
| bathtub2_sdf_vs_joint_vs_pointhead.png | bathtub, sheet frac 1.00 | same as cap1 |

Reading: on shapes that are almost entirely open sheets, the ray-stab SDF labels contain no inside at all, so an SDF head
(alone or joint) has no zero level set to learn; the point head's closest-point target has no such problem. The joint
model's measured SDF gain at sheets (`notes/horizon_dec2026/04_*`) is a partial-sheet effect and is not visible on these
extreme shapes.
