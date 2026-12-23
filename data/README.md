# Data

## `scenes_66.json`

Rooms and stacks of the 66 scenes in which boards or insulation are stored, from the image and from the laser scan. Every scene has the keys

| Key | Content |
|---|---|
| `site`, `camera_height` | construction site, height of the camera above the floor (m) |
| `image` | room and stacks from the 360° image |
| `image_sam3` | the same with the outlines of SAM 3 alone, for the 13 scenes in which a stack was drawn by hand |
| `laser` | room and stacks from the laser scan |

and `image`, `image_sam3` and `laser` have the keys

| Key | Content |
|---|---|
| `outline` | corners of the closed room on the floor plan (m) |
| `ceiling_height` | m |
| `axis` | direction of the main walls (rad) |
| `wall_distance` | distance of the first wall or column in 360 directions (m), `null` where the scan shows none |
| `stacks` | upright boxes: centre `x`, `y`, direction `yaw` of the side `length`, `width`, `height` (m, rad), `in_room` |

The camera is the origin of the plan. The x axis points to the middle of the panorama and the y axis to its left side. Direction *i* of `wall_distance` is the column of the panorama at the longitude −180° + *i*.

## Cues of an image (`../examples/scenes/*.npz`)

These arrays are the input of [`room/network.py`](../room/network.py). They hold 360 directions and, where an image is stored, 512 rows from the zenith to the nadir.

| Key | Size | Content |
|---|---|---|
| `camera_height`, `ceiling_height` | | m above the floor |
| `depth` | 3 × 360 × 512 | depth maps of PanDA, DAP and DA² along the line of sight, in the units of each network |
| `depth_fit` | 3 × 3 | scale and shift that put the floor and the ceiling at their heights, and the remaining error |
| `labels` | 360 × 512 | labels of SAM 3, one bit each: 1 floor, 2 ceiling, 4 wall, 8 column, 16 window, 32 door |
| `floor_edge`, `floor_beyond` | 360 | distance at which the floor ends (m), and what lies beyond it: 2 wall, 3 window, 4 door, 5 column, 6 ceiling, 7 floor, 1 other, 0 no edge |
| `ceiling_edge`, `ceiling_beyond` | 360 | the same for the ceiling, as an elevation (rad) |
| `wall_top` | 360 × 3 | elevation at which the ceiling ends and at which the first wall below it begins, and height of this wall (deg) |
| `segments` | n × 10 | line segments (LSD) of perspective views: normal of the plane through the segment and the camera (3), length (rad), both ends as directions (2 × 3) |

Scene 08047 also holds the input of [`stacks/sheet_box.py`](../stacks/sheet_box.py): `masks` (packed bits, 1024 × 2048), `rays`, `hidden`, `first`, `seen` and `other_boxes` (goods that are not whole sheets).
