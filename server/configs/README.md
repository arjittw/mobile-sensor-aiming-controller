# AimLink setup configs

One JSON file per physical thing. The **file name is the id** (`monitor.json` -> `monitor`).
Add / edit files at any time - the phone re-reads this folder when you tap **Refresh**
(no server restart). Pick the active screen + marker in the phone app ("Setup" card); the choice is stored in
`active.json` and restored on the next start. Broken files still show up on the phone, marked with their error.

All lengths are **metres**, angles **degrees**.

```
configs/
  screens/   monitor.json  tv.json          <- your displays
  markers/   aruco_20cm.json  aruco_40cm_tv.json  chessboard_9x6.json
  active.json                               <- written by the app
```

## World frame ("H-frame")
Origin = centre of the screen's lit area. `+X` right, `+Y` into the screen (you stand at negative Y), `+Z` up.

## screens/*.json
| field | meaning |
|---|---|
| `name` | label shown on the phone |
| `width_m`, `height_m` | **lit area** only (no bezel) |
| `resolution_px` | `[w, h]` of the display; omit to auto-detect the primary display |
| `origin_px` | top-left of this display inside the OS desktop (`[0,0]` for the primary; 2nd display e.g. `[2560,0]`) |
| `bottom_height_m` | floor -> **bottom edge of the lit picture** (easy to measure with a tape). The centre height is computed automatically: `bottom_height_m + height_m / 2`. Used to put floor markers at the right height. (Old files with `center_height_m` still load.) |
| `default_phone_pos_m` | `[x,y,z]` fallback standing position (H-frame) used until vision provides one |
| `notes` | free text |

## markers/*.json
Common (where it lies - always **flat on the floor**):
| field | meaning |
|---|---|
| `type` | `"aruco"` or `"chessboard"` |
| `distance_from_screen_m` | screen surface -> marker **centre**, perpendicular to the screen |
| `offset_right_m` | sideways from the screen's centre line (+ = right, seen from where you stand) |
| `height_above_floor_m` | usually `0` (board on a stand / thick foam: its thickness) |
| `rotation_deg` | `0` = marker's "up" edge points to the screen, + = counter-clockwise seen from above |

ArUco: `dictionary` (e.g. `DICT_4X4_50`), `marker_id`, `marker_size_m` (side of the **black** square).

Chessboard: `inner_corners` `[cols, rows]` (inner corners, not squares), `square_size_m`.

Marker centre in the world frame is computed as
`(offset_right_m, -distance_from_screen_m, -(screen.bottom_height_m + screen.height_m / 2) + height_above_floor_m)`.

## Measuring tips
* Measure the **printout**, not the file. Printers scale. Measure 10 chessboard squares and divide.
* Stick the print on something flat and rigid. A curled sheet ruins the pose estimate.
* Use a laser measure for `distance_from_screen_m`; 1 cm of error here is 1 cm of aim error on the screen.
