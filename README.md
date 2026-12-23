# Potential fire extent on construction sites from one 360° image

Fires on construction sites often involve insulation. In 93 large fires on construction sites in South Korea between 2000 and 2019, sparks from hot work were the main source of ignition, and urethane foam and Styrofoam made up most of the combustible materials ([Ann and Koo, 2023](https://doi.org/10.3390/s23229095)). This insulation is often stored in stacks inside the building. The site manager sees the stacks but does not know how far a fire could spread. This is why we started this study.

The study estimates the potential extent of the fire from a single 360° image. It finds the stacks that could burn and measures their size, the size of the room and the position of the stacks in it. From these it estimates whether a fire would stay at one stack, spread to other stacks or threaten the whole room. With the stored material recorded on the site, this gives a basis for classifying the current hazard level and for acting before a fire starts.

![Steps for one test scene](docs/overview.gif)

*From one 360° image to the simulated fire, test scene 08047.*

![Three test scenes with the three extents](docs/extents.gif)

*One scene of each class. The class comes from the 360° image, and the fire below it is simulated with FDS. Fine flames and light on the surfaces were added to the simulated flames.*

## Paper

> **Potential fire extent on construction sites estimated from room and stack sizes in one 360° image**<br>
> Hojune Ann, Dongkyu Hwang, Jong-Jae Lee. Sejong University, Seoul, Republic of Korea. Manuscript in preparation for submission.

The study continues two earlier papers, which show whether a fire can start:

- H. Ann, K. Y. Koo. Deep learning based fire risk detection on construction sites. *Sensors* 23 (2023) 9095. [doi:10.3390/s23229095](https://doi.org/10.3390/s23229095). Sparks and insulation foam in the same camera view.
- H. Ann, D. Hwang, K. Y. Koo, J.-J. Lee. Distance-based hot-work fire risk classification on construction sites with simulation-based validation. *Fire Technology* 63 (2027) 34. [doi:10.1007/s10694-026-02044-5](https://doi.org/10.1007/s10694-026-02044-5). Distance between hot work and combustible material.

This repository holds the code, the data and the results of the new paper. The code also writes each room as an input file for the Fire Dynamics Simulator (FDS).

## Results

| | |
|---|---|
| Room, 382 scenes of nine sites | 88 % median overlap with the laser scan (61 to 75 % for published networks) |
| Room, 53 photographs from a real 360° camera in one building | 88 % median overlap with the floor plan (70 % for the best published network, 74 % for a network fine-tuned on laser scans of sites) |
| Stacks of boards and insulation, 37 objects | 0.14 m median error of the position, 5.5 % of the ignition distance |
| Extent of the fire, 66 scenes with stored boards | same class as from the laser scan in 52 scenes with the outlines of SAM 3 after a review by the user, compared with 32 to 34 scenes for published layout networks with one typical size per type of stack. With 13 missing stacks drawn by hand (ten not detected by SAM 3, three discarded in the review), 56 scenes |
| Rooms of a layout network fine-tuned on laser scans of sites, 35 scenes of the independent test | with the same stacks, same class in 26 scenes, compared with 24 for the proposed rooms (no significant difference) |
| FDS, 53 rooms | same class as from the equations in 50 rooms |

`python results/summary.py` prints these numbers and the tables behind them. All settings, the input values of the simulations and further results are in [`docs/settings_and_further_results.pdf`](docs/settings_and_further_results.pdf), with the test on photographs from a real camera, the rooms of 24 test scenes drawn at random and the 66 scenes with stored boards.

The weights of the room network were trained on synthetic sites, without photographs or laser scans as training labels. The size of the errors in these sites and the rules that close a room were set on 118 laser scans of five sites, which are not among the nine test sites of the rooms.

### Photographs from a real 360° camera

The photographs and the floor plans of this test belong to the [Hilti-Trimble-Oxford data set](https://github.com/Hilti-Research/hilti-trimble-slam-challenge-2026) (Centanni et al., *IEEE Robotics and Automation Letters* 11 (12), 2026, 14676–14683, [doi:10.1109/LRA.2026.3747660](https://doi.org/10.1109/LRA.2026.3747660), CC BY-NC-SA 3.0) and are not part of this repository. [`results/rooms_real_camera.csv`](results/rooms_real_camera.csv) names the recording and the time of each photograph and holds the rooms of all methods. The heights in the data set do not count from the visible floor. A first run, which took them as the camera height, gave a median overlap of only 70 %, and its results are in the last column. The camera height was then measured at the foot of the walls in the photographs, and nothing else was changed.

### Scenes in the figures

The first two digits of a scene number denote the site.

| Figure of the paper | Scene |
|---|---|
| 1, polystyrene foam and its simulated fire | 03053 |
| 2, overview of the method | 08047 |
| 3 (a–c), room layout from the cues of one image | 08024 |
| 4 (a, b) and 4 (c), rooms of the proposed method and of published networks | 03018 and 06034 |
| 6 (a, b), boxes of the stacks | 05017 |
| 7 (a), (b) and (c), one scene of each class | 08052, 08040 and 08047 |
| Section 3.4, single stack in a room of 30 m² | 08000 |

## Quick start

```
git clone https://github.com/HojuneAnn-Research/construction-fire-extent-360.git
cd construction-fire-extent-360
pip install -r requirements.txt
python examples/one_scene.py scene_08047
```

The example starts from the depth maps, labels and line segments of the image, which are stored in `examples/scenes`. It runs the room network, closes the room, fits the stacks and estimates the extent in about half a minute without a graphics card:

```
scene_08047                      this run   paper    laser scan
  floor area (m2)             266.0    265.9    279.3
  heat release (MW)           13.93    13.95    17.97
  hot layer (deg C)             397      397      432
  extent                   whole room, whole room, whole room
```

It also draws the plan and writes the FDS input. The code was tested with Python 3.13 on Linux. Two small C files are compiled with `gcc` at the first call.

### Your own numbers

The estimate needs only the corners of the room and the boxes of the stacks (m), however they were measured:

```python
import sys

sys.path.append("extent")
from extent import Room, Stack, predict

room = Room([[0, 0], [12, 0], [12, 8], [0, 8]], ceiling_height=3.0)
# x, y, direction, length, width, height
stacks = [Stack(2.0, 2.0, 0.0, 2.5, 1.25, 1.0), Stack(5.5, 2.0, 0.0, 2.5, 1.25, 1.0)]
result = predict(stacks, room)
print(result.name, f"{result.heat_release / 1000:.1f} MW, {result.gas_temperature:.0f} deg C")
# whole room 8.0 MW, 470 deg C
```

A stack is taken as expanded polystyrene (EPS) unless another material is given, for example `Stack(..., material="PIR")`. The result is an estimate for research and does not replace a fire risk assessment.

## Contents

| File | Step |
|---|---|
| **`room/`** | **closed room from the cues of the image** |
| `network.py`, `weights/room_network.pt` | the cues in the plan, the network and its three trained versions |
| `closing.py` | end of the room at openings and narrow passages |
| `wall_lines.py`, `straight_walls.py` | directions of the walls from the lines of the image, and the closed sequence of straight walls |
| `stacks_in_room.py` | the room closed again around its stacks |
| `synthetic_floors.py`, `training.py` | generator of the synthetic sites and training of the network |
| `reference.py` | the same rules for the points of a laser scan |
| **`stacks/`** | **boxes of the stacks from their outlines** |
| `layers.py` | shape from the samples of SAM 3D Objects, fitted to the outline in 16 layers |
| `distance.py` | distance from the edge of the floor and two depth maps |
| `sheet_edges.py`, `sheet_box.py` | direction from the straight edges of the sheets, and the upright box of a stack of whole sheets |
| `hidden.py` | parts of the outline that something nearer hides |
| **`extent/`** | **fire** |
| `extent.py` | heat release, groups of stacks that ignite each other, hot layer and class |
| `fds_input.py` | FDS input of the same room |
| **`docs/`** | [settings and further results](docs/settings_and_further_results.pdf) (PDF) and the animations |
| **`data/`**, **`results/`**, **`examples/`** | rooms and stacks of the 66 scenes ([description](data/README.md)); errors of all rooms and stacks, classes with these and with other rooms and stack sizes, and simulations; one scene from the cues to the FDS input |

## Reproducing the results

```
python extent/extent.py data/scenes_66.json                     # classes of the 66 scenes
python extent/fds_input.py data/scenes_66.json scene_08047 out  # FDS input of one scene
mpiexec -n 5 fds scene_08047.fds                                # in the folder out, with FDS 6.11.1

python room/synthetic_floors.py 1000000 4000 floors_0.npz       # first of eight files, 4000 floors each
python room/training.py room_network.pt floors_*.npz --seed 0 1 2
```

The seeds of the eight files start at 1000000, 1100000, ... 1700000. The training needs a graphics card.

## A new image

The programs of other teams are not part of this repository and have to be installed from their own pages:

| Input | Program |
|---|---|
| labels of the building and outlines of the stacks | [SAM 3](https://github.com/facebookresearch/sam3) |
| depth maps | [PanDA](https://github.com/caozidong/PanDA), [DAP](https://github.com/Insta360-Research-Team/DAP), [DA²](https://github.com/EnVision-Research/DA-2) |
| generated shapes of the stacks | [SAM 3D Objects](https://github.com/facebookresearch/sam-3d-objects) |

[`data/README.md`](data/README.md) describes the arrays that the scripts read. The scripts that call these programs and cut the views of the panorama are not included.

## Data and licence

The code is released under the MIT licence ([LICENSE](LICENSE)). The data, results and pictures are released under CC BY 4.0 ([LICENSE-DATA](LICENSE-DATA)). They are derived from the laser scans of [Rohbau3D](https://github.com/RauchLukas/rohbau3d) (Rauch and Braml, 2025, [doi:10.1038/s41597-025-05827-7](https://doi.org/10.1038/s41597-025-05827-7), CC BY 4.0), from which the panoramas were rendered. The complete scans are available from [their authors](https://doi.org/10.60776/ZWJFI4). The table `results/rooms_real_camera.csv` is derived from the Hilti-Trimble-Oxford data set and keeps the licence of that data set, CC BY-NC-SA 3.0.

If you use this repository, please cite the paper. Its reference will be added after publication.

This work was supported by the National Research Foundation of Korea (NRF) grant funded by the Korea government (MSIT) (RS-2026-25484684).
