<!-- Words in curly brackets are filled in by build_bom.py. Any other curly bracket breaks the build: write it twice. -->
# Assumptions and exclusions

## Scope
The overhead crane is already in the hangar, so its price is not in the BOM. The BOM has only what we add to it: two lidars with brackets, a position sensor, an interface to the bridge drive and an inspection. The total does not include facility power, transport, import duties, sales tax, or labour for installation, software and commissioning.

## Prices and ranges
Prices are estimates from public pages of December 2026, not quotes. Where we found two or more prices, they set the low and the high value. Prices in euros use 1.1127 USD per EUR, the rate in the sample BOM of GMR. Lines marked (GMR) use the price from that sample BOM. "Estimate" and "quote required" mean that there is no public price we can rely on.

## Technical assumptions
Three things need a check on the real site. First, the software must be able to start and stop the crane bridge. Second, the wheel slip and gyro drift of the robots are our own careful assumptions, because the makers publish no values. Third, each scanner bracket must hold its angle while the crane moves. A real system can measure the angle again at the end of the drive.

# System write-up

## Architecture
The system has ten lidars of two low-cost types and no other perception sensor. If the laser distance sensor on the crane rail also counts, we use 11 of the 20 allowed sensors. Eight are mounted: two Livox Mid-360 below the girder of the crane bridge, four Mid-360 on the long walls and one Livox Avia on each end wall. Two Clearpath Husky A300 robots carry one Mid-360 each. Every part has one job. The walls find the object in four seconds and see its sides. The crane sees the upper surfaces. The robots see the belly and the lower wing surfaces, which nothing else can see.

We compared more than ten designs in simulation before we chose this one: with and without the crane, with one and two robots, and with eight types of lidar. The order of importance was coverage of at least 99%, then a short scan, then a low price. We chose cheap lidars at many places, because coverage is limited by line of sight and not by precision. Expensive terrestrial scanners (Leica BLK360 and RTC360) got only a rough test with fewer points, so we make no claim about their best result.

The software is a simulation in Python with a strict border between two sides. The truth side knows the object. It casts the laser beams, adds the errors and checks for collisions. The pipeline side knows only the hangar STL, sensor readings and estimated positions. An automatic test fails if pipeline code reads an object or imports the truth side. Sensor values are worse than the datasheet on purpose: range noise is 1.5 times the datasheet value and grows with distance, and 0.3% of all points are false.

## Scan strategy
1. **First look, 4 s.** All eight mounted scanners record. Each one finds its own angle, and the points that the hangar map does not explain are the object.
2. **Go on only while it helps.** Each mounted scanner records in pieces of 2 s and stops when a piece adds less than 10% new surface. A scanner that sees no object stops after the first look.
3. **Crane.** The bridge drives at 0.33 m/s, only as far as the object needs, and its scanners record on the way. It stays parked if the object is taller than 18 m in its way.
4. **Robots.** Two robots are better than one: in three runs each on the 787, one robot needed 208 to 351 s and reached 99% only once, and two needed 167 to 236 s and reached it every time. The object is split into 1 m columns, and each column should be seen from four sides, or from two opposite sides if it hangs above the floor. The free robot takes the route with the most new views for each second. It drives only on floor that a sensor has seen free, 0.85 m away from obstacles, and 2 m away from the route of the other robot. It drives at 1.2 m/s, slows down to 0.5 m/s within 10 m of the object, and stops when the rest is not worth the drive.

No setting depends on the object. The batteries are not a limit. Clearpath states 8 h for typical use on its product page and 4 h on average on its comparison page. We count on 4 h, and one scan uses {battery}% of it. A full charge takes up to 4 h.

## Results
All runs use the same settings. Coverage is the share of the surface with a point within 100 mm. Within 3 mm the coverage is {cov3}% on the Boeing 787, because a lidar with 3 cm noise cannot do better. There was no collision in any of our 24 runs: nine runs of the 787 for the speed comparison below, three runs of the 787 with one robot, and one run for each of 12 other objects. The table shows the 787 with its three runs at our speed, and seven of the other objects.

| Object | Size (m) | Coverage | Most possible | Same, above 9 cm | Scan time | RMS error |
|---|---|---|---|---|---|---|
| Boeing 787-10 (GMR sample) | 68 x 60 x 17 | 99.4 to 99.8% | 100% | 99.9% | 167 to 236 s | 23 to 24 mm |
| 787 turned by 90 deg | 60 x 68 x 17 | 99.2% | 100% | 99.9% | 177 s | 29 mm |
| Jet, 0.3 scale | 17 x 20 x 5 | 99.7% | 100% | 99.7% | 185 s | 26 mm |
| Helicopter | 7.3 x 5.4 x 3.2 | 98.9% | 100% | 98.9% | 139 s | 29 mm |
| Tank | 10 x 10 x 12 | 85.4% | 85.8% | 85.1% | 158 s | 13 mm |
| Box | 1 x 1 x 1 | 82.2% | 89.7% | 85.4% | 77 s | 29 mm |
| Car | 4.2 x 4.5 x 1.5 | 70.7% | 84.5% | 83.9% | 195 s | 30 mm |
| Flange | 0.7 x 0.6 x 0.4 | 67.2% | 100% | 71.7% | 80 s | 27 mm |

The scan time runs from the first laser pulse to the last one. It includes speeding up, braking, turning, a pause of 1 s before each drive, and 5 s for the first plan. It does not include parking the robots before the scan, safety checks by people, or the final merge, which took about 35 s on a laptop.

**Why the scan is short.** The lidars work in parallel, not one after the other. In the 167 s run of the 787, the eight mounted scanners record from the first second while the robots still wait for their first plan, and 90% of the surface is covered after 51 s. The crane bridge drives 33 m at 0.33 m/s, which takes 103 s with speeding up and braking. The two robots drive 87 m and 83 m at the same time, at 1.2 m/s at most.

**What we gave up.** We chose speed, coverage and a low price over millimetre accuracy. Our lidars cost $899 to $2,079 each and have 3 cm of range noise in our simulation. The RMS error is therefore 13 to 30 mm for the objects in the table. A scanner with millimetre accuracy would lower it, but it costs many times as much for one unit.

The robots drive far below their limits, and the crane bridge drives at the slowest catalogue speed. The numbers are in the table below.

| Motion | We use | Machine can do | Reason |
|---|---|---|---|
| Robot, far from the object | 1.2 m/s | 2.0 m/s | Safety: airports often allow 5 km/h (1.4 m/s) next to aircraft |
| Robot, within 10 m of the object | 0.5 m/s | 2.0 m/s | Dense points, and a braking distance of 6 cm in an emergency |
| Robot, speeding up and braking | 0.5 m/s2 | 2.0 m/s2 | Wheels do not slip, so the position stays good |
| Robot, turning | 0.6 rad/s | 2.0 rad/s | Wheels scrub sideways in a turn, which adds position error |
| Crane bridge | 0.33 m/s | 0.33 to 1.67 m/s (catalogues) | Dense points, and a person or aircraft may be below |
| Crane bridge, speeding up and braking | 0.1 m/s2 | not published | The hook swings by 1.2 deg at most |

The trolley and the hoist of the crane do not move during a scan. We compared three scan speeds on the 787, each with three random seeds. No run had a collision.

| Scan speed | Scan time, three runs | Coverage, three runs | RMS error |
|---|---|---|---|
| 0.3 m/s | 187 to 249 s | 96.4% to 99.3% | 22 to 24 mm |
| 0.5 m/s (chosen) | 167 to 236 s | 99.4% to 99.8% | 23 to 24 mm |
| 0.8 m/s | 193 to 212 s | 99.5% to 99.8% | 22 to 25 mm |

The differences between 0.5 and 0.8 m/s are smaller than the differences between seeds, because a faster robot takes other routes. So we chose the slower one, which is safer near an aircraft. At 0.3 m/s the last drives bring too little for their time, so the robots stop before they reach 99%.

"Most possible" is the highest coverage that any lidar could reach. We calculate it with rays from the surface to every free place in the hangar. Objects that stand flat on the floor hide their own underside, so many cannot reach 100%. "Above 9 cm" is the same without points from the lowest 9 cm, because a lidar with 3 cm noise cannot tell them from the floor. Large objects, the tank and the box come close to this limit. The car and the small parts stay 5 to 17 points below it. A small part gets only a few hundred points.

## Position estimation
**Mounted scanners.** A total station measures three prisms on each bracket once, after installation. We simulate an error of 3 mm and 0.3 deg (10 mm on the crane, where the bridge position sensor adds error). An angle error of 0.3 deg is 26 cm at 50 m, so each scanner corrects its angle in every run: it matches its points of walls, roof and catwalks to the hangar map with point-to-plane ICP. The position stays at the survey value, because it is better than what ICP can find. A correction is kept only if it fits better on points that ICP did not use. In the 787 run the largest angle error went from {ang_before} deg to {ang_after} deg.

**Crane.** The angle that a crane scanner found while parked stays valid, because its clamp is rigid. During the drive only its place changes, and the position sensor on the runway gives it.

**Robots.** Wheels and gyro alone drift by up to {odo} m in the 787 run. We solve for one position per second of the whole drive at once. Odometry links neighbouring positions, and lidar points of the hangar pull each position to the map. The largest error that was left at any moment is {rob} cm.

## Registration and merging
All scans are registered to the same thing, the hangar map, and not to each other. So errors do not add up from scan to scan, and the points of crane, walls and robots fit together without another step. Points of a moving sensor are placed with the estimated position of their own moment.

Then the software removes what is not the object: points that lie on the hangar map or on the crane bridge where it stood at that moment, points too near to a sensor, points with fewer than three others within 10 cm, and small lone groups. The rest is averaged to one point for each 3 cm cube, and a point measured from close by counts more than one from far away. Last, noise is flattened: each point moves onto the plane that its neighbourhood of about 45 cm forms. It stays where it is if the neighbourhood is not flat, if it is thicker than sensor noise explains, or if the point is more than 3 sigma away. The output is one PLY file in the hangar frame with a sensor tag for each point: {points} points and an RMS error of {rms} mm for the 787.

## Collisions and known limits
No part of the system touches the object by plan. After each run, 5,500 points on the real shape of each robot are tested every 0.1 s against the object, the hangar and the other robot. The crane bridge is tested against the object. Each contact goes into the run log with its time and the parts that touched, and the 3D view shows it in red from that moment.

Known limits: The wall scanners show obstacles from 15 cm above the floor, and the robots from 12 cm when they are near. A flatter part could be touched. Two marked keep-out zones of 0.85 m radius around the parking spots must stay free. If an object stands in one anyway, that robot is not used, the run log says so, and the scan goes on with the other robot and the mounted scanners. Parts below 0.7 m reach 67 to 78%, and their clouds have only 100 to 900 points.

## Use of AI
We used Claude (Anthropic) as a coding assistant for the code, the tests and this text. The author chose the design from the simulated comparisons.
