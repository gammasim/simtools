# Coordinate Systems

Overview of the coordinate systems used in simtools, CORSIKA 7, sim_telarray and obdeect, and how they relate to the
CTAO standard CTA-STD-SEI-000000-0005 ("Spatial CRSs") (Issue 1 Rev. e; section numbers below).
Axes are listed as (x, y, z); N/E/S/W are geographic directions, N<sub>mag</sub>/W<sub>mag</sub> geomagnetic ones.
For details see the CORSIKA, sim_telarray and obdeect manuals.

## Positions

| System | Used in | x | y | z | Origin | CTAO CRS | Conversion to CTAO |
| --- | --- | --- | --- | --- | --- | --- | --- |
| WGS84 geographic (EPSG:4326; height stored separately) | simtools site and array reference point | latitude | longitude | height | Earth | WGS84 (5.1, 5.2) | none (CTAO also lists latitude first) |
| UTM (EPSG:32628 North, EPSG:32719 South) | simtools (`utm_east`, `utm_north`, `altitude`) | easting | northing | altitude a.s.l. | UTM zone | CTAO-N/S projected CRS (5.4) | none |
| `ground` (Local Transverse Mercator, `axis=nwu`) | simtools array layout; sim_telarray telescope positions; CORSIKA `TELESCOPE` input; obdeect sky frame (code 0) and EventIO telescope positions | **N** | **W** | up | array reference point (obdeect sky: array centre on the observation level) | Ground CRS (8.5.5); *differs from* array CRS (6.1: x = E, y = N) | x<sub>CTAO</sub> = -y<sub>ground</sub>, y<sub>CTAO</sub> = x<sub>ground</sub> |
| obdeect ground G (code 1) | obdeect CORSIKA import, sources, propagation, ray tracing (input) | N | W | up (sphere runs); plane runs: plane z = 0 | telescope sphere centre | as `ground` | positions relative to the telescope |
| CORSIKA shower frame | CORSIKA internal | N<sub>mag</sub> | W<sub>mag</sub> | up | observation level | none | rotate by `ARRANG` (done by the CORSIKA IACT package) |
| CORSIKA `position_z` | simtools telescope `position_z` | - | - | altitude - observation level + telescope axis height | observation level | - | `TelescopePosition.convert_telescope_altitude_{to,from}_corsika_system` |
| WGS84 ECEF (EPSG:4978) | obdeect satellite source (input) | geocentric | geocentric | geocentric | Earth centre | - | output in G sphere rows (N, W, up) |
| GrISU photon file (`P`, `S` lines) | `obdeect stream to-grisu` | E | **S** | **down** | as `ground` | - | x<sub>g</sub> = -y<sub>c</sub>, y<sub>g</sub> = -x<sub>c</sub> |
| GrOptics ground (TLLOC, `arrayConfig` telescope positions) | `obdeect stream to-grisu --telescope-config`; GrOptics | E | N | up | as `ground` | array CRS (6.1) | x<sub>t</sub> = -y<sub>c</sub>, y<sub>t</sub> = x<sub>c</sub> |

The `ground` scale factor is $k_0=(R+altitude)/R$ (WGS84 ellipsoid, $R$ the geocentric radius).
The CORSIKA observation level must be below all telescopes (positive `position_z`).

## Directions

| Quantity | Used in | Reference | Positive sense | Meaning | CTAO CRS | Conversion |
| --- | --- | --- | --- | --- | --- | --- |
| Azimuth $A$ | simtools input; sim_telarray pointing; obdeect telescope pointing (`--pointing-azimuth-deg`, run keys `telescope_pointing_*_rad`) | geographic N | N -> E (clockwise) | direction **from** which the primary arrives (pointing: where the telescope points) | Horizontal CRS (4.2) | none |
| Altitude / zenith angle | simtools, sim_telarray (altitude); CORSIKA `THETAP` (zenith); obdeect (zenith) | horizon / vertical | altitude: up; zenith: away from vertical | - | altitude (4.2) | zenith = 90 deg - altitude |
| CORSIKA `PHIP` $\phi$ | CORSIKA input | N<sub>mag</sub> | N -> W (counter-clockwise) | direction **towards** which the primary propagates | none | $\phi = \mathrm{ARRANG} + 180^\circ - A$ (see below) |
| obdeect shower `azimuth_deg` | obdeect shower | geographic N | N -> W (counter-clockwise) | direction the primary travels **towards** (as `PHIP`, but geographic N) | none | $\phi = 180^\circ - A$ |
| obdeect source presets (`--zenith`, `--azimuth`, ...) | obdeect sources | vertical; geographic N | N -> E (clockwise) | sky sources: direction the light comes **from**; beams (`laser-beam`, `lidar`, `beam-scan`): direction the beam **points to** | Horizontal CRS (4.2) | none |
| obdeect stream event key `azimuth_rad` | obdeect stream (from CORSIKA) | as written by the producer | as written by the producer | shower direction; equals `atan2(cy, cx)` in sky axes; not transformed or checked | - | - |

`ARRANG` is the simtools model parameter `geomag_rotation`: positive if geomagnetic North lies **east** of geographic North
(negative at both CTAO sites). simtools: `geographic_to_corsika_azimuth` and `CorsikaConfig._to_corsika_phi`.
For existing CORSIKA files, the azimuth is calculated with the `ARRANG` value stored in the file, not with the site model.

## Telescope and camera

| System | Used in | Axes (az = zenith = 0) | CTAO CRS | Conversion to CTAO |
| --- | --- | --- | --- | --- |
| Mount (azimuth, altitude) | sim_telarray | az from N towards E; altitude axis horizontal | Azimuthal and altitudinal mount CRS (6.3, 6.4: x = E at az = 0) | none for angles |
| Telescope / reflector frame | sim_telarray mirror positions, `axes_offsets`; obdeect telescope frame T (code 2), origin at the telescope reference point (dish vertex at z = -`mirror_offset`) | x -> N, y -> W, z up (along the optical axis) | Reflector CRS (6.5: x = E, z along optical axis) | x<sub>CTAO</sub> = -y, y<sub>CTAO</sub> = x |
| Pixel coordinates | sim_telarray camera file (cm), before `Rotate` | x -> N, y -> W, z from dish to camera | Focal plane CRS (6.6: x right, y up for an observer at the dish looking at the camera; z towards the dish) | see camera coordinates |
| Camera coordinates | simtools `model.camera.Camera` | pixel coordinates rotated by `Rotate` + 90 deg | as above | rotation only; for a single-mirror telescope $x_{cam}$ points down and $y_{cam}$ left in the default plot (observer facing the camera) |
| obdeect camera frame C (code 3) | obdeect ray tracing (output), camera, dish flashers | the telescope frame translated along z (no rotation, both mirror classes): camera plane z = 0, z along the optical axis towards the sky, optics at z < 0 (single mirror) or z > 0 (dual mirror). Pixel coordinates rotated by `Rotate` (without the additional 90 deg of the camera coordinates above). Photons travel with cz > 0 for a single mirror and cz < 0 for a dual mirror; `obdeect` rejects the other sign | as pixel coordinates | `obdeect stream to-simtel` converts to the sim_telarray `Bypass_Optics` input: single mirror (x, y) -> (x, -y); dual mirror applies the camera rotation |
| Shower frame | sim_telarray; simtools `project_ground_to_corsika_shower_coordinates` | for ground points, x/y projected for the shower direction; the simtools helper leaves z unchanged | Tilted ground CRS (8.5.6) | as for `ground` |

For a camera rotation angle $\phi$ (`Rotate`) simtools applies
$x_{cam} = x_{pix}\cos\phi - y_{pix}\sin\phi$ and $y_{cam} = x_{pix}\sin\phi + y_{pix}\cos\phi$
(plus the additional 90 deg for the view of an observer facing the camera).

## Pitfalls

- `ground` is (N, W, up); the CTAO array CRS is (E, N, up).
- Azimuth is the direction **from** (clockwise, geographic N) in simtools and sim_telarray, but the direction **towards**
  (counter-clockwise, geomagnetic N) in CORSIKA.
- obdeect uses both conventions: telescope pointing and source presets are clockwise (N -> E), the shower component is counter-clockwise (N -> W, travel direction).
- The CORSIKA shower frame is rotated by the magnetic declination relative to `ground`.
- Altitudes are a.s.l. in simtools but relative to the observation level in CORSIKA.
- The sign of the magnetic declination: positive towards East (CORSIKA `ARRANG`, simtools `geomag_rotation`). The
  sim_telarray manual states the opposite sign in its coordinate chapter, but its `ARRANG` section and example agree with the convention used here.
- The latitude/longitude order (x = latitude) differs from common GIS usage (longitude, latitude).
- obdeect camera-frame photons are not in the sim_telarray `Bypass_Optics` input convention (single mirror: y flip; dual mirror: rotation by the camera rotation); only `obdeect stream to-simtel` converts.
