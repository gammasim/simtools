# Unit-test simulation model

Subset of the simulation model (model version 8.0.0) for unit tests: LSTN-01, LSTN-design,
MSTS-01, MSTx-FlashCam, SSTS-01, SSTS-design, ILLN-01, ILLN-design, LSFN-design, OBS-North,
OBS-South and global, with all records they resolve (unchanged copies of the model files).

Test-only changes to the array layout records of OBS-North and OBS-South: only layouts whose
elements are all in the subset are kept, plus a layout `test_layout` (North: LSTN-01; South:
MSTS-01, SSTS-01).
