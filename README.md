# simtools

[![LICENSE](https://img.shields.io/badge/License-BSD_3--Clause-blue.svg)](https://github.com/gammasim/simtools/blob/main/LICENSE)
[![release](https://img.shields.io/github/v/release/gammasim/simtools)](https://github.com/gammasim/simtools/releases)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25008791-blue)](https://doi.org/10.5281/zenodo.25008791)
[![PyPI](https://badge.fury.io/py/gammasimtools.svg)](https://badge.fury.io/py/gammasimtools)

**simtools** is a modular toolkit for managing simulation model parameters, configuring, running, and validating simulation productions for arrays of imaging atmospheric Cherenkov telescopes.

**Documentation**: [simtools documentation](https://gammasim.github.io/simtools/)

**simtools** is part of the [SimPipe](http://cta-computing.gitlab-pages.cta-observatory.org/dpps/simpipe/simpipe/latest/) pipeline of the [Cherenkov Telescope Array Observatory (CTAO)](https://www.cta-observatory.org/).

**Authors**: see the [CITATION.cff](https://github.com/gammasim/simtools/blob/main/CITATION.cff) file.
**Contributors**: see the [Contributors](https://github.com/gammasim/simtools/graphs/contributors) page.

> **Note**
> simtools is under active development.
> Contact the developers before using it: [simtools-developer@desy.de](mailto:simtools-developer@desy.de)

## Features

- Simulation model libraries and management
- Interfaces for reading simulation model parameters from the [CTAO Simulation Models repository](https://gitlab.cta-observatory.org/cta-science/simulations/simulation-model/simulation-models)
- Tools for preparing, configuring, running, and validating simulation productions
- Applications for deriving and validating model parameters (see CTAO [Model setting and validation workflows](https://gitlab.cta-observatory.org/cta-science/simulations/simulation-model/simulation-model-parameter-setting))
- Standardized interfaces and outputs for simulation chains combining
  [CORSIKA7](https://gitlab.kit.edu/kit/airshowerphysics/corsika-legacy/corsika7) or
  [CORSIKA8](https://gitlab.kit.edu/kit/airshowerphysics/corsika) for air showers with
  [obdeect](https://github.com/gammasim/obdeect) or
  [sim_telarray](https://www.mpi-hd.mpg.de/hfm/~bernlohr/sim_telarray/) for telescope simulations.
- I/O and reporting tools for simulation models and production data

## Quick Start

For users with Python 3.14 or later:

```console
pip install gammasimtools
```

Copy [.env_template](https://github.com/gammasim/simtools/blob/main/.env_template) to `.env` and update the file to set up your environment.
See [Getting Started](https://gammasim.github.io/simtools/user-guide/getting_started.html)
for container images, simulation software installation, and access to simulation models.

For developers:

```console
git clone https://github.com/gammasim/simtools.git
cd simtools
python -m venv .venv
source .venv/bin/activate
pip install -e '.[tests,dev,doc]'
```

## Citing this Software

Please cite this software if it is used for a publication, see the [Zenodo record](https://doi.org/10.5281/zenodo.6346696) and [CITATION.cff](https://github.com/gammasim/simtools/blob/main/CITATION.cff).

## Software Quality

[![CI](https://github.com/gammasim/simtools/actions/workflows/CI-unittests.yml/badge.svg)](https://github.com/gammasim/simtools/actions/workflows/CI-unittests.yml)
[![CI-integrationtest](https://github.com/gammasim/simtools/actions/workflows/CI-integrationtests.yml/badge.svg)](https://github.com/gammasim/simtools/actions/workflows/CI-integrationtests.yml)
[![CI-docs](https://github.com/gammasim/simtools/actions/workflows/CI-docs.yml/badge.svg)](https://github.com/gammasim/simtools/actions/workflows/CI-docs.yml)

[![Coverage](https://sonar-ctao.zeuthen.desy.de/api/project_badges/measure?project=gammasim_simtools_0d23837b-8b2d-4e54-9a98-2f1bde681f14&metric=coverage&token=sqb_5d1fde56fa060247eee7d5e53fa5ac0a4aabe483)](https://sonar-ctao.zeuthen.desy.de/dashboard?id=gammasim_simtools_0d23837b-8b2d-4e54-9a98-2f1bde681f14)
[![Quality Gate Status](https://sonar-ctao.zeuthen.desy.de/api/project_badges/measure?project=gammasim_simtools_0d23837b-8b2d-4e54-9a98-2f1bde681f14&metric=alert_status&token=sqb_5d1fde56fa060247eee7d5e53fa5ac0a4aabe483)](https://sonar-ctao.zeuthen.desy.de/dashboard?id=gammasim_simtools_0d23837b-8b2d-4e54-9a98-2f1bde681f14)

## Generative AI disclosure

Generative AI tools (including, but not limited to, Claude, ChatGPT, and Gemini) were used to assist with code development, debugging, and documentation drafting. All AI-assisted outputs were reviewed, validated, and, where necessary, modified by the authors to ensure accuracy and reliability.

## Acknowledgements

This project has been supported by the Deutsche Forschungsgemeinschaft (DFG, German Research Foundation) - project number 460248186 (*PUNCH4NFDI [https://www.punch4nfdi.de/](https://www.punch4nfdi.de/)*).
