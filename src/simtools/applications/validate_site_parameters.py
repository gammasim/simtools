#!/usr/bin/python3
"""Record checks of the site model parameters of one observatory site.

Records the height convention of the atmospheric profile, the UTM reference point and array
element positions, the dark-sky night-sky background rate and, for the South site, the vertical
extinction compared with Patat et al. 2011. The values are written to ``site_checks.json``.
"""

from simtools.application.definition import ApplicationDefinition
from simtools.configuration import arguments as cli
from simtools.model.site_model import SiteModel
from simtools.science_tests import site_checks
from simtools.utils import names

_POSITION_GROUND = "array_element_position_ground"
_POSITION_UTM = "array_element_position_utm"

APPLICATION = ApplicationDefinition.for_module(
    __name__,
    model_repository=True,
    arguments=(cli.MODEL_VERSION, cli.SITE, *cli.OUTPUT_PATH_ARGUMENTS),
)


def _element_positions(model_reader, site, model_version):
    """Return (ground, UTM) positions of the site's telescopes that define both."""
    positions = {}
    for name in model_reader.get_array_elements(model_version, "telescopes"):
        if names.get_site_from_array_element_name(name) != site:
            continue
        parameters = model_reader.get_model_parameters(
            site,
            name,
            "telescopes",
            model_version,
            parameter_names=(_POSITION_GROUND, _POSITION_UTM),
        )
        if _POSITION_GROUND in parameters and _POSITION_UTM in parameters:
            positions[name] = (
                parameters[_POSITION_GROUND]["value"],
                parameters[_POSITION_UTM]["value"],
            )
    return positions


def main():
    """See CLI description."""
    context = APPLICATION.start()
    args = context.args
    site = args["site"]
    model_version = args["model_version"]
    if isinstance(model_version, list):
        if len(model_version) != 1:
            raise ValueError("Exactly one --model_version value is required.")
        model_version = model_version[0]
    site_model = SiteModel(
        site=site,
        model_version=model_version,
        model_reader=context.model_reader,
        context=context,
        load_simulation_software_parameters=False,
    )
    latitude, longitude = (
        site_model.get_parameter_value_with_unit(f"reference_point_{name}").to_value("deg")
        for name in ("latitude", "longitude")
    )
    profile = site_model.get_parameter_table("atmospheric_profile")

    checks = site_checks.geopotential_checks(profile, latitude)
    checks += site_checks.reference_point_checks(
        site,
        site_model.get_reference_point(),
        latitude,
        longitude,
        _element_positions(context.model_reader, site, model_version),
    )
    spectrum = []
    if site == "South":
        rows, spectrum = site_checks.extinction_checks(
            site_model.get_parameter_table("atmospheric_transmission"), profile
        )
        checks += rows
    checks += site_checks.dark_sky_checks(site_model.get_parameter_table("nsb_reference_spectrum"))
    site_checks.write_site_checks(
        site, model_version, checks, spectrum, context.paths.get_output_directory()
    )


if __name__ == "__main__":
    main()
