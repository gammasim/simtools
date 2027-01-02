"""sim_telarray segmentation serializer."""

from pathlib import Path

from simtools.data_model.mirror_segmentation import (
    kind_required_fields,
    quantity_value,
    validate_segments,
)


def write_mirror_segmentation(records, output_path, parameter_name, schema_version):
    """Serialize validated segmentation records in sim_telarray syntax."""
    validate_segments(records, parameter_name, schema_version)
    output_path = Path(output_path)
    if ".." in output_path.parts:
        raise ValueError(f"Unsafe mirror segmentation output path: {output_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for record in records:
        required = kind_required_fields(parameter_name, schema_version)[record["kind"]]
        if "r_min" in required:
            lines.append(
                f"RING {record['count']} {quantity_value(record, 'r_min', 'cm')} "
                f"{quantity_value(record, 'r_max', 'cm')} "
                f"{quantity_value(record, 'dphi', 'deg')} "
                f"{quantity_value(record, 'phi0', 'deg', 0)} "
                f"{quantity_value(record, 'gap', 'cm', 0)}"
            )
        elif "vertices" not in required:
            lines.append(
                f"{record['kind'].upper()} 1 {quantity_value(record, 'x', 'cm')} "
                f"{quantity_value(record, 'y', 'cm')} {quantity_value(record, 'diameter', 'cm')} "
                f"{quantity_value(record, 'rotation', 'deg', 0)}"
            )
        else:
            vertices = " ".join(
                f"{quantity_value(vertex, 'x', 'cm')} {quantity_value(vertex, 'y', 'cm')}"
                for vertex in record["vertices"]
            )
            lines.append(f"POLYGON 1 {quantity_value(record, 'rotation', 'deg', 0)} {vertices}")
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output_path.name
