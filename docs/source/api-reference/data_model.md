(datamodel)=

# Data Model

Modules in the `data_model` sections provide functionality for reading, writing, and validation of data.
Data products ingested or produced by simtools generally follows the CTAO data model.

File-backed model parameters use validated Astropy ECSV assets as their tabular
representation. Structured JSON records are reserved for non-tabular values such as mirror
segmentation; sim_telarray text is generated only by the simulator adapters.

## model_schema

```{eval-rst}
.. automodule:: simtools.data_model.model_schema
   :members:
```

(datareader)=

## data_reader

```{eval-rst}
.. automodule:: data_model.data_reader
   :members:
```

(format_checkers)=

## format_checkers

```{eval-rst}
.. automodule:: data_model.format_checkers
   :members:
```

(datamodelmetadatacollector)=

## metadata_collector

```{eval-rst}
.. automodule:: data_model.metadata_collector
   :members:
```

(datamodelmetadatamodel)=

## metadata_model

```{eval-rst}
.. automodule:: data_model.metadata_model
   :members:
```

## metadata_keys

```{eval-rst}
.. automodule:: data_model.metadata_keys
   :members:
```

## product_checksum

```{eval-rst}
.. automodule:: data_model.product_checksum
   :members:
```

(datamodelmodeldatawriter)=

## model_data_writer

```{eval-rst}
.. automodule:: data_model.model_data_writer
   :members:
```

## workflow_metadata

```{eval-rst}
.. automodule:: data_model.workflow_metadata
   :members:
```

(datamodelschema)=

## schema

```{eval-rst}
.. automodule:: data_model.schema
   :members:
```

## schema_loader

```{eval-rst}
.. automodule:: data_model.schema_loader
   :members:
```

## parameter_catalog

```{eval-rst}
.. automodule:: data_model.parameter_catalog
   :members:
```

(datamodelvalidatedata)=

## validate_data

```{eval-rst}
.. automodule:: data_model.validate_data
   :members:
```

## table_asset

```{eval-rst}
.. automodule:: data_model.table_asset
   :members:
```

## json_validation

```{eval-rst}
.. automodule:: data_model.json_validation
   :members:
```

## mirror_segmentation

```{eval-rst}
.. automodule:: data_model.mirror_segmentation
   :members:
```
