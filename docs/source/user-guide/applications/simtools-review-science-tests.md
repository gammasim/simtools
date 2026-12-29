# simtools-review-science-tests

```{eval-rst}
.. automodule:: simtools.applications.review_science_tests
   :members:
   :exclude-members: main
```

Generate an offline review from the release selection and current reports. Set
`SIMTOOLS_SCIENCE_TESTS_ROOT` when the release context refers to it. See
[Science tests](../../developer-guide/testing_science.md) for the review inputs and outputs.

```console
simtools-review-science-tests --release_dir /path/to/release/science_tests \
  --output_dir /path/to/review
```

## Command line arguments

```{eval-rst}
.. simtools-cli-help::
   :application: review_science_tests
   :no-heading:
```

```{eval-rst}
.. simtools-integration-example::
   :file: review_science_tests.yml
```
