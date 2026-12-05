<!-- Describes what belongs in this directory. -->

# code/tests

The test suite. It checks the model code against closed forms, limiting cases and independently
computed benchmarks, so that a change to the model that breaks a published number fails here first.

Run from the repository root; each test file puts the package on `sys.path` itself, so no
`PYTHONPATH` needs setting. The tests need no data and no network.
