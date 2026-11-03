# Decision 001: TOML for the initial experiment configuration

- Status: accepted for the initial foundation; revisit if a concrete need arises.
- Context: experiment settings need a central machine-readable configuration.
  A YAML file would require adding and maintaining a parser dependency before
  any configuration-loading component exists.
- Decision: store initial settings in `configs/experiment.toml`, using the
  Python 3.11+ standard-library `tomllib` for test-time parsing.
- Consequences: no YAML dependency is declared. A runtime loader can be added
  and tested with the later configuration/reproducibility work. This changes
  the proposed filename/format, not the research protocol.
