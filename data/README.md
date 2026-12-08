# Data access and ethics

The original data are not published for ethical reasons. The workbook contains exact residential addresses and window-level facade coding (building, side, vertical row and floor), which in combination could identify individual apartments or households and expose residents to administrative or other harm. Removing names alone would not ensure anonymity.

The repository contains only aggregate statistics, code, and non-identifying plots. It does not contain photographs of individual buildings, raw interviews, address identifiers, row-level feature tables, individual predictions or fitted model weights.

Authorized research team members can keep the workbook locally under `data/private.xlsx` (ignored by Git), or pass a path outside the repository to the CLI. The expected worksheet is `обработанное (2)`. Do not upload the workbook, even to a branch or issue, or commit notebooks with row-level outputs. The notebook runs in public review mode without access to the private workbook.

See [the data dictionary](../docs/data_dictionary.md) for field definitions and [the README](../README.md) for local reproduction. Public access to aggregate results does not imply authorization to redistribute the underlying observations.
