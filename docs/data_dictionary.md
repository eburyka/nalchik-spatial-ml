# Data dictionary

Unit: one window/balcony position at a particular floor and vertical row on one facade. One row can carry multiple positive form or connection flags.

| Source field | Meaning | Use |
|---|---|---|
| `Улица`, `Дом` | Street and house number | Private grouping key only |
| `Сторона` | Field-coded facade side | Categorical feature; not necessarily street vs courtyard |
| `Ряд_окон`, `Этаж` | Vertical row index, floor | Numeric features and positional key |
| `Этажность` | Building height (floors) | Numeric feature |
| `Год постройки` | Construction year | Numeric feature |
| `Кол-во квартир` | Number of apartments | Numeric feature |
| `Тип` | Building type/material | Normalized categorical feature |
| `ЛК` | Stairwell flag | Exclude from ML |
| `Бал`, `Бал+` | Added / enlarged balcony | Target components |
| `Ком`, `Ком+` | Added / enlarged or hybrid room | Target components |
| `Ж`, `К`, `Г` | Residential, commercial, storage/garage use | Descriptive analysis only |
| `Без`, `Сам`, `Бок`, `Верт` | No visible connection, ground support, lateral and vertical contact | Audit/descriptive analysis only |
| `Состояние` | Working building-condition code | Excluded from ML due to inconsistent values |
| `Х`, `Х-`, other envelope codes | Other observed states | Not part of volumetric-extension target |

## Derived features

- `relative_floor = floor / height` if height is known and positive.
- `h_position = 2 * min((r-1)/(R-1), (R-r)/(R-1))`, where R is the maximum row index on the facade. A value of 0 represents an edge; 1 represents the center. Undefined for a single row. The scenario assumes a complete inventory of candidate facade positions, not known extension labels.
- `y = 1` if any of the four form flags equals 1. Stairwell positions are excluded. The code treats flags other than numeric 1 as non-positive, matching the original ML experiment; unknown annotations require further verification.
- `y_room` is a descriptive target for any room-type extension, not an input feature.

A street/house combination is an address group, not a confirmed physical building ID. Repeated position keys are flagged, not automatically removed.
