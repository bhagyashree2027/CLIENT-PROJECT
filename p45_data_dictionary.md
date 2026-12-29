# Data dictionary: TechVolt Electronics

All data is synthetic (seeded generator), created for training. Names, companies and figures are fictional.

## Files
- `p45_suppliers.csv`
- `p45_components.csv`
- `p45_shipments.csv`

## suppliers (18 rows)
| Column | Type | Example | Links to |
|---|---|---|---|
| supplier_id | text | SUP0001 |  |
| supplier_name | text | Supplier A |  |
| country | text | China |  |

## components (30 rows)
| Column | Type | Example | Links to |
|---|---|---|---|
| component_id | text | CMP0001 |  |
| component | text | MCU 1 |  |
| component_type | text | Semiconductor |  |
| criticality | text | high |  |

## shipments (4000 rows)
| Column | Type | Example | Links to |
|---|---|---|---|
| shipment_id | text | SHP0001 |  |
| supplier_id | text | SUP0014 | suppliers.supplier_id |
| component_id | text | CMP0020 | components.component_id |
| port | text | Kaohsiung |  |
| po_date | date | 2025-03-24 |  |
| promised_lead_days | integer | 45 |  |
| supplier_delay_days | integer | 15 |  |
| port_congestion_days | integer | 2 |  |
| customs_delay_days | integer | 0 |  |
| actual_lead_days | integer | 55 |  |
| received_date | date | 2025-05-18 |  |
| quantity | integer | 910 |  |
| value_inr | number | 634827.96 |  |

## Where to look for each brief question
| Question | Data |
|---|---|
| Lead time by supplier, port, component | shipments.actual_lead_days, supplier_id, port, component_id |
| Root-cause categories | shipments.supplier_delay_days, port_congestion_days, customs_delay_days |
| Scorecards and heat map | suppliers.*, components.criticality, shipments.value_inr |
