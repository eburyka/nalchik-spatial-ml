# Spatial EDA

`reported_spatial_metrics.csv` contains the aggregated mean values reported in the team's research materials ("Словарик самостроя: чтение неформальной адаптации в постсоветском массовом жилье", slides on facade distribution; manuscript section 4.3 / table 4). The values are not recomputed on the later ML input sheet, and the original spatial-analysis scripts were not supplied for this repository preparation.

The author's individual research contribution is quantitative spatial analysis: Moran's I, facade asymmetry, vertical center of mass and diversity metrics. Data collection, facade coding and initial cleaning were collaborative.

The spatial reference functions in `nalchik_ml/spatial.py` implement the documented definitions; they are not the original research scripts. The Moran implementation uses eight-neighbor (queen) adjacency, symmetric binary weights within each facade, and rejects duplicate positions. For a building with n positions, centered values z, and weights w, it computes `(n / sum(w)) * sum(w_ij * z_i * z_j) / sum(z_i**2)`. Constant fields or edge-free graphs are undefined. The original research's exact weighting and handling of ambiguous positions should be verified before attempting to reproduce the reported means.

Other documented metrics: signed asymmetry `(front - rear) / total`, vertical center as the mean floor weighted by extension counts, and Shannon diversity `-sum(p * log(p))` over positive type shares. These describe spatial patterns; they do not establish construction sequence, neighbor consent, or causation.
