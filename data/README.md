# Recorded inputs

| File | Measurement |
|---|---|
| cesnet26_1h_466x4096.npz | Hourly byte and packet counts. The primary batch contains 466 aligned subnet streams of 4,096 hours. |
| cesnet26_10m_460x4096.npz | Ten-minute subnet byte counts for the EWMA and EWMA-Z workload comparisons. |
| cesnet26_1h_390x8192.npz | Gap-free, 8,192-hour control. The recorded control run uses 65,536 gains. |
| cesnet26_may_hourly.npz | Complete all-protocol institution byte series, source IDs and UTC hourly timestamps for the May 2024 case in §5.2. | 
| cesnet26_provenance.json | Dataset release, time coordinates, included identifiers, field names and extraction choices for the three arrays. |
| mawi_100ms.npz | Wire-byte counts per 100 ms bin. The loader multiplies the wire-byte counts by ten to obtain bytes per second for the one-stream and 64-window results. |
| power_long_100ms.npy | Recorded board power in watts at 100 ms intervals. |
| mawi_provenance.json | Original trace identity, binning and board-power provenance. |

The CESNET observations come from [CESNET-TimeSeries26](https://zenodo.org/records/21945629). The MAWI observations are from the [WIDE MAWI archive](https://mawi.wide.ad.jp/mawi/). The aligned hourly gain bits and complete run table are in [the figure inputs](../paper/figure_source/hourly_bytes_rle.npz). The thresholds for the one-sided runs are per-stream empirical quantiles. The single-stream two-moment variance floor uses the full trace mean.

The dates for the additional replay come from [the dataset paper](https://arxiv.org/abs/2610.14799). To regenerate its arrays, run `python data/prepare_may_hourly.py /path/to/institutions.tar.gz output.npz` with pandas and NumPy. The [case record](../paper/evidence/may_replay.json) identifies the official archive, its checksum, the observation rule and both date conventions.

The institution arrays are derived from CESNET-TimeSeries26 by Josef Koumar, Karel Hynek, Kamil Jeřábek and Pavel Šiška, released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The extraction selects contiguous observed hourly byte counts and preserves the source IDs and UTC labels.

The MAWI paired run uses the [stored 16,777,216-point grid](mawi_16m_grid.npz). The [loader](../paper/evidence/mawi_grid.py) restores the original binary64 words from lossless differences.
