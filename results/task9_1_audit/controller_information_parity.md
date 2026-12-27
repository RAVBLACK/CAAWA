# Task 9.1: Controller Information Parity Audit

## Information Categories

| Controller | Category | Sensor Readings | Sensor Conf. | Rain Forecast & Conf. | Dynamic `TAW`/`RAW`/`p_mad` | Internal Temporal Estimator | Ground-Truth State |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|
| `scheduled` | A (Practical) | Unused | Unused | Unused | Unused | No | No |
| `mad_threshold` | A (Practical) | Yes (noisy/biased/NaN) | No | Unused | Yes (`RAW`) | No | No |
| `simple_pwb` | A (Practical) | Yes (noisy/biased/NaN) | No | Yes | Yes (`RAW`) | No | No |
| `improved_pwb` | A (Practical) | Yes (noisy/biased/NaN) | Yes | Yes | Yes (`RAW`) | Yes (simple filter) | No |
| `greedy_sensor` | A (Practical) | Yes (noisy/biased/NaN) | No | Unused | `TAW` only | No | No |
| `caawa` | A (Practical) | Yes (noisy/biased/NaN) | Yes | Yes | Yes (synced `1-p_mad`) | Yes (Kalman-like) | No |
| `caawa_optimizer` | A (Practical) | Yes (noisy/biased/NaN) | Yes | Yes | Yes (synced `1-p_mad`) | Yes (Kalman-like) | No |
| `caawa_opt_balanced` | A (Practical) | Yes (noisy/biased/NaN) | Yes | Yes | Yes (synced `1-p_mad`) | Yes (Kalman-like) | No |
| `oracle_ref` | C (Oracle Ref.) | Bypassed | Bypassed | True current-day rain | Yes (`RAW`) | No | **Yes (`true Dr`)** |

## Remaining Subtle Differences (Transparency Note)

1. **Dynamic `p_mad` alignment:** Fixed in Task 9 via `FairFAO56AdapterController` (`theta_crit = (1 - p_mad) * TAW`). However, `FairFAO56AdapterController` averages `p_mad` per crop across plots of that crop (identical here because `p_base=0.55` is shared per crop, minor approximation if `ET_c` varies across plots of the same crop).
2. **State estimation capability:** `improved_pwb`, `caawa`, `caawa_optimizer`, and `caawa_opt_balanced` maintain temporal estimators across days; `mad_threshold`, `simple_pwb`, and `greedy_sensor` are stateless. This is an algorithmic difference, not an environmental information leak.
3. **Internal model knowledge:** `caawa_optimizer` uses soil-type percolation parameters inside its receding-horizon rollout (tested for mismatch robustness separately in Task 7).
4. **No future weather leak:** No practical controller receives future actual weather, future rainfall, or true ground-truth depletion.
