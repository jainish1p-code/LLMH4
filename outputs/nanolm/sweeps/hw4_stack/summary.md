metric: `quant_val_bpb` (lower is better)

| name                   |   n_seeds |   quant_val_bpb_mean |   quant_val_bpb_std |   params_M |   train_min |   artifact_MB |   delta_vs_stack |   paired_p |
|:-----------------------|----------:|---------------------:|--------------------:|-----------:|------------:|--------------:|-----------------:|-----------:|
| stack                  |    3.0000 |               1.6236 |              0.0033 |     6.6018 |      5.0556 |        6.1204 |           0.0000 |   nan      |
| without_value_residual |    3.0000 |               1.6292 |              0.0020 |     6.6018 |      5.0479 |        6.1172 |           0.0057 |     0.0204 |
| without_leaky_relu2    |    3.0000 |               1.6309 |              0.0014 |     6.6018 |      5.0699 |        6.1157 |           0.0073 |     0.0213 |
